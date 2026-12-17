"""Релевантность, аттрактивность и персональный бустинг. Продолжение run_prepare."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import normalize
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from .evaluation import ranking_metrics, grouped_ndcg
from .data import stable_int


def run(root):
    ROOT = Path(root)
    CACHE = ROOT / "cache"
    OUT = ROOT / "results"
    OUT.mkdir(exist_ok=True)
    cfg = json.loads((ROOT / "config.json").read_text())
    rng = np.random.default_rng(cfg["seed"])
    p = json.loads((CACHE / "prepared.json").read_text())
    users = [
        {
            part: (
                {int(k): v for k, v in values.items()}
                if isinstance(values, dict)
                else values
            )
            for part, values in u.items()
        }
        for u in p["users"]
    ]
    n_items = len(p["catalog"])
    graph = np.load(CACHE / "lightgcn.npz")["items"]
    graph_norm = normalize(graph)
    text = np.load(CACHE / "text.npz")["items"]
    meta = pd.read_csv(CACHE / "metadata.csv", dtype=str).fillna("")
    pop = np.bincount(
        [i for u in users for i, y in u["history"].items() if y], minlength=n_items
    )
    pop_order = np.lexsort((np.arange(n_items), -pop))

    def save(name, value):
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))

    def pair_features(a, b, title_sim):
        return np.column_stack(
            [
                (graph_norm[a] * graph_norm[b]).sum(1),
                (graph[a] * graph[b]).sum(1),
                title_sim,
                np.log1p(pop[a]),
                np.log1p(pop[b]),
                np.linalg.norm(graph[a], axis=1),
                np.linalg.norm(graph[b], axis=1),
                np.minimum(length[a], length[b])
                / np.maximum(1, np.maximum(length[a], length[b])),
            ]
        ).astype("float32")

    length = meta["title"].str.len().to_numpy()
    if not (CACHE / "pairs.npz").exists():
        print("Готовлю обучающие пары релевантности", flush=True)
        ns = np.load(CACHE / "neighbors.npz")
        graph_ids, text_ids = ns["graph_ids"], ns["text_ids"]
        all_a, all_b = [], []
        for i in range(n_items):
            b = np.union1d(graph_ids[i], text_ids[i])
            all_a.extend([i] * len(b))
            all_b.extend(b)
        a, b = np.asarray(all_a, dtype="int32"), np.asarray(all_b, dtype="int32")
        title_matrix = TfidfVectorizer(
            max_features=20000, min_df=2, sublinear_tf=True, dtype=np.float32
        ).fit_transform(meta["title"])
        full = load_npz(CACHE / "tfidf.npz")
        lex, title_sim = (
            np.zeros(len(a), dtype="float32"),
            np.zeros(len(a), dtype="float32"),
        )
        for start in range(0, len(a), 10000):
            s = slice(start, start + 10000)
            if start % 200000 == 0:
                print("Текстовые признаки пар:", start, "/", len(a), flush=True)
            lex[s] = np.asarray(full[a[s]].multiply(full[b[s]]).sum(1)).ravel()
            title_sim[s] = np.asarray(
                title_matrix[a[s]].multiply(title_matrix[b[s]]).sum(1)
            ).ravel()
        semantic = np.einsum("ij,ij->i", text[a], text[b])
        label = ((lex >= 0.08) & (semantic >= 0.4)).astype("int8")
        # Неупорядоченная пара всегда попадает в один split: обратные пары не текут.
        split = (
            (np.minimum(a, b).astype("int64") * 1000003 + np.maximum(a, b) * 9176 + 42)
            % 10
        ).astype("int8")
        x = pair_features(a, b, title_sim)
        np.savez_compressed(
            CACHE / "pairs.npz",
            a=a,
            b=b,
            x=x,
            label=label,
            split=split,
            lex=lex,
            semantic=semantic,
        )
    q = np.load(CACHE / "pairs.npz")
    a, b, x, label, split = [q[k] for k in ("a", "b", "x", "label", "split")]
    print("Пар:", len(a), "доля связанных:", label.mean(), flush=True)
    rel = CatBoostClassifier(
        iterations=140,
        depth=5,
        learning_rate=0.1,
        loss_function="Logloss",
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    train_idx = np.flatnonzero(split < 6)
    if len(train_idx) > 180000:
        train_idx = rng.choice(train_idx, 180000, replace=False)
    rel.fit(x[train_idx], label[train_idx])
    rel.save_model(str(CACHE / "relevance.cbm"))
    rel_score = rel.predict_proba(x)[:, 1].astype("float32")
    valid_idx = np.flatnonzero((split >= 6) & (split < 8))
    test_idx = np.flatnonzero(split >= 8)
    choices = []
    for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        pred = rel_score[valid_idx] >= threshold
        precision, recall, f1, _ = precision_recall_fscore_support(
            label[valid_idx], pred, average="binary", zero_division=0
        )
        choices.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "kept_fraction": float(pred.mean()),
            }
        )
    threshold = max(choices, key=lambda z: z["f1"])["threshold"]
    keep = rel_score >= threshold
    hold = test_idx
    quality = {
        "threshold_selected_on_validation": threshold,
        "validation": choices,
        "heldout_pairs": len(hold),
        "proxy_positive_share_before": float(label[hold].mean()),
        "proxy_positive_share_after": float(label[hold][keep[hold]].mean())
        if keep[hold].any()
        else None,
        "mean_list_length_before": len(a) / n_items,
        "mean_list_length_after": float(keep.sum() / n_items),
        "warning": "Автоматическая текстовая разметка, не независимая человеческая оценка.",
    }
    save("relevance.json", quality)
    starts = np.searchsorted(a, np.arange(n_items + 1))
    all_lists = [np.arange(starts[i], starts[i + 1]) for i in range(n_items)]
    filtered = [v[keep[v]] for v in all_lists]

    def anchors(known):
        pos = [i for i, y in known.items() if y == 1]
        return sorted(pos, key=lambda i: stable_int(f"anchor:{i}"))[
            : cfg["anchor_limit"]
        ]

    def observed_pairs(user, part):
        target = user[part]
        for anchor in anchors(user["history"]):
            ids = filtered[anchor]
            ids = np.array([j for j in ids if int(b[j]) in target], dtype="int64")
            if len(ids):
                yield anchor, ids, np.array([target[int(b[j])] for j in ids])

    # Раздельные пользователи для attr и финального ранкера: без in-sample stacking.
    attr_users = [j for j, u in enumerate(users) if stable_int(u["user"]) % 2 == 0]
    rank_users = [j for j, u in enumerate(users) if stable_int(u["user"]) % 2 == 1]
    ix, ys = [], []
    for j in attr_users:
        for _, ids, y in observed_pairs(users[j], "fit"):
            ix.extend(ids)
            ys.extend(y)
    ix = np.array(ix)
    ys = np.array(ys)
    print("Аттрактивность:", len(ix), "наблюдений, positive=", ys.mean(), flush=True)
    if len(np.unique(ys)) < 2:
        raise ValueError("Недостаточно классов для аттрактивности")
    attr = CatBoostClassifier(
        iterations=160,
        depth=5,
        learning_rate=0.08,
        loss_function="Logloss",
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    attr.fit(np.column_stack([x[ix], rel_score[ix]]), ys)
    attr.save_model(str(CACHE / "attractiveness.cbm"))
    attr_score = attr.predict_proba(np.column_stack([x, rel_score]))[:, 1].astype(
        "float32"
    )
    np.savez_compressed(
        CACHE / "pair_scores.npz",
        relevance=rel_score,
        attractiveness=attr_score,
        keep=keep,
    )
    group_rel, group_attr = [], []
    groups_all = 0
    groups_no_positive = 0
    informative_rel, informative_attr = [], []
    singleton_groups = 0
    for u in users:
        for _, ids, y in observed_pairs(u, "valid"):
            groups_all += 1
            singleton_groups += int(len(y) == 1)
            if not y.sum():
                groups_no_positive += 1
                continue
            group_rel.append(grouped_ndcg(y, rel_score[ids]))
            group_attr.append(grouped_ndcg(y, attr_score[ids]))
            if len(y) > 1 and len(np.unique(y)) == 2:
                informative_rel.append(group_rel[-1])
                informative_attr.append(group_attr[-1])
    save(
        "attractiveness.json",
        {
            "fit_users": len(attr_users),
            "rank_fit_users": len(rank_users),
            "fit_examples": len(ix),
            "fit_positive_share": float(ys.mean()),
            "validation_groups_observed": groups_all,
            "groups_without_observed_validation_candidates": sum(
                len(anchors(u["history"])) for u in users
            )
            - groups_all,
            "validation_groups_no_positive": groups_no_positive,
            "validation_groups_evaluated": len(group_rel),
            "singleton_groups": singleton_groups,
            "informative_groups": len(informative_rel),
            "informative_relevance_NDCG@10": float(np.mean(informative_rel)),
            "informative_attractiveness_NDCG@10": float(np.mean(informative_attr)),
            "relevance_NDCG@10": float(np.mean(group_rel)),
            "attractiveness_NDCG@10": float(np.mean(group_attr)),
            "protocol": "Одинаковые наблюдавшиеся valid-кандидаты после фильтра, группа user-anchor; нулевые по положительным целям группы исключены.",
        },
    )
    print("Аттрактивность оценена", flush=True)

    def candidate_features(known, mode="attr", use_filter=True):
        seeds = anchors(known)
        rows = []
        score = attr_score if mode == "attr" else rel_score
        for anchor in seeds:
            ids = filtered[anchor] if use_filter else all_lists[anchor]
            ids = ids[np.lexsort((b[ids], -score[ids]))[: cfg["list_limit"]]]
            rows.extend(j for j in ids if int(b[j]) not in known)
        if rows:
            rows = np.array(rows)
            candidates = np.unique(b[rows])
            inverse = np.searchsorted(candidates, b[rows])
            n = len(candidates)
            count = np.bincount(inverse, minlength=n)
            max_rel = np.zeros(n)
            max_attr = np.zeros(n)
            np.maximum.at(max_rel, inverse, rel_score[rows])
            np.maximum.at(max_attr, inverse, attr_score[rows])
            mean_rel = (
                np.bincount(inverse, weights=rel_score[rows], minlength=n) / count
            )
            mean_attr = (
                np.bincount(inverse, weights=attr_score[rows], minlength=n) / count
            )
            priority = max_attr if mode == "attr" else max_rel
            order = np.lexsort((candidates, -priority))[: cfg["candidate_limit"]]
            candidates = candidates[order]
            features = np.column_stack(
                [
                    max_rel[order],
                    mean_rel[order],
                    max_attr[order],
                    mean_attr[order],
                    count[order],
                ]
            )
        else:
            candidates = np.array([], dtype="int32")
            features = np.empty((0, 5))
        # Общий fallback только для получения 10 объектов при коротком списке.
        if len(candidates) < 10:
            extra = [
                i for i in pop_order if i not in known and i not in set(candidates)
            ][: 10 - len(candidates)]
            candidates = np.r_[candidates, extra].astype("int32")
            features = np.vstack([features, np.zeros((len(extra), 5))])
        if seeds:
            ug = normalize(graph_norm[seeds].mean(0, keepdims=True))[0]
            ut = normalize(text[seeds].mean(0, keepdims=True))[0]
        else:
            ug = np.zeros(graph.shape[1])
            ut = np.zeros(text.shape[1])
        extra = np.column_stack(
            [
                np.log1p(pop[candidates]),
                graph_norm[candidates] @ ug,
                text[candidates] @ ut,
                np.full(len(candidates), np.log1p(len(known))),
                np.full(len(candidates), sum(known.values()) / max(1, len(known))),
            ]
        )
        assert len(candidates) == len(set(candidates))
        assert not set(candidates).intersection(known)
        assert 10 <= len(candidates) <= cfg["candidate_limit"]
        out = np.column_stack([features, extra]).astype("float32")
        assert np.isfinite(out).all()
        return candidates, out

    xf, yf, gf = [], [], []
    for j in rank_users:
        u = users[j]
        for mode in ("rel", "attr"):
            ci, xx = candidate_features(u["history"], mode)
            mask = np.array([int(i) in u["fit"] for i in ci])
            yy = np.array([u["fit"][int(i)] for i in ci[mask]])
            if len(yy) > 1 and len(np.unique(yy)) == 2:
                xf.extend(xx[mask])
                yf.extend(yy)
                gf.extend([len(gf)] * len(yy))
    print("Финальный ранкер:", len(yf), "примеров", flush=True)
    save(
        "ranker_fit.json",
        {
            "users_available": len(rank_users),
            "examples": len(yf),
            "groups": len(set(gf)),
            "positive_share": float(np.mean(yf)),
            "features": [
                "max_rel",
                "mean_rel",
                "max_attr",
                "mean_attr",
                "source_count",
                "log_popularity",
                "graph_profile_cosine",
                "text_profile_cosine",
                "log_history_length",
                "history_positive_rate",
            ],
        },
    )
    ranker = CatBoostRanker(
        iterations=160,
        depth=5,
        learning_rate=0.08,
        loss_function="YetiRank",
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    ranker.fit(Pool(np.asarray(xf), np.asarray(yf), group_id=np.asarray(gf)))
    ranker.save_model(str(CACHE / "personal_ranker.cbm"))

    def evaluate(part):
        metrics = {
            name: []
            for name in [
                "Популярность",
                "i2i: релевантность",
                "i2i: аттрактивность",
                "i2i + CatBoost: релевантность",
                "i2i + CatBoost: аттрактивность",
            ]
        }
        recall_before = []
        recall_after = []
        attr_recall_before, attr_recall_after = [], []
        raw_attr_simple, raw_attr_ranked = [], []
        excluded_users = 0
        excluded_seen = 0
        target_count = 0
        examples = []
        lengths = {mode: [] for mode in ("rel", "attr")}
        fallback_users = {mode: 0 for mode in ("rel", "attr")}
        for j, u in enumerate(users):
            if j % 1000 == 0:
                print("Оценка", part, j, "/", len(users), flush=True)
            known = (u["history"] | u["fit"]) if part == "valid" else u["train"]
            positives = {i for i, y in u[part].items() if y == 1}
            excluded_seen += len(positives & set(known))
            targets = positives - set(known)
            if not targets:
                excluded_users += 1
                continue
            target_count += len(targets)
            pr = [int(i) for i in pop_order if i not in known][:10]
            metrics["Популярность"].append(ranking_metrics(pr, targets))
            for mode, ru in [("rel", "релевантность"), ("attr", "аттрактивность")]:
                ci, xx = candidate_features(known, mode)
                lengths[mode].append(len(ci))
                fallback_users[mode] += int(np.any(xx[:, 4] == 0))
                simple = ci[:10].tolist()
                pred = ranker.predict(xx)
                ranked = ci[np.lexsort((ci, -pred))[:10]].tolist()
                metrics["i2i: " + ru].append(ranking_metrics(simple, targets))
                metrics["i2i + CatBoost: " + ru].append(
                    ranking_metrics(ranked, targets)
                )
                if mode == "rel":
                    raw, _ = candidate_features(known, mode, use_filter=False)
                    recall_before.append(len(set(raw) & targets) / len(targets))
                    recall_after.append(len(set(ci) & targets) / len(targets))
                if mode == "attr":
                    raw, raw_x = candidate_features(known, mode, use_filter=False)
                    raw_order = raw[np.lexsort((raw, -ranker.predict(raw_x)))[:10]]
                    raw_attr_simple.append(ranking_metrics(raw[:10].tolist(), targets))
                    raw_attr_ranked.append(ranking_metrics(raw_order.tolist(), targets))
                    attr_recall_before.append(len(set(raw) & targets) / len(targets))
                    attr_recall_after.append(len(set(ci) & targets) / len(targets))
                if j < 3 and mode == "attr":
                    examples.append(
                        {
                            "user_index": j,
                            "known_positive_titles": [
                                meta.iloc[i]["title"] for i in anchors(known)[:3]
                            ],
                            "recommended_titles": [
                                meta.iloc[i]["title"] for i in ranked
                            ],
                            "hits": [i in targets for i in ranked],
                        }
                    )
        table = [
            {
                "method": name,
                **{
                    m: float(np.mean([row[m] for row in rows]))
                    for m in ["NDCG@10", "Recall@10"]
                },
                "users": len(rows),
            }
            for name, rows in metrics.items()
        ]
        return {
            "table": table,
            "excluded_users_no_eligible_target": excluded_users,
            "excluded_seen_positive_targets": excluded_seen,
            "eligible_positive_targets": target_count,
            "candidate_Recall@200_before": float(np.mean(recall_before)),
            "candidate_Recall@200_after": float(np.mean(recall_after)),
            "attr_candidate_Recall@200_before": float(np.mean(attr_recall_before)),
            "attr_candidate_Recall@200_after": float(np.mean(attr_recall_after)),
            "attractiveness_without_filter": [
                {"method": name, **{m:float(np.mean([row[m] for row in rows])) for m in ("NDCG@10", "Recall@10")}, "users":len(rows)}
                for name,rows in (("i2i: аттрактивность без фильтра", raw_attr_simple),
                                  ("i2i + CatBoost: аттрактивность без фильтра", raw_attr_ranked))
            ],
            "examples": examples,
            "mean_candidate_count": {k: float(np.mean(v)) for k, v in lengths.items()},
            "users_with_popularity_fallback": fallback_users,
            "checked": [
                "unique candidates",
                "no known items",
                "finite features",
                "10 to M candidates",
            ],
        }

    valid = evaluate("valid")
    save("validation.json", valid)
    # Все параметры уже зафиксированы; test открывается только в этой оценке.
    final = evaluate("test")
    save("test.json", final)
    pd.DataFrame(final["table"]).to_csv(OUT / "final_metrics.csv", index=False)
    print(pd.DataFrame(final["table"]).to_string(index=False), flush=True)
    # Примеры пар для качественного анализа, без пользовательских идентификаторов.
    examples = []
    for kept in (False, True):
        ix = np.flatnonzero((split >= 8) & (keep == kept))
        chosen = rng.choice(ix, size=min(8, len(ix)), replace=False)
        for j in chosen:
            examples.append(
                {
                    "anchor": meta.iloc[a[j]]["title"],
                    "candidate": meta.iloc[b[j]]["title"],
                    "kept": bool(kept),
                    "relevance": float(rel_score[j]),
                    "attractiveness": float(attr_score[j]),
                    "proxy_label": int(label[j]),
                }
            )
    save("pair_examples.json", examples)
    (CACHE / "ranking_complete.json").write_text(
        json.dumps({"status": "complete", "final_results": "results/test.json"})
    )
    print("Ранжирование и оценка завершены", flush=True)
