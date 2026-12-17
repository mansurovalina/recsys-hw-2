"""Первый этап. Все checkpoint-файлы локальны и исключены из git."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/zen_matplotlib")
import argparse
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from scipy.sparse import save_npz
from models.data import prepare_sample, split_users, load_metadata
from models.lightgcn import fit_lightgcn, top_neighbors

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
args = parser.parse_args()
cache = args.cache_dir
cache.mkdir(parents=True, exist_ok=True)
cfg = json.loads((ROOT / "config.json").read_text())
started = time.time()


def status(stage, **extra):
    (cache / "progress.json").write_text(
        json.dumps(
            {"stage": stage, "elapsed_seconds": time.time() - started, **extra},
            indent=2,
        )
    )
    print(stage, extra, flush=True)


sample_path = cache / "sample.json"
if not sample_path.exists():
    prepare_sample(args.data_dir, sample_path, cfg["sample_users"])
sample = json.loads(sample_path.read_text())
users = split_users(sample["users"])
if not (cache / "prepared.json").exists():
    status("Готовлю каталог и метаданные")
    count = Counter(i for u in users for i, y in u["history"].items() if y == 1)
    catalog = [
        i
        for i, n in sorted(count.items(), key=lambda p: (-p[1], p[0]))
        if n >= cfg["min_history_positives"]
    ][: cfg["catalog_limit"]]
    meta, full_metadata = load_metadata(args.data_dir, catalog)
    # Метаданные не ограничивают каталог: пропуски превращаются в пустой текст.
    meta.to_csv(cache / "metadata.csv", index=True)
    mapped = {i: j for j, i in enumerate(catalog)}
    serial = []
    for u in users:
        row = {"user": u["user"]}
        for part in ("history", "fit", "valid", "test", "train"):
            row[part] = {str(mapped[i]): y for i, y in u[part].items() if i in mapped}
        serial.append(row)
    stats = sample["stats"] | {
        "catalog_items": len(catalog),
        "full_metadata_items": full_metadata,
        "sample_train_positives": sum(sum(u["train"].values()) for u in users),
        "sample_test_positives": sum(sum(u["test"].values()) for u in users),
        "catalog_test_positives": sum(sum(u["test"].values()) for u in serial),
        "catalog_test_ratings": sum(len(u["test"]) for u in serial),
        "catalog_train_ratings": sum(len(u["train"]) for u in serial),
        "catalog_history_ratings": sum(len(u["history"]) for u in serial),
        "catalog_history_positives": sum(sum(u["history"].values()) for u in serial),
    }
    (cache / "prepared.json").write_text(
        json.dumps({"catalog": catalog, "users": serial, "stats": stats})
    )
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False)
    )
    print(stats, flush=True)
prepared = json.loads((cache / "prepared.json").read_text())
rows = [{int(k): v for k, v in u["history"].items()} for u in prepared["users"]]
if not (cache / "lightgcn.npz").exists():
    status("Обучаю LightGCN")
    uv, iv, loss = fit_lightgcn(
        rows,
        len(prepared["catalog"]),
        cfg["embedding_dim"],
        cfg["lightgcn_layers"],
        cfg["lightgcn_epochs"],
        cfg["seed"],
    )
    np.savez_compressed(cache / "lightgcn.npz", users=uv, items=iv, loss=loss)
    (ROOT / "results" / "lightgcn_loss.json").write_text(json.dumps(loss))
if not (cache / "text.npz").exists():
    status("Обучаю текстовый энкодер TF-IDF + SVD")
    meta = pd.read_csv(cache / "metadata.csv", dtype=str).fillna("")
    text = (
        meta["title"]
        + " "
        + meta["title"]
        + " "
        + meta["content"].str[: cfg["text_chars"]]
    ).tolist()
    tfidf = TfidfVectorizer(
        max_features=cfg["text_max_features"],
        min_df=3,
        max_df=0.7,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrix = tfidf.fit_transform(text)
    svd = TruncatedSVD(cfg["text_svd_dim"], random_state=cfg["seed"])
    vectors = normalize(svd.fit_transform(matrix)).astype("float32")
    np.savez_compressed(
        cache / "text.npz",
        items=vectors,
        explained_variance=svd.explained_variance_ratio_.sum(),
    )
    save_npz(cache / "tfidf.npz", matrix)
    import joblib

    joblib.dump((tfidf, svd), cache / "text_encoder.joblib")
if not (cache / "neighbors.npz").exists():
    status("Строю i2i-списки")
    g = np.load(cache / "lightgcn.npz")["items"]
    t = np.load(cache / "text.npz")["items"]
    gi, gs = top_neighbors(g, cfg["neighbors_per_source"])
    ti, ts = top_neighbors(t, cfg["neighbors_per_source"])
    np.savez_compressed(
        cache / "neighbors.npz",
        graph_ids=gi,
        graph_scores=gs,
        text_ids=ti,
        text_scores=ts,
    )
status("Этап подготовки завершён", checkpoint_files=[p.name for p in cache.iterdir()])
