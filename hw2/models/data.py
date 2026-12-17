"""Потоковое чтение данных и воспроизводимые разбиения без test leakage."""

import csv
import gzip
import hashlib
import heapq
import json
from collections import Counter
from pathlib import Path

SEED = 42


def stable_int(value):
    return int.from_bytes(
        hashlib.blake2b(str(value).encode(), digest_size=8).digest(), "big"
    )


def ratings(text):
    # В исходном CSV ключи — строковые числовые ID; значения — числа.
    # json.loads, в отличие от eval, не исполняет содержимое файла.
    result = json.loads(text.replace("'", '"'))
    if not all(str(k).lstrip("-").isdigit() and v in (0, 1) for k, v in result.items()):
        raise ValueError("Неожиданный формат оценок")
    return result


def prepare_sample(data_dir, output, n_users=6000):
    data_dir, output = Path(data_dir), Path(output)
    csv.field_size_limit(20_000_000)
    heap, total_users, eligible = [], 0, 0
    train_items, test_items = set(), set()
    counts = Counter()
    with gzip.open(data_dir / "user_ratings.gz", "rt") as f:
        for row in csv.DictReader(f):
            tr, te = ratings(row["trainRatings"]), ratings(row["testRatings"])
            total_users += 1
            train_items.update(tr)
            test_items.update(te)
            counts.update(
                {"train_" + str(y): n for y, n in Counter(tr.values()).items()}
            )
            counts.update(
                {"test_" + str(y): n for y, n in Counter(te.values()).items()}
            )
            if len(tr) >= 30 and sum(tr.values()) >= 5:
                eligible += 1
                key = stable_int(f"{SEED}:{row['userId']}")
                entry = (-key, row["userId"], tr, te)
                if len(heap) < n_users:
                    heapq.heappush(heap, entry)
                elif key < -heap[0][0]:
                    heapq.heapreplace(heap, entry)
            if total_users % 20000 == 0:
                print("Прочитано пользователей:", total_users, flush=True)
    users = [
        {"user": u, "train": tr, "test": te}
        for _, u, tr, te in sorted(heap, reverse=True)
    ]
    meta = {
        "full_users": total_users,
        "eligible_users": eligible,
        "full_items": len(train_items | test_items),
        "full_train_items": len(train_items),
        "full_test_items": len(test_items),
        "ratings": dict(counts),
        "sample_users": len(users),
        "sample_train": sum(len(u["train"]) for u in users),
        "sample_test": sum(len(u["test"]) for u in users),
        "sample_items": len(
            set().union(*(set(u["train"]) | set(u["test"]) for u in users))
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"users": users, "stats": meta}, ensure_ascii=False))
    print(meta, flush=True)
    return users, meta


def split_users(users):
    """Стратифицированные 60/20/20% внутри пользователя; времени в файле нет."""
    import numpy as np

    result = []
    for user in users:
        rng = np.random.default_rng(stable_int(f"{SEED}:split:{user['user']}"))
        pieces = [dict(), dict(), dict()]
        for label in (0, 1):
            ids = sorted(k for k, v in user["train"].items() if v == label)
            rng.shuffle(ids)
            n = len(ids)
            a, b = int(0.6 * n), int(0.8 * n)
            for dest, vals in zip(pieces, (ids[:a], ids[a:b], ids[b:])):
                dest.update({i: label for i in vals})
        result.append(
            {
                "user": user["user"],
                "history": pieces[0],
                "fit": pieces[1],
                "valid": pieces[2],
                "test": user["test"],
                "train": user["train"],
            }
        )
    return result


def load_metadata(data_dir, catalog):
    csv.field_size_limit(20_000_000)
    import pandas as pd

    wanted, rows, total = set(catalog), [], 0
    with gzip.open(Path(data_dir) / "item_meta.gz", "rt") as f:
        for row in csv.DictReader(f):
            total += 1
            if row["itemId"] in wanted:
                rows.append(
                    {
                        "item": row["itemId"],
                        "title": row["title"],
                        "content": row["content"],
                    }
                )
    df = (
        pd.DataFrame(rows)
        .drop_duplicates("item")
        .set_index("item")
        .reindex(catalog)
        .fillna("")
    )
    return df, total
