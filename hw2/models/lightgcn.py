"""LightGCN: нормированное распространение ID-векторов, лекция 12, с. 52."""

import numpy as np
import torch
from torch import nn


def fit_lightgcn(history, n_items, dim=32, layers=2, epochs=25, seed=42):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    n_users = len(history)
    positive = [
        (u, i) for u, row in enumerate(history) for i, y in row.items() if y == 1
    ]
    users, items = np.array(positive, dtype=np.int64).T
    negatives = [
        np.array([i for i, y in row.items() if y == 0], dtype=np.int64)
        for row in history
    ]
    eligible = np.array([len(negatives[u]) > 0 for u in users])
    fit_users, fit_items = users[eligible], items[eligible]
    src = np.concatenate([users, items + n_users])
    dst = np.concatenate([items + n_users, users])
    degree = np.bincount(src, minlength=n_users + n_items).clip(1)
    weight = 1 / np.sqrt(degree[src] * degree[dst])
    adjacency = torch.sparse_coo_tensor(
        np.stack([src, dst]),
        weight.astype("float32"),
        (n_users + n_items, n_users + n_items),
    ).coalesce()
    embedding = nn.Embedding(n_users + n_items, dim)
    nn.init.normal_(embedding.weight, std=0.1)
    optimizer = torch.optim.Adam(embedding.parameters(), lr=0.015)

    def propagate():
        x = embedding.weight
        values = [x]
        for _ in range(layers):
            x = torch.sparse.mm(adjacency, x)
            values.append(x)
        return torch.stack(values).mean(0)

    losses = []
    for epoch in range(epochs):
        # Явные отрицательные оценки из history, а не случайные ненаблюдавшиеся items.
        ids = rng.choice(len(fit_users), size=min(60000, len(fit_users)), replace=False)
        u, pos = fit_users[ids], fit_items[ids]
        neg = np.array([rng.choice(negatives[j]) for j in u])
        optimizer.zero_grad()
        z = propagate()
        zu, zp, zn = z[u], z[pos + n_users], z[neg + n_users]
        bpr = torch.nn.functional.softplus(-(zu * (zp - zn)).sum(1)).mean()
        reg = (
            embedding.weight[u].square().mean()
            + embedding.weight[pos + n_users].square().mean()
            + embedding.weight[neg + n_users].square().mean()
        )
        loss = bpr + 0.001 * reg
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        print(f"LightGCN {epoch + 1:02d}/{epochs}: loss={losses[-1]:.5f}", flush=True)
    with torch.no_grad():
        z = propagate().numpy()
    return z[:n_users], z[n_users:], losses


def top_neighbors(vectors, k=60, batch=256):
    """Точный cosine top-k блоками; полная матрица item×item не сохраняется."""
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    x = vectors / np.maximum(norm, 1e-12)
    all_ids, all_scores = [], []
    for start in range(0, len(x), batch):
        score = x[start : start + batch] @ x.T
        score[np.arange(len(score)), np.arange(start, start + len(score))] = -np.inf
        idx = np.argpartition(-score, kth=k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(score, idx, axis=1)
        # Stable tie break: candidate index.
        order = np.lexsort((idx, -vals), axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        all_ids.append(idx.astype("int32"))
        all_scores.append(np.take_along_axis(score, idx, axis=1).astype("float32"))
    return np.concatenate(all_ids), np.concatenate(all_scores)
