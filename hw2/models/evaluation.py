"""Метрики считают все допустимые цели, в том числе не найденные retrieval."""

import numpy as np


def ranking_metrics(recommendations, targets, k=10):
    targets = set(targets)
    if not targets:
        return None
    if len(recommendations) != len(set(recommendations)):
        raise ValueError("Дубликаты в выдаче")
    hit = np.array([i in targets for i in recommendations[:k]], dtype=float)
    discount = 1 / np.log2(np.arange(2, len(hit) + 2))
    ideal = np.sum(1 / np.log2(np.arange(2, min(k, len(targets)) + 2)))
    return {
        "NDCG@10": float(hit @ discount / ideal),
        "Recall@10": float(hit.sum() / len(targets)),
    }


def grouped_ndcg(labels, scores, k=10):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if not labels.sum():
        return None
    idx = np.argsort(-scores, kind="stable")[:k]
    ideal = np.sort(labels)[::-1][:k]
    weights = 1 / np.log2(np.arange(2, len(idx) + 2))
    return float((labels[idx] * weights).sum() / (ideal * weights).sum())
