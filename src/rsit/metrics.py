"""Retrieval metrics usable with Python lists, NumPy arrays, or torch tensors."""

from __future__ import annotations

from typing import Any, Iterable, Sequence
import math


def _rows(scores: Any) -> list[list[float]]:
    if hasattr(scores, "detach"):
        scores = scores.detach().cpu().tolist()
    elif hasattr(scores, "tolist"):
        scores = scores.tolist()
    return [[float(value) for value in row] for row in scores]


def _positive_set(values: Iterable[int]) -> set[int]:
    return {int(value) for value in values}


def retrieval_metrics(scores: Any, relevance: Sequence[Iterable[int]], ks: tuple[int, ...] = (1, 5, 10)) -> dict[str, float]:
    rows = _rows(scores)
    if not rows or not rows[0]:
        raise ValueError("Retrieval scores must be nonempty")
    width = len(rows[0])
    if any(len(row) != width or any(not math.isfinite(v) for v in row) for row in rows):
        raise ValueError("Scores must be rectangular and finite")
    if any(k < 1 for k in ks):
        raise ValueError("Recall cutoffs must be positive")
    if len(rows) != len(relevance):
        raise ValueError("scores and relevance must contain the same number of queries")
    output: dict[str, float] = {}
    relevance = [_positive_set(values) for values in relevance]
    if any(not values or min(values) < 0 or max(values) >= width for values in relevance):
        raise ValueError("Every query must have valid positive candidate indices")
    for k in ks:
        hits = 0
        for row, relevant in zip(rows, relevance):
            positives = _positive_set(relevant)
            ranking = sorted(range(len(row)), key=lambda index: row[index], reverse=True)[:k]
            hits += int(any(index in positives for index in ranking))
        output[f"R@{k}"] = 100.0 * hits / max(1, len(rows))
    return output


def mean_recall(*metric_groups: dict[str, float]) -> float:
    values = [value for group in metric_groups for key, value in group.items() if key.startswith("R@")]
    return sum(values) / max(1, len(values))
