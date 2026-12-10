from __future__ import annotations

from collections.abc import Iterable, Sequence
import math


def recall_at_k(retrieved: Sequence[str], gold: set[str], k: int = 5) -> float:
    if not gold:
        return 0.0
    return len(set(retrieved[:k]) & gold) / len(gold)


def precision_at_k(retrieved: Sequence[str], gold: set[str], k: int = 5) -> float:
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    return len(set(top_k) & gold) / len(top_k)


def reciprocal_rank(retrieved: Sequence[str], gold: set[str], k: int = 10) -> float:
    for rank, chunk_id in enumerate(retrieved[:k], start=1):
        if chunk_id in gold:
            return 1 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold: set[str], k: int = 5) -> float:
    if not gold:
        return 0.0
    gains = [1.0 if chunk_id in gold else 0.0 for chunk_id in retrieved[:k]]
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    ideal = min(len(gold), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal))
    return dcg / idcg if idcg else 0.0


def citation_accuracy(cited_pages: Iterable[int], gold_pages: set[int]) -> float:
    cited = list(cited_pages)
    if not cited:
        return 0.0 if gold_pages else 1.0
    return len(set(cited) & gold_pages) / len(set(cited))


def citation_recall(cited_pages: Iterable[int], gold_pages: set[int]) -> float:
    cited = set(cited_pages)
    if not gold_pages:
        return 1.0 if not cited else 0.0
    return len(cited & gold_pages) / len(gold_pages)


def calibrate_threshold(scores_and_labels: Sequence[tuple[float, bool]]) -> float | None:
    if not scores_and_labels:
        return None
    candidates = sorted({score for score, _ in scores_and_labels}, reverse=True)
    best_threshold = candidates[0]
    best_f1 = -1.0
    for threshold in candidates:
        predicted = [score >= threshold for score, _ in scores_and_labels]
        true_positive = sum(pred and label for pred, (_, label) in zip(predicted, scores_and_labels, strict=True))
        false_positive = sum(pred and not label for pred, (_, label) in zip(predicted, scores_and_labels, strict=True))
        false_negative = sum(not pred and label for pred, (_, label) in zip(predicted, scores_and_labels, strict=True))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return best_threshold
