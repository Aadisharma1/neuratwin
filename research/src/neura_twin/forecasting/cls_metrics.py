"""Classification metrics for the burnout-risk label.

Dependency-free and deterministic: AUROC is the rank-based
Mann–Whitney formulation (handles ties exactly), and precision /
recall / F1 are thresholded counts with explicit denominators — a rate
is never reported without its numerator and denominator, per the
statistical analysis plan.
"""

from __future__ import annotations

from typing import Any, Sequence


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Area under the ROC curve via the rank statistic.

    1.0 = perfect ranking, 0.5 = chance. Ties receive mid-ranks. With no
    positives or no negatives the metric is undefined and ``nan`` is
    returned rather than a fake value.
    """
    positives = [s for s, y in zip(scores, labels) if y]
    negatives = [s for s, y in zip(scores, labels) if not y]
    if not positives or not negatives:
        return float("nan")
    combined = sorted(
        range(len(scores)), key=lambda i: scores[i]
    )
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(combined):
        j = i
        while j + 1 < len(combined) and scores[combined[j + 1]] == scores[combined[i]]:
            j += 1
        mid_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[combined[k]] = mid_rank
        i = j + 1
    rank_sum_pos = sum(r for r, y in zip(ranks, labels) if y)
    n_pos, n_neg = len(positives), len(negatives)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2
    return u / (n_pos * n_neg)


def precision_recall_f1(
    predicted: Sequence[bool], actual: Sequence[bool]
) -> dict[str, Any]:
    """Precision, recall, F1 with explicit numerators and denominators."""
    tp = sum(1 for p, a in zip(predicted, actual) if p and a)
    fp = sum(1 for p, a in zip(predicted, actual) if p and not a)
    fn = sum(1 for p, a in zip(predicted, actual) if not p and a)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall)
        else None
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_predicted_positive": tp + fp,
        "n_actual_positive": tp + fn,
        "n": len(predicted),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
