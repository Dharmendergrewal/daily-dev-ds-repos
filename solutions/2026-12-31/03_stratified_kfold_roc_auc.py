"""
Day 1 - Solution 3 (Data Science / Probabilistic Evaluation & Cross-Validation)
Topic: Exact O(N log N) ROC-AUC (Tie-Aware Mann-Whitney) & Stratified K-Fold Splitter

Problem:
Implement tie-aware ROC-AUC computation in O(N log N) time using average rank
statistics alongside a deterministic Stratified K-Fold splitter that preserves
class ratios across folds without external ML library dependencies.
"""

from __future__ import annotations

from collections.abc import Iterator
import numpy as np
from numpy.typing import NDArray


def roc_auc_score_exact(
    y_true: NDArray[np.int_],
    y_score: NDArray[np.float64],
) -> float:
    """Compute exact tie-aware ROC-AUC in O(N log N) via Mann-Whitney U rank sum."""
    if y_true.shape != y_score.shape or y_true.ndim != 1:
        raise ValueError("y_true and y_score must be 1D arrays of identical length.")
    positives = y_true == 1
    n_pos = int(np.sum(positives))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires at least one positive and one negative sample.")

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]

    # Assign 1-based average ranks for tied scores in vectorized O(N)
    n = len(sorted_scores)
    diffs = np.concatenate(([True], sorted_scores[1:] != sorted_scores[:-1], [True]))
    bounds = np.flatnonzero(diffs)
    counts = np.diff(bounds)
    avg_ranks_per_group = 0.5 * (bounds[:-1] + 1 + bounds[1:])
    ranks_sorted = np.repeat(avg_ranks_per_group, counts)

    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted

    pos_rank_sum = float(np.sum(ranks[positives]))
    u_stat = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return u_stat / (n_pos * n_neg)


def stratified_kfold_indices(
    y: NDArray[np.int_],
    n_splits: int = 5,
    seed: int = 42,
) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Yield (train_idx, val_idx) preserving class proportions across folds."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")
    rng = np.random.default_rng(seed)
    fold_buckets: list[list[NDArray[np.intp]]] = [[] for _ in range(n_splits)]

    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        rng.shuffle(cls_idx)
        if len(cls_idx) < n_splits:
            raise ValueError(f"Class {cls} has fewer samples ({len(cls_idx)}) than n_splits={n_splits}.")
        for fold_id, chunk in enumerate(np.array_split(cls_idx, n_splits)):
            fold_buckets[fold_id].append(chunk)

    all_indices = np.arange(len(y))
    for fold_id in range(n_splits):
        val_idx = np.sort(np.concatenate(fold_buckets[fold_id]))
        mask = np.ones(len(y), dtype=bool)
        mask[val_idx] = False
        yield all_indices[mask], val_idx


if __name__ == "__main__":
    labels = np.array([0, 0, 1, 1])
    scores_tied = np.array([0.1, 0.5, 0.5, 0.9])
    # Pair outcomes: (0.9>0.1)=1, (0.9>0.5)=1, (0.5>0.1)=1, (0.5==0.5)=0.5 -> 3.5 / 4 = 0.875
    auc = roc_auc_score_exact(labels, scores_tied)
    assert np.isclose(auc, 0.875), f"Expected 0.875, got {auc}"

    imbalanced_y = np.array([0] * 80 + [1] * 20)
    val_ratios = [
        float(np.mean(imbalanced_y[val]))
        for _, val in stratified_kfold_indices(imbalanced_y, n_splits=5)
    ]
    assert all(np.isclose(r, 0.20) for r in val_ratios), f"Stratification drift: {val_ratios}"
    print(f"[PASS] 03_stratified_kfold_roc_auc | tie-aware AUC={auc:.3f}, fold ratios={val_ratios}")
