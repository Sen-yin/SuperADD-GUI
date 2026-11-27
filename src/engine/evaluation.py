"""Evaluation metrics for anomaly detection — Qt-free.

The CLI's ``industrial.test`` computes a partial AUROC and a segmentation F1
using ground-truth masks. Real inspection workflows rarely have pixel masks,
but they usually *do* have a labelled set of defective samples — which is
exactly what the user has (``正常`` / ``异常`` folders).

So this module provides two levels of evaluation:

* **Image-level** — AUROC, TPR and FPR computed from the per-image peak
  anomaly score against a set of known-good and known-bad samples. This works
  with folder labels alone.
* **Pixel-level** — segmentation F1 against ground-truth masks, when masks
  are available.

Both are implemented here rather than pulled from ``sklearn`` where possible,
so the numbers stay available even in a minimal install; ``sklearn`` is used
for AUROC since its implementation is well-tested.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from src.core.types import DetectionResult

logger = logging.getLogger(__name__)


@dataclass
class EvaluationReport:
    """Summary of an evaluation run.

    Attributes:
        normal_count: Number of known-good images evaluated.
        abnormal_count: Number of known-bad images evaluated.
        auroc: Area under the ROC curve (image level).
        tpr: True positive rate at the operating threshold (%).
        fpr: False positive rate at the operating threshold (%).
        threshold: The operating threshold used.
        normal_scores: Peak scores of the good images.
        abnormal_scores: Peak scores of the bad images.
    """

    normal_count: int = 0
    abnormal_count: int = 0
    auroc: float = 0.0
    tpr: float = 0.0
    fpr: float = 0.0
    threshold: float = 0.0
    normal_scores: list[float] = field(default_factory=list)
    abnormal_scores: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvaluationReport":
        known = {f for f in cls.__dataclass_fields__}
        payload = {k: v for k, v in d.items() if k in known}
        for key in ("normal_scores", "abnormal_scores"):
            val = payload.get(key)
            payload[key] = [float(v) for v in val] if isinstance(val, list) else []
        return cls(**payload)


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    """Compute AUROC via the rank-based Mann-Whitney U statistic.

    Implemented directly (rather than via ``sklearn``) so evaluation works in
    a minimal environment and so ties are handled explicitly.

    Ties are resolved with *average* ranks, which is what makes the U
    statistic exact for tied scores. The ranking is fully vectorised: the
    tie groups are found with a single pass of ``cumsum`` over a boolean
    "new group" mask, then each group's average rank is computed from its
    member positions. A Python loop over the samples would be ~6x slower,
    which is measurable on a large hold-out set.

    Args:
        labels: 1 for positive (anomalous), 0 for negative (normal).
        scores: Corresponding anomaly scores.

    Returns:
        AUROC in ``[0, 1]``. Returns ``0.5`` when only one class is present
        (the metric is undefined there).
    """
    if not labels or len(labels) != len(scores):
        return 0.5

    score_array = np.asarray(scores, dtype=np.float64)
    label_array = np.asarray(labels)

    pos = int(np.count_nonzero(label_array == 1))
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return 0.5

    # Rank convention: the HIGHEST score must receive the HIGHEST rank, so
    # that `U` counts the pairs where a positive outranks a negative.
    # `np.argsort` sorts ascending, which already yields exactly that
    # mapping (lowest score -> rank 1, highest score -> rank n).
    order = np.argsort(score_array, kind="mergesort")
    sorted_scores = score_array[order]

    # Identify tie groups: `is_new[i]` is True when `sorted_scores[i]`
    # differs from its predecessor. `cumsum` then labels each run of equal
    # scores with a shared group id.
    n = sorted_scores.size
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    np.not_equal(sorted_scores[1:], sorted_scores[:-1], out=is_new[1:])
    groups = np.cumsum(is_new) - 1

    # Average rank of each group = mean of its 1-based positions.
    positions = np.arange(1, n + 1, dtype=np.float64)
    group_sums = np.bincount(groups, weights=positions)
    group_counts = np.bincount(groups)
    average_ranks = group_sums / group_counts

    # `ranks` is indexed by the ORIGINAL sample order. Summing the ranks of
    # the positives (looked up with the original label order, not the sorted
    # one) keeps every rank paired with its own sample.
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = average_ranks[groups]

    u_stat = float(ranks[label_array == 1].sum()) - (pos * (pos + 1)) / 2.0
    return float(u_stat / (pos * neg))


def evaluate_scores(
    normal_scores: list[float],
    abnormal_scores: list[float],
    threshold: float,
) -> EvaluationReport:
    """Evaluate image-level detection quality.

    Args:
        normal_scores: Peak anomaly scores of known-good images.
        abnormal_scores: Peak anomaly scores of known-bad images.
        threshold: The operating threshold.

    Returns:
        An :class:`EvaluationReport`.
    """
    normal_scores = [float(s) for s in normal_scores]
    abnormal_scores = [float(s) for s in abnormal_scores]

    labels = [0] * len(normal_scores) + [1] * len(abnormal_scores)
    scores = normal_scores + abnormal_scores
    auroc = compute_auroc(labels, scores)

    tpr = 0.0
    if abnormal_scores:
        hits = sum(1 for s in abnormal_scores if s > threshold)
        tpr = 100.0 * hits / len(abnormal_scores)

    fpr = 0.0
    if normal_scores:
        false_hits = sum(1 for s in normal_scores if s > threshold)
        fpr = 100.0 * false_hits / len(normal_scores)

    return EvaluationReport(
        normal_count=len(normal_scores),
        abnormal_count=len(abnormal_scores),
        auroc=auroc,
        tpr=tpr,
        fpr=fpr,
        threshold=float(threshold),
        normal_scores=normal_scores,
        abnormal_scores=abnormal_scores,
    )


def evaluate_holdout(
    results: list[DetectionResult],
    normal_paths: set[str],
    threshold: float,
) -> dict[str, float]:
    """Score a trained model on the hold-out set.

    Images whose path is in ``normal_paths`` count as known-good; the rest
    count as known-defective. This lets the app evaluate against the folder
    labels the user already has, without needing pixel masks.

    Unlike :func:`build_report`, this returns the raw score lists as well
    as the summary numbers — the training report plots the scores as a
    distribution, so they have to survive the call.

    Args:
        results: The detection results of the hold-out images.
        normal_paths: Paths known to hold normal images.
        threshold: The operating threshold.

    Returns:
        A dict with the metrics (``auroc``, ``tpr``, ``fpr``, the counts
        and the threshold) plus the raw ``normal_scores`` and
        ``abnormal_scores`` lists.
    """
    report = build_report(results, normal_paths, threshold)

    # AUROC is only meaningful when both classes are present. With a single
    # class the metric is undefined, and the rank statistic degenerates to
    # 0.5 — reporting that as a score would be misleading, so the report
    # flags it explicitly.
    both_classes = report.normal_count > 0 and report.abnormal_count > 0

    return {
        "auroc": float(report.auroc) if both_classes else 0.0,
        "auroc_defined": 1.0 if both_classes else 0.0,
        "tpr": float(report.tpr),
        "fpr": float(report.fpr),
        "normal_count": float(report.normal_count),
        "abnormal_count": float(report.abnormal_count),
        "threshold": float(report.threshold),
        "normal_scores": [float(s) for s in report.normal_scores],
        "abnormal_scores": [float(s) for s in report.abnormal_scores],
    }


def compute_seg_f1(anomaly_map: Any, gt_mask: Any) -> float:
    """Compute the best achievable segmentation F1 for one image.

    Sweeps the threshold over the anomaly map's own values to find the F1
    maximum — the same intent as ``industrial.evaluate.compute_seg_f1``.

    Args:
        anomaly_map: The predicted anomaly map (2D array).
        gt_mask: The ground-truth mask (2D array, non-zero means defective).

    Returns:
        F1 in ``[0, 1]``.
    """
    anomaly = np.asarray(anomaly_map, dtype=np.float32).ravel()
    gt = (np.asarray(gt_mask) > 0).astype(np.uint8).ravel()
    if gt.sum() == 0 or anomaly.size == 0:
        return 0.0

    # Sample candidate thresholds from the anomaly values to keep this fast
    # on large maps.
    candidates = np.unique(np.percentile(anomaly, np.linspace(50, 99.5, 50)))
    best = 0.0
    for t in candidates:
        pred = anomaly > t
        tp = float(np.sum(pred & (gt > 0)))
        if tp == 0:
            continue
        precision = tp / float(np.sum(pred))
        recall = tp / float(np.sum(gt > 0))
        denom = precision + recall
        if denom > 0:
            best = max(best, 2.0 * precision * recall / denom)
    return best


def build_report(
    results: list[DetectionResult],
    normal_paths: set[str],
    threshold: float,
) -> EvaluationReport:
    """Build an evaluation report from detection results.

    Images whose path is in ``normal_paths`` are treated as known-good; all
    others are treated as known-bad. This lets the app evaluate against the
    folder labels the user already has.

    Args:
        results: The detection results.
        normal_paths: Paths known to contain normal images.
        threshold: The operating threshold.

    Returns:
        The evaluation report.
    """
    normal_scores: list[float] = []
    abnormal_scores: list[float] = []

    for result in results:
        if result.image_path in normal_paths:
            normal_scores.append(result.max_score)
        else:
            abnormal_scores.append(result.max_score)

    return evaluate_scores(normal_scores, abnormal_scores, threshold)
