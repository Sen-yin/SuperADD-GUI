"""Tests for the evaluation metrics."""
import numpy as np
import pytest

from src.core.types import DetectionResult
from src.engine.evaluation import (
    EvaluationReport,
    compute_auroc,
    evaluate_holdout,
    evaluate_scores,
)


class TestComputeAuroc:
    def test_separable_is_one(self):
        assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0

    def test_inverted_is_zero(self):
        # Positives score LOWER than negatives — the model got it backwards.
        assert compute_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0

    def test_single_class_is_undefined(self):
        assert compute_auroc([1, 1, 1], [0.1, 0.2, 0.3]) == 0.5
        assert compute_auroc([0, 0], [0.1, 0.2]) == 0.5

    def test_all_tied_is_half(self):
        assert compute_auroc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5

    def test_empty_is_half(self):
        assert compute_auroc([], []) == 0.5

    def test_mismatched_lengths_is_half(self):
        assert compute_auroc([0, 1], [0.5]) == 0.5

    def test_ties_contribute_half(self):
        # A tie between one positive and one negative must count as 0.5.
        auroc = compute_auroc([0, 1], [0.5, 0.5])
        assert auroc == 0.5

    def test_matches_sklearn(self):
        sklearn = pytest.importorskip("sklearn.metrics")
        rng = np.random.default_rng(1234)
        for _ in range(200):
            n = int(rng.integers(4, 60))
            labels = rng.integers(0, 2, n)
            if len(set(labels)) < 2:
                continue
            scores = rng.normal(size=n).round(3)
            expected = sklearn.roc_auc_score(labels, scores)
            actual = compute_auroc(list(labels), list(scores))
            assert abs(actual - expected) < 1e-9

    def test_matches_sklearn_with_heavy_ties(self):
        """The vectorised ranking must handle ties exactly like sklearn.

        The implementation resolves ties with *average* ranks. If the
        tie-group bookkeeping were wrong, a heavily-tied sample would
        silently produce a different AUROC — so compare against sklearn on
        quantised scores, where nearly every rank is shared.
        """
        sklearn = pytest.importorskip("sklearn.metrics")
        rng = np.random.default_rng(99)
        for _ in range(200):
            n = int(rng.integers(4, 80))
            labels = rng.integers(0, 2, n)
            if len(set(labels)) < 2:
                continue
            # Quantise hard so most samples share a score.
            scores = rng.normal(size=n).round(1)
            expected = sklearn.roc_auc_score(labels, scores)
            actual = compute_auroc(list(labels), list(scores))
            assert abs(actual - expected) < 1e-9

    def test_tie_groups_get_average_ranks(self):
        """Two tied samples share the rank in between.

        Scores ``[1, 3, 2, 2]`` must produce the average ranks
        ``[1, 4, 2.5, 2.5]`` — the tie group covers positions 2 and 3.

        The negatives sit at ranks 1 and 4, the tied positives at 2.5, so
        each positive beats one negative and loses to the other: U = 1 + 1
        and AUROC = 2 / (2*2) = 0.5.

        Reordering the labels to ``[0, 1, 1, 0]`` (negatives now at 1 and
        2.5, positives at 4 and 2.5) gives 0.875 — a different pairing of
        the same scores, so the value really does depend on the ranking.
        """
        assert compute_auroc([0, 0, 1, 1], [1.0, 3.0, 2.0, 2.0]) == pytest.approx(0.5)
        assert compute_auroc([0, 1, 1, 0], [1.0, 3.0, 2.0, 2.0]) == pytest.approx(0.875)

    def test_all_equal_scores_is_exactly_half(self):
        """Every pair is a tie, so U = pos*neg/2 and AUROC = 0.5."""
        n = 10
        labels = [0] * 5 + [1] * 5
        scores = [7.0] * n
        assert compute_auroc(labels, scores) == pytest.approx(0.5)

    def test_large_sample_is_exact(self):
        """A large, tie-free sample must give the exact analytic value."""
        n = 1000
        labels = [0] * n + [1] * n
        scores = [float(i) for i in range(n)] + [float(n + i) for i in range(n)]
        # Perfect separation.
        assert compute_auroc(labels, scores) == pytest.approx(1.0)


class TestEvaluateScores:
    def test_perfect_separation(self):
        report = evaluate_scores(
            normal_scores=[0.1, 0.2, 0.15],
            abnormal_scores=[0.9, 0.95, 0.85],
            threshold=0.5,
        )
        assert report.auroc == 1.0
        assert report.tpr == 100.0
        assert report.fpr == 0.0
        assert report.threshold == 0.5

    def test_threshold_too_high_catches_nothing(self):
        # The rule is `score > threshold`, so an unreachable threshold
        # flags neither the good nor the bad images.
        report = evaluate_scores(
            normal_scores=[0.1, 0.2],
            abnormal_scores=[0.9, 0.95],
            threshold=0.99,
        )
        assert report.tpr == 0.0
        assert report.fpr == 0.0

    def test_threshold_too_low_catches_everything(self):
        report = evaluate_scores(
            normal_scores=[0.1, 0.2],
            abnormal_scores=[0.9, 0.95],
            threshold=0.01,
        )
        assert report.tpr == 100.0
        assert report.fpr == 100.0

    def test_partial_overlap_is_reported(self):
        report = evaluate_scores(
            normal_scores=[0.1, 0.9],
            abnormal_scores=[0.4, 0.95],
            threshold=0.5,
        )
        assert report.tpr == 50.0   # one of two abnormal caught
        assert report.fpr == 50.0   # one of two normal falsely flagged

    def test_empty_inputs_are_safe(self):
        report = evaluate_scores([], [], 0.5)
        assert report.auroc == 0.5
        assert report.tpr == 0.0
        assert report.fpr == 0.0

    def test_report_records_counts_and_scores(self):
        report = evaluate_scores([0.1], [0.9], 0.5)
        assert report.normal_count == 1
        assert report.abnormal_count == 1
        assert report.normal_scores == [0.1]
        assert report.abnormal_scores == [0.9]
        assert report.to_dict()["auroc"] == report.auroc

    def test_report_roundtrip(self):
        report = evaluate_scores([0.1, 0.2], [0.9], 0.5)
        restored = EvaluationReport.from_dict(report.to_dict())
        assert restored == report


class TestEvaluateHoldout:
    def _result(self, path: str, score: float) -> DetectionResult:
        return DetectionResult(
            image_path=path,
            image_size=(1024, 1024),
            max_score=score,
            threshold=0.5,
            is_anomalous=score > 0.5,
        )

    def test_it_separates_normal_and_abnormal_scores(self):
        results = [
            self._result("a.png", 0.1),
            self._result("b.png", 0.2),
            self._result("c.png", 0.9),
            self._result("d.png", 0.95),
        ]
        metrics = evaluate_holdout(results, {"a.png", "b.png"}, 0.5)
        assert metrics["normal_count"] == 2
        assert metrics["abnormal_count"] == 2
        assert metrics["tpr"] == 100.0
        assert metrics["fpr"] == 0.0
        assert metrics["auroc"] == 1.0

    def test_it_records_the_raw_scores(self):
        results = [self._result("a.png", 0.1), self._result("c.png", 0.9)]
        metrics = evaluate_holdout(results, {"a.png"}, 0.5)
        assert metrics["normal_scores"] == [0.1]
        assert metrics["abnormal_scores"] == [0.9]

    def test_everything_is_abnormal_without_a_normal_set(self):
        results = [self._result("a.png", 0.9)]
        metrics = evaluate_holdout(results, set(), 0.5)
        assert metrics["normal_count"] == 0
        assert metrics["abnormal_count"] == 1

    def test_it_records_the_operating_threshold(self):
        metrics = evaluate_holdout([], set(), 0.42)
        assert metrics["threshold"] == pytest.approx(0.42)

    def test_auroc_is_undefined_without_both_classes(self):
        # AUROC needs a positive and a negative sample. With only the
        # defective ones, the metric is undefined — reporting the
        # degenerate 0.5 would be misleading.
        results = [self._result("a.png", 0.9), self._result("b.png", 0.95)]
        metrics = evaluate_holdout(results, set(), 0.5)
        assert metrics["auroc_defined"] == 0.0
        assert metrics["auroc"] == 0.0
        assert metrics["tpr"] == 100.0

    def test_auroc_is_defined_with_both_classes(self):
        results = [self._result("a.png", 0.1), self._result("b.png", 0.9)]
        metrics = evaluate_holdout(results, {"a.png"}, 0.5)
        assert metrics["auroc_defined"] == 1.0
        assert metrics["auroc"] == 1.0
