import math
import unittest

import numpy as np

from earbud_swallowing.metrics import (
    classification_metrics,
    cluster_resample_indices,
    paired_subject_bootstrap,
    probability_calibration,
    subject_clustered_bootstrap,
    swallowing_detection_metrics,
)


class MetricTests(unittest.TestCase):
    def test_confidence_on_a_bin_boundary_uses_the_lower_bin(self):
        probabilities = [[0.60, 0.30, 0.10], [0.65, 0.25, 0.10]]
        result = probability_calibration(["L", "LD"], probabilities)
        self.assertAlmostEqual(result["expected_calibration_error"], 0.525)

    def test_classification_reports_known_confusion_counts(self):
        result = classification_metrics(["L", "L", "LD", "NoM"], ["L", "LD", "LD", "NoM"])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["balanced_accuracy"], 5 / 6)
        self.assertEqual(result["classes"]["L"]["support"], 2)
        self.assertEqual(result["classes"]["LD"]["precision"], 0.5)

    def test_absent_class_is_explicit(self):
        result = classification_metrics(["L", "LD"], ["L", "LD"])
        self.assertEqual(result["balanced_accuracy"], 1.0)
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)
        self.assertEqual(result["classes"]["NoM"]["support"], 0)

    def test_binary_mapping_counts_cross_activity_confusion_as_detected(self):
        result = swallowing_detection_metrics(["L", "LD", "L", "NoM", "NoM"], ["LD", "L", "NoM", "NoM", "L"])
        self.assertAlmostEqual(result["sensitivity"], 2 / 3)
        self.assertEqual(result["specificity"], 0.5)
        self.assertAlmostEqual(result["precision"], 2 / 3)
        self.assertEqual(result["false_negative"], 1)

    def test_unobserved_binary_class_is_not_given_a_perfect_score(self):
        result = swallowing_detection_metrics(["L", "LD"], ["L", "LD"])
        self.assertTrue(math.isnan(result["specificity"]))

    def test_cluster_resample_keeps_whole_participants(self):
        groups = ["demo_group_a", "demo_group_a", "demo_group_b", "demo_group_b", "demo_group_b", "demo_group_c"]
        generator = np.random.default_rng(12)
        for _ in range(30):
            sample = cluster_resample_indices(groups, generator)
            counts = np.bincount(sample, minlength=len(groups))
            self.assertEqual(counts[0], counts[1])
            self.assertEqual(counts[2], counts[3])
            self.assertEqual(counts[3], counts[4])
            self.assertEqual(counts[0] + counts[2] + counts[5], 3)

    def test_identical_paired_predictions_have_exactly_zero_difference(self):
        truth = ["L", "LD", "NoM", "L", "LD", "NoM"]
        predictions = ["LD", "LD", "NoM", "L", "NoM", "NoM"]
        groups = ["demo_group_a"] * 3 + ["demo_group_b"] * 3
        result = paired_subject_bootstrap(truth, predictions, predictions, groups, n_bootstrap=60)
        self.assertEqual(result["estimate"], 0)
        self.assertEqual(result["ci_low"], 0)
        self.assertEqual(result["ci_high"], 0)
        self.assertEqual(result["valid_replicates"], 60)

    def test_participant_not_recording_sampling_controls_the_interval(self):
        truth = ["L"] * 5
        predictions = ["L", "L", "L", "L", "LD"]
        groups = ["demo_group_a"] * 4 + ["demo_group_b"]
        result = subject_clustered_bootstrap(
            truth, predictions, groups,
            metric=lambda target, predicted: float(np.mean(target == predicted)),
            n_bootstrap=200,
        )
        # Each participant can be sampled twice, so both all-correct and all-wrong draws occur.
        self.assertEqual(result["ci_low"], 0)
        self.assertEqual(result["ci_high"], 1)
        self.assertEqual(result["estimate"], 0.8)

    def test_bootstrap_is_seed_reproducible(self):
        arguments = (["L", "LD", "NoM"], ["L", "L", "NoM"], ["demo_group_a", "demo_group_b", "demo_group_c"])
        first = subject_clustered_bootstrap(*arguments, n_bootstrap=30, seed=100)
        second = subject_clustered_bootstrap(*arguments, n_bootstrap=30, seed=100)
        self.assertEqual(first, second)

    def test_invalid_inputs_fail_before_bootstrapping(self):
        for truth, predicted, groups in [([], [], []), (["L"], ["L", "LD"], ["demo_group_a"]),
                                         (["L"], ["unknown"], ["demo_group_a"]),
                                         (["L"], ["L"], []), (["L"], ["L"], [""])]:
            with self.subTest(truth=truth, predicted=predicted, groups=groups):
                with self.assertRaises(ValueError):
                    subject_clustered_bootstrap(truth, predicted, groups, n_bootstrap=5)

    def test_all_undefined_replicates_remain_explicit(self):
        result = subject_clustered_bootstrap(
            ["L"], ["L"], ["demo_group_a"],
            metric=lambda target, predicted: swallowing_detection_metrics(target, predicted)["specificity"],
            n_bootstrap=5,
        )
        self.assertEqual(result["valid_replicates"], 0)
        self.assertTrue(math.isnan(result["ci_low"]))

    def test_perfect_probabilities_have_zero_brier_and_calibration_error(self):
        result = probability_calibration(["L", "LD", "NoM"], np.eye(3))
        self.assertEqual(result["brier_score"], 0)
        self.assertEqual(result["expected_calibration_error"], 0)

    def test_probability_validation_rejects_non_probabilities(self):
        for values in [[[0.2, 0.2, 0.2]], [[1.2, -0.2, 0]], [[np.nan, 0, 1]]]:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    probability_calibration(["L"], values)


if __name__ == "__main__":
    unittest.main()
