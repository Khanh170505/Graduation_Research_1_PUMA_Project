import unittest

import numpy as np
import torch


class TrainingUtilsTests(unittest.TestCase):
    def test_gradient_accumulation_steps_on_final_partial_group(self):
        from scripts.train_tissue import optimizer_step_due

        due = [
            optimizer_step_due(batch_index, num_batches=5, gradient_accumulation=2)
            for batch_index in range(5)
        ]
        self.assertEqual(due, [False, True, False, True, True])

    def test_final_partial_accumulation_uses_actual_group_size_numerically(self):
        from scripts.train_tissue import (
            gradient_accumulation_divisor,
            optimizer_step_due,
        )

        parameter = torch.nn.Parameter(torch.tensor(0.0))
        optimizer = torch.optim.SGD([parameter], lr=1.0)
        coefficients = [1.0, 1.0, 1.0, 2.0, 4.0]
        optimizer.zero_grad(set_to_none=True)
        divisors = []
        for batch_index, coefficient in enumerate(coefficients):
            divisor = gradient_accumulation_divisor(
                batch_index,
                num_batches=len(coefficients),
                gradient_accumulation=3,
            )
            divisors.append(divisor)
            (parameter * coefficient / divisor).backward()
            if optimizer_step_due(batch_index, len(coefficients), 3):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        self.assertEqual(divisors, [3, 3, 3, 2, 2])
        self.assertAlmostEqual(float(parameter.item()), -4.0)

    def test_best_checkpoint_prefers_min_or_max_metric(self):
        from puma_research.training import BestCheckpointState

        min_state = BestCheckpointState(mode="min")
        self.assertTrue(min_state.update(0, 0.8))
        self.assertFalse(min_state.update(1, 0.9))
        self.assertTrue(min_state.update(2, 0.7))
        self.assertEqual(min_state.best_epoch, 2)
        self.assertEqual(min_state.best_metric, 0.7)

        max_state = BestCheckpointState(mode="max")
        self.assertTrue(max_state.update(0, 0.6))
        self.assertFalse(max_state.update(1, 0.5))
        self.assertTrue(max_state.update(2, 0.65))
        self.assertEqual(max_state.best_epoch, 2)
        self.assertEqual(max_state.best_metric, 0.65)

    def test_dice_per_class_scores_known_masks(self):
        from puma_research.training import dice_per_class_from_labels

        pred = np.array([[0, 1], [1, 2]])
        target = np.array([[0, 1], [2, 2]])
        scores = dice_per_class_from_labels(pred, target, num_classes=3)
        self.assertAlmostEqual(scores[0], 1.0)
        self.assertAlmostEqual(scores[1], 2.0 / 3.0)
        self.assertAlmostEqual(scores[2], 2.0 / 3.0)

    def test_center_heatmap_has_peak_at_centroid(self):
        from puma_research.training import make_center_heatmap

        heatmap = make_center_heatmap([(8, 8)], height=16, width=16, sigma=1.5)
        self.assertEqual(heatmap.shape, (16, 16))
        self.assertAlmostEqual(float(heatmap[8, 8]), 1.0, places=5)
        self.assertGreater(float(heatmap[8, 8]), float(heatmap[0, 0]))

    def test_tissue_model_factory_supports_tiny_baseline(self):
        from scripts.train_tissue import build_tissue_model

        model = build_tissue_model(model_name="tiny_unet", encoder_name="resnet34", num_classes=6)
        out = model(torch.zeros(1, 3, 32, 32))
        self.assertEqual(tuple(out.shape), (1, 6, 32, 32))

    def test_tiny_unet_rejects_pretrained_encoder_weights(self):
        from scripts.train_tissue import build_tissue_model

        with self.assertRaisesRegex(ValueError, "tiny_unet.*encoder_weights"):
            build_tissue_model(
                model_name="tiny_unet",
                encoder_name="resnet34",
                encoder_weights="imagenet",
                num_classes=6,
            )

    def test_detector_model_outputs_single_heatmap_channel(self):
        from scripts.train_nuclei_detector import build_heatmap_unet

        model = build_heatmap_unet()
        out = model(torch.zeros(1, 3, 32, 32))
        self.assertEqual(tuple(out.shape), (1, 1, 32, 32))

    def test_local_maxima_spatial_index_matches_reference_greedy_nms(self):
        from puma_research.training import extract_local_maxima

        rng = np.random.default_rng(7)
        heatmap = rng.random((24, 31), dtype=np.float32)
        threshold = 0.4
        min_distance = 5
        candidates = np.argwhere(heatmap >= threshold)
        order = sorted(
            candidates,
            key=lambda yx: float(heatmap[yx[0], yx[1]]),
            reverse=True,
        )
        expected = []
        for y, x in order:
            score = float(heatmap[y, x])
            if all(
                (x - sx) ** 2 + (y - sy) ** 2 >= min_distance**2
                for sx, sy, _ in expected
            ):
                expected.append((float(x), float(y), score))

        self.assertEqual(
            extract_local_maxima(heatmap, threshold, min_distance), expected
        )

    def test_detector_square_polygon_is_centered_on_peak(self):
        from scripts.predict_nuclei_detector import square_polygon

        points = square_polygon(10.0, 20.0, radius=3.0)
        self.assertEqual(points[0], (7.0, 17.0))
        self.assertEqual(points[2], (13.0, 23.0))

    def test_class_threshold_parser_accepts_known_classes(self):
        from scripts.predict_nuclei_detector import parse_class_thresholds

        thresholds = parse_class_thresholds("nuclei_other=0.55,nuclei_tumor=0.20", ["nuclei_tumor", "nuclei_other"])
        self.assertEqual(thresholds, {"nuclei_other": 0.55, "nuclei_tumor": 0.20})

    def test_class_threshold_parser_rejects_unknown_classes(self):
        from scripts.predict_nuclei_detector import parse_class_thresholds

        with self.assertRaises(ValueError):
            parse_class_thresholds("nuclei_plasma_cell=0.50", ["nuclei_tumor", "nuclei_other"])

    def test_class_threshold_selection_falls_back_from_low_confidence_other(self):
        from scripts.predict_nuclei_detector import choose_class_with_thresholds

        classes = ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"]
        probs = torch.tensor([0.35, 0.10, 0.55])
        selected = choose_class_with_thresholds(probs, classes, {"nuclei_other": 0.60}, default_threshold=0.0)

        self.assertIsNotNone(selected)
        self.assertEqual(selected[0], 0)
        self.assertAlmostEqual(selected[1], 0.35)

    def test_class_balanced_weights_prioritize_rare_classes(self):
        from puma_research.training import class_balanced_weights

        weights = class_balanced_weights(["tumor", "tumor", "tumor", "other"], ["tumor", "other"], power=1.0)
        self.assertAlmostEqual(float(weights.mean()), 1.0)
        self.assertGreater(float(weights[1]), float(weights[0]))

    def test_sample_weights_are_inverse_class_frequency(self):
        from puma_research.training import sample_weights_from_labels

        weights = sample_weights_from_labels(["tumor", "tumor", "other"], ["tumor", "other"])
        self.assertAlmostEqual(weights[0], 0.5)
        self.assertAlmostEqual(weights[1], 0.5)
        self.assertAlmostEqual(weights[2], 1.0)

    def test_focal_cross_entropy_matches_ce_when_gamma_zero(self):
        import torch.nn.functional as F

        from puma_research.training import focal_cross_entropy

        logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        target = torch.tensor([0, 1, 0])
        weight = torch.tensor([1.0, 2.0])
        expected = F.cross_entropy(logits, target, weight=weight)
        actual = focal_cross_entropy(logits, target, weight=weight, gamma=0.0)
        self.assertTrue(torch.allclose(actual, expected))

    def test_pixel_class_weights_prioritize_rare_tissue_and_cap_background(self):
        from puma_research.training import pixel_class_weights_from_counts

        weights = pixel_class_weights_from_counts([10, 1000, 10, 10000], power=0.5, max_weight=4.0, background_weight=0.25)
        self.assertAlmostEqual(float(weights[0]), 0.25)
        self.assertGreater(float(weights[2]), float(weights[1]))
        self.assertGreater(float(weights[2]), float(weights[3]))
        self.assertLessEqual(float(weights.max()), 4.0)

    def test_sample_weights_from_class_presence_boosts_rare_tissue_samples(self):
        from puma_research.training import sample_weights_from_class_presence

        weights = sample_weights_from_class_presence([{1, 3}, {1, 2, 3}, {4, 5}], rare_class_ids={2, 4, 5}, rare_boost=2.0)
        self.assertEqual(weights, [1.0, 3.0, 5.0])


if __name__ == "__main__":
    unittest.main()
