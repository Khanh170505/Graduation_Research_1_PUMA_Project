import unittest

import numpy as np

from puma_research.geojson_io import PolygonObject


def square(label: str, x: float, y: float, score: float = 1.0) -> PolygonObject:
    return PolygonObject(
        label=label,
        score=score,
        points=[
            (x - 1.0, y - 1.0),
            (x + 1.0, y - 1.0),
            (x + 1.0, y + 1.0),
            (x - 1.0, y + 1.0),
        ],
    )


def centroid(obj: PolygonObject) -> np.ndarray:
    return np.asarray(obj.centroid, dtype=np.float64)


def brute_match_same_class(gt_objects, pred_objects, distance_threshold):
    by_class = {}
    for idx, pred in enumerate(pred_objects):
        by_class.setdefault(pred.label, []).append(idx)
    matches = []
    used_gt = set()
    used_pred = set()
    for gt_idx, gt in enumerate(gt_objects):
        candidates = []
        for pred_idx in by_class.get(gt.label, []):
            if pred_idx in used_pred:
                continue
            distance = float(np.linalg.norm(centroid(gt) - centroid(pred_objects[pred_idx])))
            if distance < distance_threshold:
                candidates.append((pred_idx, distance, pred_objects[pred_idx].score))
        if candidates:
            pred_idx, distance, _ = sorted(candidates, key=lambda x: (-x[2], x[1], x[0]))[0]
            used_gt.add(gt_idx)
            used_pred.add(pred_idx)
            matches.append((gt_idx, pred_idx, distance))
    return matches, used_gt, used_pred


def brute_confusion(gt_objects, pred_objects, classes, distance_threshold):
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    used_pred = set()
    for gt in gt_objects:
        candidates = []
        for pred_idx, pred in enumerate(pred_objects):
            if pred_idx in used_pred:
                continue
            distance = float(np.linalg.norm(centroid(gt) - centroid(pred)))
            if distance < distance_threshold:
                candidates.append((pred_idx, distance, pred.score))
        if not candidates:
            continue
        pred_idx, _, _ = sorted(candidates, key=lambda x: (-x[2], x[1], x[0]))[0]
        used_pred.add(pred_idx)
        if gt.label in class_to_idx and pred_objects[pred_idx].label in class_to_idx:
            matrix[class_to_idx[gt.label], class_to_idx[pred_objects[pred_idx].label]] += 1
    return matrix


class MetricsTests(unittest.TestCase):
    def test_kdtree_centroid_matching_matches_bruteforce(self):
        from puma_research.metrics import match_nuclei_by_centroid

        gt_objects = [
            square("A", 0.0, 0.0),
            square("A", 10.0, 0.0),
            square("B", 0.0, 10.0),
        ]
        pred_objects = [
            square("A", 0.5, 0.0, score=0.4),
            square("A", 1.0, 0.0, score=0.9),
            square("A", 10.2, 0.0, score=0.5),
            square("B", 0.0, 10.3, score=0.7),
            square("B", 30.0, 30.0, score=1.0),
        ]

        expected = brute_match_same_class(gt_objects, pred_objects, distance_threshold=2.0)
        actual = match_nuclei_by_centroid(gt_objects, pred_objects, distance_threshold=2.0)

        self.assertEqual([(g, p) for g, p, _ in actual[0]], [(g, p) for g, p, _ in expected[0]])
        self.assertEqual(actual[1], expected[1])
        self.assertEqual(actual[2], expected[2])

    def test_kdtree_confusion_matrix_matches_bruteforce(self):
        from puma_research.metrics import confusion_matrix_by_centroid

        gt_objects = [square("A", 0.0, 0.0), square("B", 0.0, 10.0)]
        pred_objects = [
            square("A", 0.2, 0.0, score=0.5),
            square("C", 0.0, 10.2, score=0.9),
            square("B", 0.0, 10.1, score=0.2),
        ]
        classes = ["A", "B", "C"]

        expected = brute_confusion(gt_objects, pred_objects, classes, distance_threshold=2.0)
        actual = confusion_matrix_by_centroid(gt_objects, pred_objects, classes, distance_threshold=2.0)

        np.testing.assert_array_equal(actual, expected)

    def test_class_agnostic_matching_keeps_wrong_class_pair_for_refiner_target(self):
        from puma_research.metrics import match_nuclei_class_agnostic

        gt_objects = [square("B", 5.0, 5.0)]
        pred_objects = [square("A", 5.2, 5.0, score=0.8)]

        matches, used_gt, used_pred = match_nuclei_class_agnostic(
            gt_objects, pred_objects, distance_threshold=2.0
        )

        self.assertEqual([(gt, pred) for gt, pred, _ in matches], [(0, 0)])
        self.assertEqual(used_gt, {0})
        self.assertEqual(used_pred, {0})

    def test_nuclei_scores_from_counts(self):
        from puma_research.metrics import nuclei_scores_from_counts

        counts = {
            "A": {"TP": 2, "FP": 1, "FN": 1},
            "B": {"TP": 1, "FP": 0, "FN": 3},
            "C": {"TP": 0, "FP": 0, "FN": 0},
        }
        scores = nuclei_scores_from_counts(counts, ["A", "B", "C"])

        self.assertAlmostEqual(scores["A"]["precision"], 2.0 / 3.0)
        self.assertAlmostEqual(scores["A"]["recall"], 2.0 / 3.0)
        self.assertAlmostEqual(scores["B"]["precision"], 1.0)
        self.assertAlmostEqual(scores["B"]["recall"], 0.25)
        self.assertAlmostEqual(scores["micro"]["precision"], 3.0 / 4.0)
        self.assertAlmostEqual(scores["micro"]["recall"], 3.0 / 7.0)
        self.assertAlmostEqual(scores["macro_all_configured"]["f1"], (2.0 / 3.0 + 0.4 + 0.0) / 3.0)


if __name__ == "__main__":
    unittest.main()
