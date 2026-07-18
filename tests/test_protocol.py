import unittest

from puma_research.protocol import (
    AggregationMethod,
    EvaluationIdentity,
    ProtocolError,
    ScoreScope,
    validate_oof_exclusion,
)


class ProtocolTests(unittest.TestCase):
    def test_fair_cv_identity_requires_split_and_base_prediction(self):
        identity = EvaluationIdentity(
            score_scope=ScoreScope.FAIR_CV,
            aggregation_method=AggregationMethod.OFFICIAL_PER_ROI,
            split_id="puma_seed2026_fold0",
            base_prediction_id="nuclei_detector_track1_fold0_sha256_abc",
        )
        identity.validate()

    def test_fair_cv_identity_rejects_empty_split(self):
        identity = EvaluationIdentity(
            score_scope=ScoreScope.FAIR_CV,
            aggregation_method=AggregationMethod.OFFICIAL_PER_ROI,
            split_id="",
            base_prediction_id="base",
        )
        with self.assertRaisesRegex(ProtocolError, "split_id"):
            identity.validate()

    def test_identity_rejects_raw_and_unknown_score_scope(self):
        for invalid_scope in ("fair_cv", "unknown"):
            with self.subTest(score_scope=invalid_scope):
                identity = EvaluationIdentity(
                    score_scope=invalid_scope,
                    aggregation_method=AggregationMethod.OFFICIAL_PER_ROI,
                    split_id="puma_seed2026_fold0",
                    base_prediction_id="base",
                )
                with self.assertRaisesRegex(ProtocolError, "score_scope"):
                    identity.validate()

    def test_identity_rejects_raw_and_unknown_aggregation_method(self):
        for invalid_method in ("official_per_roi", "unknown"):
            with self.subTest(aggregation_method=invalid_method):
                identity = EvaluationIdentity(
                    score_scope=ScoreScope.FAIR_CV,
                    aggregation_method=invalid_method,
                    split_id="puma_seed2026_fold0",
                    base_prediction_id="base",
                )
                with self.assertRaisesRegex(ProtocolError, "aggregation_method"):
                    identity.validate()

    def test_oof_exclusion_rejects_sample_fold_in_training_folds(self):
        with self.assertRaisesRegex(ProtocolError, "OOF violation"):
            validate_oof_exclusion(sample_fold=2, training_folds=[0, 1, 2, 3])

    def test_oof_exclusion_accepts_outer_fold(self):
        validate_oof_exclusion(sample_fold=2, training_folds=[0, 1, 3, 4])

    def test_oof_exclusion_rejects_non_integer_sample_fold(self):
        for invalid_fold in (2.0, True, "2", None):
            with self.subTest(sample_fold=invalid_fold):
                with self.assertRaisesRegex(ProtocolError, "sample_fold"):
                    validate_oof_exclusion(
                        sample_fold=invalid_fold,
                        training_folds=[0, 1, 3, 4],
                    )

    def test_oof_exclusion_rejects_non_integer_training_fold(self):
        for invalid_fold in (2.0, True, "2", None):
            with self.subTest(training_fold=invalid_fold):
                with self.assertRaisesRegex(ProtocolError, "training_folds"):
                    validate_oof_exclusion(
                        sample_fold=2,
                        training_folds=[0, 1, invalid_fold, 3],
                    )


if __name__ == "__main__":
    unittest.main()
