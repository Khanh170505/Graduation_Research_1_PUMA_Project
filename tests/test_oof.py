from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from puma_research import oof as oof_module
from puma_research.oof import OOFRecord, audit_oof_records, load_oof_manifest
from puma_research.provenance import sha256_path
from scripts import audit_oof_manifest


REPO_ROOT = Path(__file__).resolve().parents[1]
OOF_V2 = "puma_oof_v2"
CONFIG_SHA256 = "a" * 64
PREPROCESSING_SHA256 = "b" * 64


def _extended_windows_path(
    path: Path, *, alternate_case: bool = False, dot_component: bool = False
) -> str:
    resolved = str(path.resolve(strict=False))
    if dot_component:
        parent, name = os.path.split(resolved)
        resolved = os.path.join(parent, ".", name)
    if alternate_case:
        resolved = resolved.swapcase()
    if resolved.startswith("\\\\"):
        return "\\\\?\\UNC\\" + resolved[2:]
    return "\\\\?\\" + resolved


class OOFTests(unittest.TestCase):
    def _record(
        self,
        directory: Path,
        *,
        sample_id: str = "sample-a",
        sample_fold: int = 2,
        training_folds: list[int] | None = None,
        prediction: Path | None = None,
        metadata_updates: dict[str, object] | None = None,
        record_updates: dict[str, object] | None = None,
    ) -> OOFRecord:
        checkpoint = directory / "runs" / "checkpoint.bin"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"checkpoint")
        if prediction is None:
            prediction = directory / "predictions" / f"{sample_id}.bin"
        prediction.parent.mkdir(parents=True, exist_ok=True)
        if not prediction.exists():
            prediction.write_bytes(b"prediction")
        metadata_path = directory / "predictions" / f"{sample_id}.metadata.json"
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        declared_training_folds = (
            [0, 1, 3, 4] if training_folds is None else training_folds
        )
        metadata = {
            "inference_run_id": "inference-run-a",
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": sha256_path(checkpoint),
            "config_sha256": CONFIG_SHA256,
            "preprocessing_sha256": PREPROCESSING_SHA256,
            "fold": sample_fold,
            "training_folds": declared_training_folds,
            "predicted_sample_ids": [sample_id],
        }
        metadata.update(metadata_updates or {})
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        value: dict[str, object] = {
            "schema_version": OOF_V2,
            "created_at_utc": "2026-07-16T05:00:00+00:00",
            "sample_id": sample_id,
            "sample_fold": sample_fold,
            "task": "tissue",
            "model_id": "model-a",
            "training_folds": declared_training_folds,
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": sha256_path(checkpoint),
            "prediction_path": str(prediction),
            "prediction_sha256": sha256_path(prediction),
            "label_mapping_version": "puma_labels_v1",
            "config_sha256": CONFIG_SHA256,
            "preprocessing_sha256": PREPROCESSING_SHA256,
            "source_kind": "model_prediction",
            "source_task": "tissue",
            "consumer_task": "nuclei",
            "inference_run_id": "inference-run-a",
            "prediction_metadata_path": str(metadata_path),
            "prediction_metadata_sha256": sha256_path(metadata_path),
            "seed": 2026,
        }
        value.update(record_updates or {})
        return OOFRecord.from_dict(value)

    def _audit(
        self,
        records: list[OOFRecord],
        directory: Path,
        expected: dict[str, int] | None = None,
        forbidden: list[Path] | None = None,
        allowed_roots: list[str | Path] | None = None,
    ):
        return audit_oof_records(
            records,
            expected,
            allowed_prediction_roots=(
                [directory / "predictions"]
                if allowed_roots is None
                else allowed_roots
            ),
            forbidden_source_paths=[] if forbidden is None else forbidden,
        )

    def _write_ground_truth_manifests(
        self, directory: Path
    ) -> tuple[Path, Path, Path, Path]:
        ground_truth = directory / "ground_truth"
        ground_truth.mkdir(parents=True, exist_ok=True)
        tissue_mask = ground_truth / "sample-a_tissue_mask.tif"
        tissue_geojson = ground_truth / "sample-a_tissue.geojson"
        nuclei_geojson = ground_truth / "sample-a_nuclei.geojson"
        tissue_mask.write_bytes(b"mask")
        tissue_geojson.write_text("{}", encoding="utf-8")
        nuclei_geojson.write_text("{}", encoding="utf-8")
        folds_csv = directory / "folds.csv"
        folds_csv.write_text(
            "sample_id,fold,tissue_geojson,nuclei_geojson\n"
            f"sample-a,2,{tissue_geojson},{nuclei_geojson}\n",
            encoding="utf-8",
        )
        tissue_manifest = directory / "tissue_manifest.csv"
        tissue_manifest.write_text(
            "sample_id,tissue_mask,tissue_geojson,nuclei_geojson\n"
            f"sample-a,{tissue_mask},{tissue_geojson},{nuclei_geojson}\n",
            encoding="utf-8",
        )
        return folds_csv, tissue_manifest, tissue_mask, nuclei_geojson

    def _cli_command(
        self,
        manifest: Path,
        folds_csv: Path,
        tissue_manifest: Path,
        output: Path,
        *,
        allowed_root: Path | None = None,
    ) -> list[str]:
        command = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_oof_manifest.py"),
            "--manifest",
            str(manifest),
            "--folds-csv",
            str(folds_csv),
            "--tissue-manifest",
            str(tissue_manifest),
            "--output-json",
            str(output),
        ]
        if allowed_root is not None:
            command.extend(["--allowed-prediction-root", str(allowed_root)])
        return command

    def _run_cli(self, command: list[str]) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        source_path = str(REPO_ROOT / "src")
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(None, [source_path, environment.get("PYTHONPATH", "")])
        )
        return subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_schema_version_constant_is_v2(self):
        self.assertEqual(oof_module.OOF_SCHEMA_VERSION, OOF_V2)

    def test_valid_outer_fold_and_lineage_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            report = self._audit(
                [self._record(directory)], directory, {"sample-a": 2}
            )

            self.assertTrue(report.passed, report.errors)
            self.assertEqual(report.records, 1)
            self.assertEqual(report.unique_samples, 1)
            self.assertTrue(report.authoritative_fold_mapping_used)
            self.assertEqual(report.authoritative_fold_mapping_size, 1)
            self.assertEqual(report.authoritative_fold_matches, 1)

    def test_authoritative_fold_rejects_exact_colluding_record_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._record(
                directory,
                sample_fold=3,
                training_folds=[0, 1, 2, 4],
            )

            report = self._audit([record], directory, {"sample-a": 2})

            self.assertFalse(report.passed, report.to_dict())
            self.assertIn(
                "sample-a: sample_fold 3 does not match authoritative fold 2",
                report.errors,
            )
            self.assertTrue(report.authoritative_fold_mapping_used)
            self.assertEqual(report.authoritative_fold_matches, 0)

    def test_audit_without_authoritative_fold_mapping_cannot_certify(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            report = self._audit([self._record(directory)], directory, None)

            self.assertFalse(report.passed, report.to_dict())
            self.assertIn("no authoritative sample fold mapping configured", report.errors)

    def test_training_on_consuming_fold_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._record(
                directory, training_folds=[0, 1, 2, 3]
            )

            report = self._audit([record], directory, {"sample-a": 2})

            self.assertFalse(report.passed)
            self.assertTrue(any("OOF violation" in error for error in report.errors))

    def test_changed_artifact_checksums_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._record(directory)
            for kind, path_value in (
                ("checkpoint", record.checkpoint_path),
                ("prediction", record.prediction_path),
                ("prediction metadata", record.prediction_metadata_path),
            ):
                with self.subTest(kind=kind):
                    path = Path(path_value)
                    original = path.read_bytes()
                    path.write_bytes(original + b"changed")
                    report = self._audit([record], directory, {"sample-a": 2})
                    self.assertTrue(
                        any(f"{kind} checksum mismatch" in error for error in report.errors),
                        report.errors,
                    )
                    path.write_bytes(original)

    def test_missing_artifact_paths_fail_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._record(directory)
            Path(record.checkpoint_path).unlink()
            Path(record.prediction_path).unlink()
            Path(record.prediction_metadata_path).unlink()

            report = self._audit([record], directory, {"sample-a": 2})

            self.assertFalse(report.passed)
            self.assertTrue(any("missing checkpoint path" in e for e in report.errors))
            self.assertTrue(any("missing prediction path" in e for e in report.errors))
            self.assertTrue(
                any("missing prediction metadata path" in e for e in report.errors)
            )

    def test_duplicate_missing_and_unexpected_sample_ids_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._record(directory, sample_id="sample-unexpected")

            report = self._audit(
                [record, record],
                directory,
                {"sample-a": 2, "sample-missing": 4},
            )

            self.assertFalse(report.passed)
            self.assertIn("duplicate sample_id: sample-unexpected", report.errors)
            self.assertIn(
                "missing sample IDs: ['sample-a', 'sample-missing']", report.errors
            )
            self.assertIn(
                "unexpected sample IDs: ['sample-unexpected']", report.errors
            )

    def test_manifest_round_trip_uses_exact_v2_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._record(directory)
            manifest = directory / "oof.json"
            manifest.write_text(json.dumps([asdict(record)]), encoding="utf-8")

            self.assertEqual(load_oof_manifest(manifest), [record])

    def test_incomplete_v1_record_is_not_silently_certified(self):
        v1 = {
            "sample_id": "sample-a",
            "sample_fold": 2,
            "task": "tissue",
            "model_id": "model-a",
            "training_folds": [0, 1, 3, 4],
            "checkpoint_path": "checkpoint.bin",
            "checkpoint_sha256": "a" * 64,
            "prediction_path": "prediction.bin",
            "prediction_sha256": "b" * 64,
            "label_mapping_version": "puma_labels_v1",
            "config_sha256": "c" * 64,
            "seed": 2026,
        }

        with self.assertRaisesRegex(
            ValueError, "schema mismatch.*missing=.*schema_version"
        ):
            OOFRecord.from_dict(v1)

    def test_manifest_shape_and_unknown_fields_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "must be a JSON object"):
            OOFRecord.from_dict("not-an-object")
        with tempfile.TemporaryDirectory() as tmp:
            value = asdict(self._record(Path(tmp)))
            value["unexpected"] = "not-in-schema"
            with self.assertRaisesRegex(ValueError, "unknown=\\['unexpected'\\]"):
                OOFRecord.from_dict(value)

    def test_plain_string_integer_and_list_types_are_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid = asdict(self._record(Path(tmp)))
            for field_name, invalid in (
                ("sample_id", 17),
                ("source_task", "   "),
                ("sample_fold", True),
                ("seed", 2026.0),
                ("training_folds", "0,1,3,4"),
                ("training_folds", [0, 1, True, 4]),
            ):
                with self.subTest(field=field_name, invalid=invalid):
                    value = dict(valid)
                    value[field_name] = invalid
                    with self.assertRaises(ValueError):
                        OOFRecord.from_dict(value)

    def test_record_training_folds_are_unique_supported_fold_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid = asdict(self._record(Path(tmp)))
            for invalid, message in (
                ([0, 1, 1, 3], "training_folds must contain unique fold IDs"),
                ([0, 1, 3, 5], "training_folds\\[3\\] must be in supported range 0-4"),
                ([0, 1, 3, -1], "training_folds\\[3\\] must be in supported range 0-4"),
            ):
                with self.subTest(invalid=invalid):
                    value = dict(valid)
                    value["training_folds"] = invalid
                    with self.assertRaisesRegex(ValueError, message):
                        OOFRecord.from_dict(value)

    def test_all_sha256_fields_require_exact_64_hex(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid = asdict(self._record(Path(tmp)))
            for field_name in (
                "checkpoint_sha256",
                "prediction_sha256",
                "config_sha256",
                "preprocessing_sha256",
                "prediction_metadata_sha256",
            ):
                for invalid in ("abc", "g" * 64, "a" * 65):
                    with self.subTest(field=field_name, invalid=invalid):
                        value = dict(valid)
                        value[field_name] = invalid
                        with self.assertRaisesRegex(ValueError, "64-hex SHA-256"):
                            OOFRecord.from_dict(value)

    def test_created_at_must_be_timezone_aware_utc(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid = asdict(self._record(Path(tmp)))
            for invalid in (
                "not-a-time",
                "2026-07-16T05:00:00",
                "2026-07-16T12:00:00+07:00",
            ):
                with self.subTest(invalid=invalid):
                    value = dict(valid)
                    value["created_at_utc"] = invalid
                    with self.assertRaisesRegex(ValueError, "UTC ISO-8601"):
                        OOFRecord.from_dict(value)

    def test_source_kind_and_cross_task_identities_are_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid = asdict(self._record(Path(tmp)))
            for updates, message in (
                ({"source_kind": "ground_truth"}, "source_kind"),
                ({"source_task": "tissue", "consumer_task": "tissue"}, "distinct"),
                ({"task": "nuclei", "source_task": "tissue"}, "task must match"),
            ):
                with self.subTest(updates=updates):
                    value = dict(valid)
                    value.update(updates)
                    with self.assertRaisesRegex(ValueError, message):
                        OOFRecord.from_dict(value)

    def test_prediction_metadata_must_match_all_lineage_fields(self):
        cases = (
            ({"inference_run_id": "other-run"}, "inference_run_id mismatch"),
            ({"checkpoint_path": "other-checkpoint.bin"}, "checkpoint_path mismatch"),
            ({"checkpoint_sha256": "c" * 64}, "checkpoint_sha256 mismatch"),
            ({"config_sha256": "c" * 64}, "config_sha256 mismatch"),
            ({"preprocessing_sha256": "c" * 64}, "preprocessing_sha256 mismatch"),
            ({"fold": 3}, "fold mismatch"),
            ({"training_folds": [0, 1, 4]}, "training_folds mismatch"),
            ({"predicted_sample_ids": ["sample-b"]}, "sample_id membership"),
        )
        for updates, message in cases:
            with self.subTest(updates=updates):
                with tempfile.TemporaryDirectory() as tmp:
                    directory = Path(tmp)
                    record = self._record(directory, metadata_updates=updates)
                    report = self._audit([record], directory, {"sample-a": 2})
                    self.assertFalse(report.passed)
                    self.assertTrue(
                        any(message in error for error in report.errors), report.errors
                    )

    def test_prediction_metadata_training_folds_are_unique_supported_fold_ids(self):
        for invalid, message in (
            ([0, 1, 1, 4], "training_folds must contain unique fold IDs"),
            ([0, 1, 4, 5], "training_folds[3] must be in supported range 0-4"),
        ):
            with self.subTest(invalid=invalid):
                with tempfile.TemporaryDirectory() as tmp:
                    directory = Path(tmp)
                    record = self._record(
                        directory,
                        metadata_updates={"training_folds": invalid},
                    )
                    report = self._audit([record], directory, {"sample-a": 2})
                    self.assertFalse(report.passed, report.to_dict())
                    self.assertTrue(
                        any(message in error for error in report.errors), report.errors
                    )

    def test_prediction_metadata_training_fold_order_is_set_normalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._record(
                directory,
                metadata_updates={"training_folds": [4, 3, 1, 0]},
            )

            report = self._audit([record], directory, {"sample-a": 2})

            self.assertTrue(report.passed, report.errors)

    def test_malformed_metadata_json_is_a_deterministic_audit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._record(directory)
            metadata_path = Path(record.prediction_metadata_path)
            metadata_path.write_text("{malformed", encoding="utf-8")
            record = replace(
                record,
                prediction_metadata_sha256=sha256_path(metadata_path),
            )

            report = self._audit([record], directory, {"sample-a": 2})

            self.assertFalse(report.passed)
            self.assertTrue(any("invalid JSON" in error for error in report.errors))

    def test_embedded_nul_path_is_a_deterministic_audit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = replace(self._record(directory), prediction_path="bad\0path")

            report = self._audit([record], directory, {"sample-a": 2})

            self.assertFalse(report.passed)
            self.assertTrue(any("invalid prediction path" in e for e in report.errors))

    @unittest.skipUnless(os.name == "nt", "Windows path identity regression")
    def test_windows_normal_prediction_is_under_equivalent_extended_allowed_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._record(directory)
            allowed_root = _extended_windows_path(
                directory / "predictions",
                alternate_case=True,
                dot_component=True,
            )

            report = self._audit(
                [record],
                directory,
                {"sample-a": 2},
                allowed_roots=[allowed_root],
            )

            self.assertTrue(report.passed, report.errors)

    @unittest.skipUnless(os.name == "nt", "Windows path identity regression")
    def test_windows_extended_prediction_matches_normal_forbidden_gt_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _, _, tissue_mask, _ = self._write_ground_truth_manifests(directory)
            record = self._record(
                directory,
                prediction=Path(_extended_windows_path(tissue_mask)),
            )

            report = self._audit(
                [record],
                directory,
                {"sample-a": 2},
                forbidden=[tissue_mask],
                allowed_roots=[_extended_windows_path(directory)],
            )

            self.assertFalse(report.passed, report.to_dict())
            self.assertTrue(
                any("forbidden ground-truth source" in error for error in report.errors),
                report.errors,
            )

    @unittest.skipUnless(os.name == "nt", "Windows path identity regression")
    def test_windows_metadata_checkpoint_matches_equivalent_extended_record_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._record(
                directory,
                metadata_updates={
                    "checkpoint_path": _extended_windows_path(
                        directory / "runs" / "checkpoint.bin",
                        alternate_case=True,
                        dot_component=True,
                    )
                },
            )

            report = self._audit([record], directory, {"sample-a": 2})

            self.assertTrue(report.passed, report.errors)

    @unittest.skipUnless(os.name == "nt", "Windows path identity regression")
    def test_windows_extended_unc_identity_and_device_namespaces_fail_closed(self):
        normal_unc = r"\\server\share\folder\..\artifact.bin"
        extended_unc = r"\\?\UNC\SERVER\SHARE\artifact.bin"

        self.assertEqual(
            oof_module.canonical_path_identity(normal_unc),
            oof_module.canonical_path_identity(extended_unc),
        )
        for unsupported in (
            r"\\.\PIPE\puma-task-10a",
            r"\\?\Volume{00000000-0000-0000-0000-000000000000}\artifact.bin",
        ):
            with self.subTest(path=unsupported), self.assertRaisesRegex(
                ValueError, "unsupported Windows device namespace"
            ):
                oof_module.canonical_path_identity(unsupported)

    def test_prediction_outside_allowed_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            outside = directory / "outside" / "prediction.bin"
            record = self._record(directory, prediction=outside)

            report = self._audit([record], directory, {"sample-a": 2})

            self.assertFalse(report.passed)
            self.assertTrue(
                any("outside allowed prediction roots" in e for e in report.errors),
                report.errors,
            )

    def test_exact_forbidden_ground_truth_tissue_or_nuclei_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _, _, tissue_mask, nuclei_geojson = self._write_ground_truth_manifests(
                directory
            )
            for forbidden_path in (tissue_mask, nuclei_geojson):
                with self.subTest(path=forbidden_path):
                    record = self._record(directory, prediction=forbidden_path)
                    report = self._audit(
                        [record],
                        directory,
                        {"sample-a": 2},
                        forbidden=[forbidden_path],
                        allowed_roots=[directory],
                    )
                    self.assertFalse(report.passed)
                    self.assertTrue(
                        any("forbidden ground-truth source" in e for e in report.errors),
                        report.errors,
                    )

    def test_forbidden_check_uses_exact_resolved_path_not_substring(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            forbidden = directory / "ground_truth" / "sample-a_mask.tif"
            forbidden.parent.mkdir(parents=True)
            forbidden.write_bytes(b"ground truth")
            prediction = directory / "predictions" / "sample-a_mask.tif-copy"
            record = self._record(directory, prediction=prediction)

            report = self._audit(
                [record], directory, {"sample-a": 2}, forbidden=[forbidden]
            )

            self.assertTrue(report.passed, report.errors)

    def test_folds_csv_loads_authoritative_sample_fold_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            folds_csv, tissue_manifest, _, _ = self._write_ground_truth_manifests(
                directory
            )

            authoritative_folds, _ = audit_oof_manifest.load_ground_truth_sources(
                folds_csv, tissue_manifest
            )

            self.assertEqual(authoritative_folds, {"sample-a": 2})

    def test_folds_csv_rejects_missing_malformed_duplicate_and_conflicting_folds(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            folds_csv, tissue_manifest, _, _ = self._write_ground_truth_manifests(
                directory
            )
            ground_truth = directory / "ground_truth"
            tissue_geojson = ground_truth / "sample-a_tissue.geojson"
            nuclei_geojson = ground_truth / "sample-a_nuclei.geojson"
            header = "sample_id,fold,tissue_geojson,nuclei_geojson\n"
            row_2 = f"sample-a,2,{tissue_geojson},{nuclei_geojson}\n"
            row_3 = f"sample-a,3,{tissue_geojson},{nuclei_geojson}\n"
            cases = (
                (
                    "sample_id,tissue_geojson,nuclei_geojson\n"
                    f"sample-a,{tissue_geojson},{nuclei_geojson}\n",
                    "folds manifest missing required columns: \\['fold'\\]",
                ),
                (
                    header + row_2 + row_2,
                    "folds manifest duplicate sample_id 'sample-a'",
                ),
                (
                    header + row_2 + row_3,
                    "folds manifest conflicting folds for sample_id 'sample-a': 2 and 3",
                ),
                (
                    header
                    + f"sample-a,2.0,{tissue_geojson},{nuclei_geojson}\n",
                    "folds manifest row 0 column fold must be a plain integer in supported range 0-4",
                ),
                (
                    header + f"sample-a,5,{tissue_geojson},{nuclei_geojson}\n",
                    "folds manifest row 0 column fold must be a plain integer in supported range 0-4",
                ),
            )
            for payload, message in cases:
                with self.subTest(message=message):
                    folds_csv.write_text(payload, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        audit_oof_manifest.load_ground_truth_sources(
                            folds_csv, tissue_manifest
                        )

    def test_cli_rejects_exact_colluding_misdeclared_fold_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            folds_csv, tissue_manifest, _, _ = self._write_ground_truth_manifests(
                directory
            )
            colluding = self._record(
                directory,
                sample_fold=3,
                training_folds=[0, 1, 2, 4],
            )
            manifest = directory / "colluding-misdeclared-fold-v2.json"
            manifest.write_text(json.dumps([asdict(colluding)]), encoding="utf-8")
            output = directory / "audit-colluding-misdeclared-fold-v2.json"

            result = self._run_cli(
                self._cli_command(
                    manifest,
                    folds_csv,
                    tissue_manifest,
                    output,
                    allowed_root=directory / "predictions",
                )
            )

            self.assertEqual(result.returncode, 2, result.stderr)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"], report)
            self.assertIn(
                "sample-a: sample_fold 3 does not match authoritative fold 2",
                report["errors"],
            )

    def test_cli_valid_v2_exits_zero_and_ground_truth_leak_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            folds_csv, tissue_manifest, tissue_mask, _ = (
                self._write_ground_truth_manifests(directory)
            )
            valid = self._record(directory)
            valid_manifest = directory / "valid-v2.json"
            valid_manifest.write_text(json.dumps([asdict(valid)]), encoding="utf-8")
            valid_output = directory / "audit-valid-v2.json"

            valid_run = self._run_cli(
                self._cli_command(
                    valid_manifest, folds_csv, tissue_manifest, valid_output,
                    allowed_root=directory / "predictions",
                )
            )

            self.assertEqual(valid_run.returncode, 0, valid_run.stderr)
            self.assertTrue(json.loads(valid_output.read_text())["passed"])

            leaking = self._record(directory, prediction=tissue_mask)
            leak_manifest = directory / "intentional-ground-truth-leak-v2.json"
            leak_manifest.write_text(json.dumps([asdict(leaking)]), encoding="utf-8")
            leak_output = directory / "audit-intentional-leak-v2.json"
            leak_run = self._run_cli(
                self._cli_command(
                    leak_manifest, folds_csv, tissue_manifest, leak_output,
                    allowed_root=directory,
                )
            )

            self.assertEqual(leak_run.returncode, 2, leak_run.stderr)
            leak_report = json.loads(leak_output.read_text())
            self.assertFalse(leak_report["passed"])
            self.assertTrue(
                any("forbidden ground-truth source" in e for e in leak_report["errors"]),
                leak_report,
            )

    @unittest.skipUnless(os.name == "nt", "Windows path identity regression")
    def test_cli_windows_equivalent_namespaces_allow_valid_and_reject_forbidden_gt(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            folds_csv, tissue_manifest, tissue_mask, _ = (
                self._write_ground_truth_manifests(directory)
            )

            valid = self._record(directory)
            valid_manifest = directory / "valid-windows-path-v2.json"
            valid_manifest.write_text(json.dumps([asdict(valid)]), encoding="utf-8")
            valid_output = directory / "audit-valid-windows-path-v2.json"
            valid_run = self._run_cli(
                self._cli_command(
                    valid_manifest,
                    folds_csv,
                    tissue_manifest,
                    valid_output,
                    allowed_root=Path(
                        _extended_windows_path(
                            directory / "predictions",
                            alternate_case=True,
                            dot_component=True,
                        )
                    ),
                )
            )

            self.assertEqual(valid_run.returncode, 0, valid_run.stderr)
            self.assertTrue(
                json.loads(valid_output.read_text(encoding="utf-8"))["passed"]
            )

            leaking = self._record(
                directory,
                prediction=Path(_extended_windows_path(tissue_mask)),
            )
            leaking = replace(
                leaking,
                prediction_metadata_path=_extended_windows_path(
                    Path(leaking.prediction_metadata_path)
                ),
            )
            leak_manifest = directory / "forbidden-gt-windows-path-v2.json"
            leak_manifest.write_text(json.dumps([asdict(leaking)]), encoding="utf-8")
            leak_output = directory / "audit-forbidden-gt-windows-path-v2.json"
            leak_run = self._run_cli(
                self._cli_command(
                    leak_manifest,
                    folds_csv,
                    tissue_manifest,
                    leak_output,
                    allowed_root=Path(_extended_windows_path(directory)),
                )
            )

            self.assertEqual(leak_run.returncode, 2, leak_run.stderr)
            leak_report = json.loads(leak_output.read_text(encoding="utf-8"))
            self.assertFalse(leak_report["passed"], leak_report)
            self.assertTrue(
                any(
                    "forbidden ground-truth source" in error
                    for error in leak_report["errors"]
                ),
                leak_report,
            )

    def test_cli_missing_required_ground_truth_columns_is_audit_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = self._record(directory)
            manifest = directory / "oof.json"
            manifest.write_text(json.dumps([asdict(record)]), encoding="utf-8")
            folds_csv = directory / "folds.csv"
            folds_csv.write_text("sample_id,fold\nsample-a,2\n", encoding="utf-8")
            tissue_manifest = directory / "tissue.csv"
            tissue_manifest.write_text("sample_id,tissue_mask\nsample-a,x\n", encoding="utf-8")
            output = directory / "audit.json"

            result = self._run_cli(
                self._cli_command(manifest, folds_csv, tissue_manifest, output)
            )

            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            report = json.loads(output.read_text())
            self.assertTrue(any("missing required columns" in e for e in report["errors"]))

    def test_cli_malformed_json_is_audit_failure_not_a_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            folds_csv, tissue_manifest, _, _ = self._write_ground_truth_manifests(
                directory
            )
            manifest = directory / "malformed.json"
            manifest.write_text("[malformed", encoding="utf-8")
            output = directory / "audit.json"

            result = self._run_cli(
                self._cli_command(manifest, folds_csv, tissue_manifest, output)
            )

            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            report = json.loads(output.read_text())
            self.assertTrue(any("invalid JSON" in e for e in report["errors"]))

    def test_cli_exclusive_create_closes_the_overwrite_race(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            folds_csv, tissue_manifest, _, _ = self._write_ground_truth_manifests(
                directory
            )
            record = self._record(directory)
            manifest = directory / "oof.json"
            manifest.write_text(json.dumps([asdict(record)]), encoding="utf-8")
            output = directory / "audit.json"
            sentinel = b"concurrent-writer-won\n"
            output.write_bytes(sentinel)
            real_exists = Path.exists

            def stale_exists(path: Path) -> bool:
                if path == output:
                    return False
                return real_exists(path)

            argv = self._cli_command(manifest, folds_csv, tissue_manifest, output)
            argv[0] = "audit_oof_manifest.py"
            argv.pop(1)
            with patch.object(Path, "exists", stale_exists), patch.object(
                sys, "argv", argv
            ):
                with self.assertRaisesRegex(
                    SystemExit, "Refusing to overwrite existing OOF audit"
                ):
                    audit_oof_manifest.main()

            self.assertEqual(output.read_bytes(), sentinel)


if __name__ == "__main__":
    unittest.main()
