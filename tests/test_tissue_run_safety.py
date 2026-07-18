import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch
from PIL import Image

from argparse import Namespace

from scripts.train_tissue import (
    build_effective_config,
    prepare_run_directory,
    validate_file_config_cli_consistency,
)


def make_effective_args(config: str, run_id: str) -> Namespace:
    return Namespace(
        config=config,
        run_id=run_id,
        fold=0,
        model="tiny_unet",
        encoder="resnet34",
        encoder_weights="none",
    )


class TissueRunSafetyTests(unittest.TestCase):
    def test_locked_file_config_accepts_equivalent_cli_encodings(self):
        args = Namespace(
            crop_policy="rare_mixture",
            rare_crop_probability=0.5,
            rare_class_ids="2,4,5",
            lr=3e-4,
            amp=True,
        )
        validate_file_config_cli_consistency(
            {
                "crop_policy": "rare_mixture",
                "rare_crop_probability": 0.5,
                "rare_class_ids": [2, 4, 5],
                "learning_rate": 0.0003,
                "amp": True,
            },
            args,
        )

    def test_locked_file_config_rejects_cli_crop_policy_mismatch(self):
        args = Namespace(crop_policy="uniform")
        with self.assertRaisesRegex(ValueError, "crop_policy.*rare_mixture.*uniform"):
            validate_file_config_cli_consistency(
                {"crop_policy": "rare_mixture"}, args
            )

    def test_new_run_directory_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = prepare_run_directory(Path(tmp), "run-a")
            self.assertTrue(path.is_dir())

    def test_existing_run_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepare_run_directory(Path(tmp), "run-a")
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                prepare_run_directory(Path(tmp), "run-a")

    def test_configured_base_prediction_id_wins(self):
        args = make_effective_args("configured.yaml", "run-a")
        effective = build_effective_config(
            {"base_prediction_id": "locked-base"}, args, num_classes=6
        )
        self.assertEqual(effective["base_prediction_id"], "locked-base")

    def test_legacy_config_uses_immutable_run_id_as_base_prediction_id(self):
        args = make_effective_args("legacy.yaml", "run-a")
        effective = build_effective_config({}, args, num_classes=6)
        self.assertEqual(effective["base_prediction_id"], "run-a")

    def test_blank_declared_base_prediction_id_is_rejected(self):
        args = make_effective_args("configured.yaml", "run-a")
        with self.assertRaisesRegex(ValueError, "base_prediction_id"):
            build_effective_config({"base_prediction_id": "  "}, args, num_classes=6)

    def test_tiny_unet_effective_config_records_actual_model_provenance(self):
        effective = build_effective_config(
            {"track": 1}, make_effective_args("config.yaml", "run-a"), num_classes=6
        )
        self.assertEqual(
            effective["resolved_model"],
            {
                "model_name": "tiny_unet",
                "encoder_name": "tiny_unet_internal",
                "encoder_weights": "none",
            },
        )

    def test_existing_prediction_directory_is_rejected(self):
        from scripts.predict_tissue import prepare_prediction_directory

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions"
            prepare_prediction_directory(path)
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                prepare_prediction_directory(path)

    def test_checkpoint_effective_config_consistency_is_verified(self):
        from puma_research.provenance import canonical_sha256
        from scripts.predict_tissue import validate_checkpoint_effective_config

        effective = {
            "cli": {"fold": 0, "encoder": "resnet34", "encoder_weights": "none"},
            "resolved_model": {
                "model_name": "tiny_unet",
                "encoder_name": "tiny_unet_internal",
                "encoder_weights": "none",
            },
            "num_classes": 6,
        }
        checkpoint = {
            "run_id": "training-run-a",
            "model_name": "tiny_unet",
            "encoder_name": "tiny_unet_internal",
            "encoder_weights": "none",
            "num_classes": 6,
            "image_size": 16,
            "model": {},
            "effective_config": effective,
            "config_sha256": canonical_sha256(effective),
        }
        self.assertEqual(
            validate_checkpoint_effective_config(checkpoint),
            checkpoint["config_sha256"],
        )

        conflicts = {
            "model_name": "unet",
            "encoder_name": "efficientnet-b0",
            "encoder_weights": "imagenet",
            "num_classes": 5,
        }
        for field, conflicting_value in conflicts.items():
            with self.subTest(field=field):
                tampered = deepcopy(checkpoint)
                tampered[field] = conflicting_value
                with self.assertRaisesRegex(ValueError, field):
                    validate_checkpoint_effective_config(tampered)

    def test_tampered_effective_config_hash_is_rejected(self):
        from scripts.predict_tissue import validate_checkpoint_effective_config

        checkpoint = {
            "run_id": "training-run-a",
            "model_name": "tiny_unet",
            "encoder_name": "tiny_unet_internal",
            "encoder_weights": "none",
            "num_classes": 6,
            "image_size": 16,
            "model": {},
            "effective_config": {
                "cli": {"fold": 0, "encoder": "resnet34", "encoder_weights": "none"},
                "resolved_model": {
                    "model_name": "tiny_unet",
                    "encoder_name": "tiny_unet_internal",
                    "encoder_weights": "none",
                },
                "num_classes": 6,
            },
            "config_sha256": "not-the-effective-config-hash",
        }
        with self.assertRaisesRegex(ValueError, "config_sha256"):
            validate_checkpoint_effective_config(checkpoint)

    def test_failed_training_writes_summary_and_one_ledger_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            config_path.write_text("track: 1\n", encoding="utf-8")
            run_root = root / "runs"
            ledger_path = root / "experiments.csv"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/train_tissue.py",
                    "--config",
                    str(config_path),
                    "--fold",
                    "0",
                    "--manifest",
                    str(root / "missing.csv"),
                    "--run-dir",
                    str(run_root),
                    "--run-id",
                    "failure-contract",
                    "--ledger",
                    str(ledger_path),
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
            )

            self.assertNotEqual(result.returncode, 0)
            run_dir = run_root / "failure-contract"
            effective = json.loads((run_dir / "effective_config.json").read_text(encoding="utf-8"))
            self.assertEqual(effective["base_prediction_id"], "failure-contract")
            summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "failed")
            self.assertIn("FileNotFoundError", summary["failure_reason"])
            with ledger_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["run_id"], "failure-contract")
            self.assertEqual(rows[0]["status"], "failed")
            self.assertIn("FileNotFoundError", rows[0]["failure_reason"])

    def test_setup_time_seed_failure_is_summarized_and_ledgered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            config_path.write_text("track: 1\n", encoding="utf-8")
            run_root = root / "runs"
            ledger_path = root / "experiments.csv"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            patch_runner = (
                "from unittest.mock import patch; "
                "from scripts.train_tissue import main; "
                "patcher = patch('scripts.train_tissue.seed_everything', "
                "side_effect=RuntimeError('seed setup failed')); "
                "patcher.start(); main()"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    patch_runner,
                    "--config",
                    str(config_path),
                    "--fold",
                    "0",
                    "--run-dir",
                    str(run_root),
                    "--run-id",
                    "seed-failure-contract",
                    "--ledger",
                    str(ledger_path),
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
            )

            self.assertNotEqual(result.returncode, 0)
            run_dir = run_root / "seed-failure-contract"
            summary = json.loads(
                (run_dir / "run_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["status"], "failed")
            self.assertIn("seed setup failed", summary["failure_reason"])
            with ledger_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "failed")
            self.assertIn("seed setup failed", rows[0]["failure_reason"])

    def test_malformed_track_fails_before_run_directory_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            config_path.write_text("track: malformed\n", encoding="utf-8")
            run_root = root / "runs"
            ledger_path = root / "experiments.csv"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/train_tissue.py",
                    "--config",
                    str(config_path),
                    "--fold",
                    "0",
                    "--run-dir",
                    str(run_root),
                    "--run-id",
                    "malformed-track-contract",
                    "--ledger",
                    str(ledger_path),
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("track", result.stderr + result.stdout)
            self.assertFalse((run_root / "malformed-track-contract").exists())
            self.assertFalse(ledger_path.exists())

    def test_ledger_directory_fails_before_run_directory_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            config_path.write_text("track: 1\n", encoding="utf-8")
            run_root = root / "runs"
            ledger_path = root / "ledger-directory"
            ledger_path.mkdir()
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/train_tissue.py",
                    "--config",
                    str(config_path),
                    "--fold",
                    "0",
                    "--run-dir",
                    str(run_root),
                    "--run-id",
                    "ledger-directory-contract",
                    "--ledger",
                    str(ledger_path),
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ledger", result.stderr + result.stdout)
            self.assertFalse((run_root / "ledger-directory-contract").exists())

    def test_duplicate_ledger_run_id_fails_before_run_directory_creation(self):
        from puma_research.provenance import (
            ExperimentRecord,
            append_experiment_record,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            config_path.write_text("track: 1\n", encoding="utf-8")
            run_root = root / "runs"
            ledger_path = root / "experiments.csv"
            append_experiment_record(
                ledger_path,
                ExperimentRecord.minimal_completed(
                    run_id="duplicate-run-contract",
                    task="tissue",
                    fold=0,
                    config_sha256="existing-config-hash",
                ),
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/train_tissue.py",
                    "--config",
                    str(config_path),
                    "--fold",
                    "0",
                    "--run-dir",
                    str(run_root),
                    "--run-id",
                    "duplicate-run-contract",
                    "--ledger",
                    str(ledger_path),
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("duplicate run_id", result.stderr + result.stdout)
            self.assertFalse((run_root / "duplicate-run-contract").exists())

    def test_nonserializable_effective_config_fails_before_run_directory_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            config_path.write_text(
                "track: 1\nmetadata_date: 2026-07-16\n", encoding="utf-8"
            )
            run_root = root / "runs"
            ledger_path = root / "experiments.csv"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/train_tissue.py",
                    "--config",
                    str(config_path),
                    "--fold",
                    "0",
                    "--run-dir",
                    str(run_root),
                    "--run-id",
                    "nonserializable-config-contract",
                    "--ledger",
                    str(ledger_path),
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((run_root / "nonserializable-config-contract").exists())
            self.assertFalse(ledger_path.exists())

    def test_effective_config_write_failure_is_summarized_and_ledgered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            config_path.write_text("track: 1\n", encoding="utf-8")
            run_root = root / "runs"
            ledger_path = root / "experiments.csv"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            patch_runner = (
                "from pathlib import Path; "
                "from unittest.mock import patch; "
                "import scripts.train_tissue as train; "
                "original = train.atomic_write_json; "
                "fail = lambda path, value: "
                "(_ for _ in ()).throw(OSError('effective config write failed')) "
                "if Path(path).name == 'effective_config.json' "
                "else original(path, value); "
                "patcher = patch('scripts.train_tissue.atomic_write_json', side_effect=fail); "
                "patcher.start(); train.main()"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    patch_runner,
                    "--config",
                    str(config_path),
                    "--fold",
                    "0",
                    "--run-dir",
                    str(run_root),
                    "--run-id",
                    "config-write-failure-contract",
                    "--ledger",
                    str(ledger_path),
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
            )

            self.assertNotEqual(result.returncode, 0)
            summary = json.loads(
                (
                    run_root
                    / "config-write-failure-contract"
                    / "run_summary.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(summary["status"], "failed")
            self.assertIn("effective config write failed", summary["failure_reason"])
            with ledger_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "failed")
            self.assertIn("effective config write failed", rows[0]["failure_reason"])

    def test_prediction_writes_provenance_metadata_and_refuses_overwrite(self):
        from puma_research.provenance import canonical_sha256, sha256_path
        from scripts.train_tissue import build_tiny_unet

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "image.png"
            Image.new("RGB", (16, 16), color=(20, 40, 60)).save(image_path)
            manifest_path = root / "manifest.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["sample_id", "image", "fold"])
                writer.writeheader()
                writer.writerow({"sample_id": "sample-b", "image": image_path, "fold": 0})
                writer.writerow({"sample_id": "sample-a", "image": image_path, "fold": 0})

            effective = {
                "cli": {"fold": 0, "encoder": "resnet34", "encoder_weights": "none"},
                "resolved_model": {
                    "model_name": "tiny_unet",
                    "encoder_name": "tiny_unet_internal",
                    "encoder_weights": "none",
                },
                "num_classes": 6,
            }
            checkpoint_path = root / "checkpoint.pt"
            torch.save(
                {
                    "model": build_tiny_unet(6).state_dict(),
                    "model_name": "tiny_unet",
                    "encoder_name": "tiny_unet_internal",
                    "encoder_weights": "none",
                    "num_classes": 6,
                    "image_size": 16,
                    "run_id": "training-run-a",
                    "effective_config": effective,
                    "config_sha256": canonical_sha256(effective),
                    "protocol_version": "puma_protocol_v1",
                    "heldout_fold": 0,
                    "split_id": "puma_seed2026_fold0",
                },
                checkpoint_path,
            )
            output_dir = root / "predictions"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            env["PYTHONWARNINGS"] = "error::FutureWarning"
            command = [
                sys.executable,
                "scripts/predict_tissue.py",
                "--checkpoint",
                str(checkpoint_path),
                "--manifest",
                str(manifest_path),
                "--fold",
                "0",
                "--output-dir",
                str(output_dir),
            ]
            first = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            metadata = json.loads(
                (output_dir / "prediction_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["checkpoint_path"], str(checkpoint_path.resolve()))
            self.assertEqual(metadata["checkpoint_sha256"], sha256_path(checkpoint_path))
            self.assertEqual(metadata["checkpoint_run_id"], "training-run-a")
            self.assertEqual(metadata["config_sha256"], canonical_sha256(effective))
            self.assertEqual(metadata["fold"], 0)
            self.assertEqual(metadata["protocol_version"], "puma_protocol_v1")
            self.assertEqual(metadata["split_id"], "puma_seed2026_fold0")
            self.assertEqual(metadata["checkpoint_heldout_fold"], 0)
            self.assertEqual(metadata["requested_fold"], 0)
            self.assertEqual(metadata["image_size"], 16)
            self.assertEqual(metadata["predicted_sample_ids"], ["sample-a", "sample-b"])
            self.assertGreaterEqual(metadata["runtime_seconds"], 0.0)
            self.assertTrue((output_dir / "sample-a_tissue_mask.tif").is_file())
            self.assertTrue((output_dir / "sample-b_tissue_mask.tif").is_file())

            second = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("Refusing to overwrite", second.stderr + second.stdout)

    def test_invalid_prediction_checkpoints_leave_output_directory_absent(self):
        from puma_research.provenance import canonical_sha256
        from scripts.train_tissue import build_tiny_unet

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "image.png"
            Image.new("RGB", (16, 16), color=(20, 40, 60)).save(image_path)
            manifest_path = root / "manifest.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["sample_id", "image", "fold"])
                writer.writeheader()
                writer.writerow({"sample_id": "sample-a", "image": image_path, "fold": 0})

            effective = {
                "cli": {"fold": 0, "encoder": "resnet34", "encoder_weights": "none"},
                "resolved_model": {
                    "model_name": "tiny_unet",
                    "encoder_name": "tiny_unet_internal",
                    "encoder_weights": "none",
                },
                "num_classes": 6,
            }
            base_checkpoint = {
                "model": build_tiny_unet(6).state_dict(),
                "model_name": "tiny_unet",
                "encoder_name": "tiny_unet_internal",
                "encoder_weights": "none",
                "num_classes": 6,
                "image_size": 16,
                "run_id": "training-run-a",
                "effective_config": effective,
                "config_sha256": canonical_sha256(effective),
            }
            variants = {
                "missing-run-id": {**base_checkpoint, "run_id": ""},
                "bad-config-hash": {**base_checkpoint, "config_sha256": "bad-hash"},
            }
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            for name, checkpoint in variants.items():
                with self.subTest(name=name):
                    checkpoint_path = root / f"{name}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    output_dir = root / f"predictions-{name}"
                    result = subprocess.run(
                        [
                            sys.executable,
                            "scripts/predict_tissue.py",
                            "--checkpoint",
                            str(checkpoint_path),
                            "--manifest",
                            str(manifest_path),
                            "--fold",
                            "0",
                            "--output-dir",
                            str(output_dir),
                        ],
                        cwd=Path(__file__).resolve().parents[1],
                        env=env,
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(output_dir.exists())

    def test_tiny_training_checkpoint_and_ledger_record_actual_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "image.png"
            mask_path = root / "mask.png"
            Image.new("RGB", (16, 16), color=(20, 40, 60)).save(image_path)
            Image.new("L", (16, 16), color=3).save(mask_path)
            manifest_path = root / "manifest.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["sample_id", "image", "tissue_mask", "fold"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "sample_id": "valid-a",
                        "image": image_path,
                        "tissue_mask": mask_path,
                        "fold": 0,
                    }
                )
                writer.writerow(
                    {
                        "sample_id": "train-a",
                        "image": image_path,
                        "tissue_mask": mask_path,
                        "fold": 1,
                    }
                )
            config_path = root / "config.yaml"
            config_path.write_text("track: 1\n", encoding="utf-8")
            run_root = root / "runs"
            ledger_path = root / "experiments.csv"
            ledger_v2_path = root / "experiments_v2.csv"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/train_tissue.py",
                    "--config",
                    str(config_path),
                    "--manifest",
                    str(manifest_path),
                    "--fold",
                    "0",
                    "--run-dir",
                    str(run_root),
                    "--run-id",
                    "tiny-provenance-contract",
                    "--ledger",
                    str(ledger_path),
                    "--ledger-v2",
                    str(ledger_v2_path),
                    "--epochs",
                    "0",
                    "--image-size",
                    "16",
                    "--model",
                    "tiny_unet",
                    "--encoder",
                    "resnet34",
                    "--encoder-weights",
                    "none",
                    "--rare-sampler",
                    "none",
                    "--class-weight-power",
                    "0",
                    "--no-amp",
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            checkpoint = torch.load(
                run_root / "tiny-provenance-contract" / "checkpoint.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(checkpoint["encoder_name"], "tiny_unet_internal")
            self.assertEqual(checkpoint["encoder_weights"], "none")
            self.assertEqual(checkpoint["protocol_version"], "puma_protocol_v1")
            self.assertEqual(checkpoint["heldout_fold"], 0)
            self.assertEqual(checkpoint["split_id"], "puma_seed2026_fold0")
            self.assertEqual(
                checkpoint["effective_config"]["resolved_model"]["encoder_name"],
                "tiny_unet_internal",
            )
            with ledger_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["encoder"], "tiny_unet_internal")
            self.assertEqual(rows[0]["initialization"], "random")
            self.assertEqual(rows[0]["split_id"], "puma_seed2026_fold0")
            summary = json.loads(
                (
                    run_root
                    / "tiny-provenance-contract"
                    / "run_summary.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(summary["protocol_version"], "puma_protocol_v1")
            self.assertEqual(summary["heldout_fold"], 0)
            self.assertEqual(summary["split_id"], "puma_seed2026_fold0")
            with ledger_v2_path.open(newline="", encoding="utf-8") as handle:
                v2_rows = list(csv.DictReader(handle))
            self.assertEqual(len(v2_rows), 1)
            self.assertEqual(v2_rows[0]["fold"], "0")
            self.assertEqual(v2_rows[0]["split_id"], "puma_seed2026_fold0")


if __name__ == "__main__":
    unittest.main()
