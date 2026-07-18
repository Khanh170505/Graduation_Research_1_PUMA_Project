import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from puma_research.provenance import (
    LEDGER_COLUMNS,
    ExperimentRecord,
    append_experiment_record,
    atomic_write_json,
    canonical_sha256,
    make_run_id,
    sha256_path,
)


class ProvenanceTests(unittest.TestCase):
    def test_canonical_hash_ignores_dictionary_order(self):
        self.assertEqual(
            canonical_sha256({"a": 1, "b": 2}),
            canonical_sha256({"b": 2, "a": 1}),
        )

    def test_directory_hash_changes_with_file_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("one", encoding="utf-8")
            first = sha256_path(root)
            (root / "a.txt").write_text("two", encoding="utf-8")
            self.assertNotEqual(first, sha256_path(root))

    def test_directory_hash_is_stable_across_root_locations(self):
        with tempfile.TemporaryDirectory() as first_tmp, tempfile.TemporaryDirectory() as second_tmp:
            first = Path(first_tmp)
            second = Path(second_tmp)
            (first / "nested").mkdir()
            (second / "nested").mkdir()
            (first / "nested" / "a.txt").write_text("same", encoding="utf-8")
            (second / "nested" / "a.txt").write_text("same", encoding="utf-8")
            self.assertEqual(sha256_path(first), sha256_path(second))

    def test_directory_hash_includes_relative_file_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("same", encoding="utf-8")
            first = sha256_path(root)
            (root / "a.txt").rename(root / "b.txt")
            self.assertNotEqual(first, sha256_path(root))

    def test_hash_rejects_missing_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                sha256_path(Path(tmp) / "missing")

    def test_ledger_rejects_duplicate_run_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiments.csv"
            record = ExperimentRecord.minimal_completed(
                run_id="run-a", task="tissue", fold=0, config_sha256="abc"
            )
            append_experiment_record(path, record)
            with self.assertRaisesRegex(ValueError, "duplicate run_id"):
                append_experiment_record(path, record)
            with path.open(newline="", encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 1)

    def test_run_id_is_stable(self):
        self.assertEqual(
            make_run_id("tissue", 0, {"seed": 2026}),
            make_run_id("tissue", 0, {"seed": 2026}),
        )
        self.assertEqual(
            make_run_id("tissue", 0, {"seed": 2026, "model": "a"}),
            make_run_id("tissue", 0, {"model": "a", "seed": 2026}),
        )

    def test_record_serializes_to_the_exact_fixed_schema(self):
        record = ExperimentRecord.minimal_completed(
            run_id="run-a", task="tissue", fold=0, config_sha256="abc"
        )
        row = record.to_row()
        self.assertEqual(list(row), LEDGER_COLUMNS)
        self.assertEqual(json.loads(row["per_class_metrics_json"]), {})
        self.assertEqual(json.loads(row["effective_config_json"]), {})

    def test_ledger_rejects_header_schema_mismatch_without_rewriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiments.csv"
            original = "run_id,status\nold,completed\n"
            path.write_text(original, encoding="utf-8")
            record = ExperimentRecord.minimal_completed(
                run_id="run-a", task="tissue", fold=0, config_sha256="abc"
            )
            with self.assertRaisesRegex(ValueError, "schema mismatch"):
                append_experiment_record(path, record)
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_ledger_rejects_malformed_existing_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiments.csv"
            path.write_text(
                ",".join(LEDGER_COLUMNS) + "\nonly-a-run-id\n",
                encoding="utf-8",
            )
            record = ExperimentRecord.minimal_completed(
                run_id="run-b", task="tissue", fold=0, config_sha256="abc"
            )
            with self.assertRaisesRegex(ValueError, "malformed row"):
                append_experiment_record(path, record)

    def test_ledger_creates_timestamped_backup_before_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiments.csv"
            first = ExperimentRecord.minimal_completed(
                run_id="run-a", task="tissue", fold=0, config_sha256="abc"
            )
            second = ExperimentRecord.minimal_completed(
                run_id="run-b", task="tissue", fold=1, config_sha256="def"
            )
            append_experiment_record(path, first)
            append_experiment_record(path, second)
            backups = list((path.parent / "backups").glob("experiments_*.csv"))
            self.assertEqual(len(backups), 1)
            with backups[0].open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["run_id"] for row in rows], ["run-a"])

    def test_atomic_json_serialization_failure_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            path.write_text('{"old": true}', encoding="utf-8")
            with self.assertRaises(TypeError):
                atomic_write_json(path, {"invalid": object()})
            self.assertEqual(path.read_text(encoding="utf-8"), '{"old": true}')
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_atomic_json_replace_interruption_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            path.write_text('{"old": true}', encoding="utf-8")
            with patch.object(Path, "replace", side_effect=OSError("interrupted")):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    atomic_write_json(path, {"new": True})
            self.assertEqual(path.read_text(encoding="utf-8"), '{"old": true}')
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_ledger_replace_interruption_preserves_existing_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiments.csv"
            first = ExperimentRecord.minimal_completed(
                run_id="run-a", task="tissue", fold=0, config_sha256="abc"
            )
            second = ExperimentRecord.minimal_completed(
                run_id="run-b", task="tissue", fold=1, config_sha256="def"
            )
            append_experiment_record(path, first)
            with patch.object(Path, "replace", side_effect=OSError("interrupted")):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    append_experiment_record(path, second)
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["run_id"] for row in rows], ["run-a"])
            self.assertFalse(path.with_suffix(".csv.tmp").exists())

    def test_ledger_rejects_directory_as_output_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiments.csv"
            path.mkdir()
            record = ExperimentRecord.minimal_completed(
                run_id="run-a", task="tissue", fold=0, config_sha256="abc"
            )
            with self.assertRaisesRegex(ValueError, "not a file"):
                append_experiment_record(path, record)


if __name__ == "__main__":
    unittest.main()
