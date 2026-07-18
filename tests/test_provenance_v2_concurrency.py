import multiprocessing
import os
from pathlib import Path

import pytest

import puma_research.provenance_v2 as provenance_v2
from puma_research.provenance_v2 import (
    ExperimentRecordV2,
    append_experiment_record_v2,
    read_experiment_ledger_v2,
)
from test_provenance_v2 import _valid_training


def _append_worker(
    ledger: str,
    row: dict[str, object],
    ready: object,
    start: object,
    result: object,
) -> None:
    ready.put(True)
    if not start.wait(10):
        result.put("start timeout")
        return
    try:
        append_experiment_record_v2(ledger, ExperimentRecordV2.from_row(row))
    except BaseException as exc:
        result.put(f"{type(exc).__name__}: {exc}")
    else:
        result.put("")


def _exit_after_acquiring_lock(ledger: str, acquired: object) -> None:
    with provenance_v2._experiment_ledger_lock(
        Path(ledger), timeout_seconds=1.0, version=2
    ):
        acquired.set()
        os._exit(0)


def test_two_concurrent_writers_preserve_both_rows(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.csv"
    records = [
        _valid_training(tmp_path / "run-b", "run-b:training"),
        _valid_training(tmp_path / "run-c", "run-c:training"),
    ]
    context = multiprocessing.get_context("spawn")
    ready = context.Queue()
    start = context.Event()
    result = context.Queue()
    processes = [
        context.Process(
            target=_append_worker,
            args=(
                str(ledger),
                {key: str(value) for key, value in record.to_row().items()},
                ready,
                start,
                result,
            ),
        )
        for record in records
    ]
    for process in processes:
        process.start()
    assert ready.get(timeout=20) is True
    assert ready.get(timeout=20) is True
    start.set()
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    errors = [result.get(timeout=5), result.get(timeout=5)]
    assert errors == ["", ""]
    stored = read_experiment_ledger_v2(ledger, verify_paths=True)
    assert {record.record_id for record in stored} == {
        "run-b:training",
        "run-c:training",
    }


def test_append_lock_timeout_is_deterministic_and_errors_clean_up(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.csv"
    lock_path = ledger.with_name(ledger.name + ".lock")
    with provenance_v2._experiment_ledger_lock(
        ledger, timeout_seconds=1.0, version=2
    ):
        with pytest.raises(
            TimeoutError, match="timed out acquiring experiment ledger v2 lock"
        ):
            append_experiment_record_v2(
                ledger,
                _valid_training(tmp_path / "run-a"),
                lock_timeout_seconds=0.05,
            )
    assert lock_path.is_file()

    record = _valid_training(tmp_path / "run-b", "run-b:training")
    append_experiment_record_v2(ledger, record)
    with pytest.raises(ValueError, match="duplicate record_id"):
        append_experiment_record_v2(ledger, record)
    assert lock_path.is_file()


def test_stable_advisory_guard_is_intentional_and_never_unlinked(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.csv"
    lock_path = ledger.with_name(ledger.name + ".lock")
    append_experiment_record_v2(ledger, _valid_training(tmp_path / "run-a"))
    assert len(read_experiment_ledger_v2(ledger)) == 1
    before = lock_path.read_bytes()
    assert lock_path.is_file()
    append_experiment_record_v2(
        ledger,
        _valid_training(tmp_path / "run-b", "run-b:training"),
    )
    assert lock_path.read_bytes() == before


def test_renamed_and_replacement_guard_paths_are_never_deleted(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.csv"
    lock_path = ledger.with_name(ledger.name + ".lock")
    renamed = tmp_path / "renamed-guard.lock"
    with provenance_v2._experiment_ledger_lock(
        ledger, timeout_seconds=1.0, version=2
    ):
        if os.name == "nt":
            with pytest.raises(PermissionError):
                lock_path.replace(renamed)
        else:
            lock_path.replace(renamed)
            lock_path.write_bytes(b"replacement guard")
    if os.name == "nt":
        lock_path.replace(renamed)
        lock_path.write_bytes(b"replacement guard")
        with provenance_v2._experiment_ledger_lock(
            ledger, timeout_seconds=1.0, version=2
        ):
            pass
    assert renamed.is_file()
    assert lock_path.read_bytes() == b"replacement guard"


def test_process_exit_releases_advisory_exclusion_for_later_writer(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.csv"
    context = multiprocessing.get_context("spawn")
    acquired = context.Event()
    process = context.Process(
        target=_exit_after_acquiring_lock,
        args=(str(ledger), acquired),
    )
    process.start()
    assert acquired.wait(20)
    process.join(timeout=20)
    assert process.exitcode == 0

    append_experiment_record_v2(ledger, _valid_training(tmp_path / "run-a"))
    assert len(read_experiment_ledger_v2(ledger)) == 1
    assert ledger.with_name(ledger.name + ".lock").is_file()
