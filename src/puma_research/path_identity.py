"""Canonical filesystem identities for provenance and authorization checks."""

from __future__ import annotations

import os
import re
from pathlib import Path


def _validate_windows_namespace(value: str) -> None:
    if os.name != "nt":
        return
    normalized = value.replace("/", "\\")
    folded = normalized.casefold()
    if (
        folded.startswith("\\\\.\\")
        or folded.startswith("\\??\\")
        or folded.startswith("\\\\??\\")
    ):
        raise ValueError("unsupported Windows device namespace")
    if not folded.startswith("\\\\?\\"):
        return
    suffix = normalized[4:]
    if re.match(r"^[A-Za-z]:\\", suffix):
        return
    if suffix.casefold().startswith("unc\\"):
        parts = suffix[4:].split("\\")
        if len(parts) >= 2 and parts[0] and parts[1]:
            return
    raise ValueError("unsupported Windows device namespace")


def _plain_path(value: object) -> str:
    if isinstance(value, Path):
        text = str(value)
    elif type(value) is str:
        text = value
    else:
        raise ValueError("path must be a string or pathlib.Path")
    if not text.strip():
        raise ValueError("path must be non-empty")
    if "\0" in text:
        raise ValueError("path contains an embedded NUL")
    _validate_windows_namespace(text)
    return text


def canonical_path_identity(value: object, *, base: str | Path | None = None) -> str:
    """Return a stable identity for existing or not-yet-created paths."""

    path = Path(_plain_path(value))
    if base is not None and not path.is_absolute():
        path = Path(_plain_path(base)) / path
    try:
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"cannot canonicalize path: {exc}") from exc
    normalized = str(resolved)
    _validate_windows_namespace(normalized)
    if os.name == "nt":
        normalized = normalized.replace("/", "\\")
        folded = normalized.casefold()
        if folded.startswith("\\\\?\\unc\\"):
            normalized = "\\\\" + normalized[8:]
        elif folded.startswith("\\\\?\\"):
            normalized = normalized[4:]
    return os.path.normcase(os.path.normpath(normalized))


def same_path(
    left: object,
    right: object,
    *,
    left_base: str | Path | None = None,
    right_base: str | Path | None = None,
) -> bool:
    try:
        return canonical_path_identity(left, base=left_base) == canonical_path_identity(
            right, base=right_base
        )
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def is_path_within(
    candidate: object,
    root: object,
    *,
    candidate_base: str | Path | None = None,
    root_base: str | Path | None = None,
) -> bool:
    try:
        candidate_id = canonical_path_identity(candidate, base=candidate_base)
        root_id = canonical_path_identity(root, base=root_base)
        return os.path.commonpath((candidate_id, root_id)) == root_id
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def path_lock_order_key(value: object) -> str:
    return canonical_path_identity(value).casefold()
