import importlib

import pytest


def test_protocol_registry_module_is_available() -> None:
    try:
        module = importlib.import_module("puma_research.protocol_registry")
    except ModuleNotFoundError as exc:
        pytest.fail(f"central protocol registry is missing: {exc}")
    assert module.PROTOCOL_VERSION == "puma_protocol_v1"
