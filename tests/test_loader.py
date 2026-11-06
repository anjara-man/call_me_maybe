"""Unit tests for :mod:`src.loader`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.errors import InputFileError
from src.loader import load_catalog, load_prompts, read_json_file, write_results
from src.models import FunctionCall, FunctionSpec, ParameterSpec


def test_missing_file_raises(tmp_path: Path) -> None:
    """A missing input file is reported, not crashed on."""
    with pytest.raises(InputFileError, match="not found"):
        read_json_file(tmp_path / "missing.json")


def test_invalid_json_raises(tmp_path: Path) -> None:
    """Malformed JSON is reported with a readable message."""
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(InputFileError, match="invalid JSON"):
        read_json_file(path)


def test_directory_instead_of_file_raises(tmp_path: Path) -> None:
    """A directory is not a JSON file."""
    with pytest.raises(InputFileError):
        read_json_file(tmp_path)


def test_load_catalog_accepts_wrapped_object(tmp_path: Path) -> None:
    """A ``{"functions": [...]}`` wrapper is supported."""
    path = tmp_path / "functions.json"
    path.write_text(json.dumps({"functions": [{"name": "fn_a"}]}), encoding="utf-8")
    assert load_catalog(path).names == ["fn_a"]


def test_load_catalog_rejects_non_list(tmp_path: Path) -> None:
    """The root document must be an array."""
    path = tmp_path / "functions.json"
    path.write_text(json.dumps({"name": "fn_a"}), encoding="utf-8")
    with pytest.raises(InputFileError, match="array"):
        load_catalog(path)


def test_load_prompts_accepts_plain_strings(tmp_path: Path) -> None:
    """A bare JSON string is accepted as a prompt."""
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(["Greet bob"]), encoding="utf-8")
    assert [entry.prompt for entry in load_prompts(path)] == ["Greet bob"]


def test_load_prompts_rejects_entry_without_prompt(tmp_path: Path) -> None:
    """An entry with no ``prompt`` key is an error."""
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps([{"text": "Greet bob"}]), encoding="utf-8")
    with pytest.raises(InputFileError, match="prompt"):
        load_prompts(path)


def test_write_results_creates_directory_and_round_trips(tmp_path: Path) -> None:
    """The result file is valid JSON with exactly the expected keys."""
    spec = FunctionSpec(
        name="fn_greet",
        parameters={"name": ParameterSpec(type="string")},
    )
    call = FunctionCall.build("Greet bob", spec, {"name": "bob"})
    output = tmp_path / "nested" / "results.json"
    write_results(output, [call])

    document = json.loads(output.read_text(encoding="utf-8"))
    assert isinstance(document, list) and len(document) == 1
    assert set(document[0]) == {"prompt", "name", "parameters"}
    assert document[0]["parameters"] == {"name": "bob"}
    assert not list(output.parent.glob("*.tmp"))
