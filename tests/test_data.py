"""Unit tests for :mod:`src.data`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data import load_functions, load_json, load_prompts, save_results
from src.models import FunctionSpec, ParameterSpec, build_call


def test_missing_file_raises(tmp_path: Path) -> None:
    """A missing input file is reported, not crashed on."""
    with pytest.raises(ValueError, match="not found"):
        load_json(tmp_path / "missing.json")


def test_invalid_json_raises(tmp_path: Path) -> None:
    """Malformed JSON is reported with the line number."""
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_json(path)


def test_load_functions_rejects_non_list(tmp_path: Path) -> None:
    """The root document must be an array."""
    path = tmp_path / "functions.json"
    path.write_text(json.dumps({"name": "fn_a"}), encoding="utf-8")
    with pytest.raises(ValueError, match="list of functions"):
        load_functions(path)


def test_load_prompts_accepts_objects_and_strings(tmp_path: Path) -> None:
    """Both ``{"prompt": ...}`` entries and bare strings are accepted."""
    path = tmp_path / "prompts.json"
    document = [{"prompt": "Greet bob"}, "Greet amy"]
    path.write_text(json.dumps(document), encoding="utf-8")
    assert load_prompts(path) == ["Greet bob", "Greet amy"]


def test_load_prompts_rejects_entry_without_prompt(tmp_path: Path) -> None:
    """An entry with no ``prompt`` key is an error."""
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps([{"text": "Greet bob"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="prompt"):
        load_prompts(path)


def test_save_results_creates_directory(tmp_path: Path) -> None:
    """The result file is valid JSON with exactly the expected keys."""
    spec = FunctionSpec(
        name="fn_greet",
        parameters={"name": ParameterSpec(type="string")},
    )
    call = build_call("Greet bob", spec, {"name": "bob"})
    output = tmp_path / "nested" / "results.json"
    save_results(output, [call])

    document = json.loads(output.read_text(encoding="utf-8"))
    assert document == [
        {"prompt": "Greet bob", "name": "fn_greet", "parameters": {"name": "bob"}}
    ]
