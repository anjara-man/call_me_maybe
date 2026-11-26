"""Unit tests for :mod:`src.models`."""

from __future__ import annotations

import pytest

from src.models import FunctionSpec, ParameterSpec, build_call


def add_spec() -> FunctionSpec:
    """Return a two-argument ``add`` function."""
    return FunctionSpec(
        name="fn_add_numbers",
        parameters={
            "a": ParameterSpec(type="number"),
            "b": ParameterSpec(type="number"),
        },
    )


def test_build_call_has_exactly_three_keys() -> None:
    """The output format of the subject must be respected exactly."""
    call = build_call("sum of 2 and 3", add_spec(), {"a": 2, "b": 3})
    assert set(call.model_dump()) == {"prompt", "name", "parameters"}
    assert call.name == "fn_add_numbers"
    assert call.parameters == {"a": 2, "b": 3}


def test_build_call_rejects_missing_argument() -> None:
    """Every parameter must be present."""
    with pytest.raises(ValueError, match="expected arguments"):
        build_call("sum of 2 and 3", add_spec(), {"a": 2})


def test_build_call_rejects_unknown_argument() -> None:
    """No extra argument is allowed."""
    with pytest.raises(ValueError):
        build_call("sum", add_spec(), {"a": 1, "b": 2, "c": 3})


def test_nested_parameter_definitions_are_kept() -> None:
    """An object argument keeps its own fields, an array keeps its element type."""
    spec = FunctionSpec.model_validate(
        {
            "name": "fn_move",
            "parameters": {
                "position": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "number"},
                        "y": {"type": "number", "description": "vertical"},
                    },
                    "required": ["x", "y"],
                },
                "tags": {"type": "array", "items": {"type": "string"}},
            },
        }
    )
    position = spec.parameters["position"]
    assert position.properties is not None
    assert set(position.properties) == {"x", "y"}
    assert position.properties["x"].type == "number"
    assert position.properties["y"].description == "vertical"
    assert position.required == ["x", "y"]

    tags = spec.parameters["tags"]
    assert tags.items is not None
    assert tags.items.type == "string"


def test_unknown_fields_in_definitions_are_ignored() -> None:
    """A peer-review dataset may add fields; that must not break the run."""
    spec = FunctionSpec.model_validate({"name": "fn_a", "extra": 1})
    assert spec.name == "fn_a"
    assert spec.parameters == {}
