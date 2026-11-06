"""Unit tests for :mod:`src.models`."""

from __future__ import annotations

import pytest

from src.errors import SchemaValidationError
from src.models import (
    FunctionCall,
    FunctionCatalog,
    FunctionSpec,
    ParameterSpec,
    coerce_parameters,
)


def make_spec() -> FunctionSpec:
    """Return a two-argument ``add`` function used by several tests."""
    return FunctionSpec(
        name="fn_add_numbers",
        description="Add two numbers.",
        parameters={
            "a": ParameterSpec(type="number"),
            "b": ParameterSpec(type="number"),
        },
    )


def test_catalog_lists_names_in_order() -> None:
    """The catalog keeps the declaration order and exposes names."""
    catalog = FunctionCatalog.model_validate(
        [
            {"name": "fn_b", "parameters": {}},
            {"name": "fn_a", "parameters": {}},
        ]
    )
    assert catalog.names == ["fn_b", "fn_a"]
    assert catalog.by_name("fn_a") is not None
    assert catalog.by_name("fn_missing") is None


def test_catalog_rejects_duplicate_names() -> None:
    """Duplicate function names make the definition file ambiguous."""
    with pytest.raises(ValueError):
        FunctionCatalog.model_validate([{"name": "fn_a"}, {"name": "fn_a"}])


def test_catalog_ignores_unknown_fields() -> None:
    """An unexpected extra field must not break the whole dataset."""
    catalog = FunctionCatalog.model_validate([{"name": "fn_a", "extra": 1}])
    assert catalog.names == ["fn_a"]


def test_coerce_parameters_converts_number_to_float() -> None:
    """Integers are accepted for ``number`` arguments and become floats."""
    parameters = coerce_parameters(make_spec(), {"a": 2, "b": 3.5})
    assert parameters == {"a": 2.0, "b": 3.5}
    assert isinstance(parameters["a"], float)


def test_coerce_parameters_rejects_booleans_as_numbers() -> None:
    """``True`` is a boolean in JSON, not the number 1."""
    with pytest.raises(SchemaValidationError):
        coerce_parameters(make_spec(), {"a": True, "b": 1})


def test_coerce_parameters_reports_missing_and_unexpected() -> None:
    """Both missing and unexpected arguments are rejected."""
    with pytest.raises(SchemaValidationError, match="missing"):
        coerce_parameters(make_spec(), {"a": 1})
    with pytest.raises(SchemaValidationError, match="unexpected"):
        coerce_parameters(make_spec(), {"a": 1, "b": 2, "c": 3})


def test_build_produces_exactly_three_keys() -> None:
    """The output format of the subject must be respected exactly."""
    call = FunctionCall.build("sum of 2 and 3", make_spec(), {"a": 2, "b": 3})
    assert set(call.model_dump()) == {"prompt", "name", "parameters"}
    assert call.name == "fn_add_numbers"
    assert call.parameters == {"a": 2.0, "b": 3.0}
