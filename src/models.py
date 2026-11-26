"""Pydantic models: the function definitions (input) and the call format (output)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class ParameterSpec(BaseModel):
    """One argument of a function, possibly nested (object or array).

    A plain argument is just ``type``. An ``object`` keeps its own fields in
    ``properties`` and an ``array`` keeps its element type in ``items``; both
    can nest again, which is why this model refers to itself.
    """

    model_config = ConfigDict(extra="ignore")

    type: str
    description: str | None = None
    properties: dict[str, ParameterSpec] | None = None
    items: ParameterSpec | None = None
    required: list[str] | None = None


ParameterSpec.model_rebuild()


class FunctionSpec(BaseModel):
    """One function the model is allowed to call."""

    model_config = ConfigDict(extra="ignore")

    name: str
    description: str = ""
    parameters: dict[str, ParameterSpec] = {}


class FunctionCall(BaseModel):
    """One line of the result file: exactly the three keys of the subject."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, Any]


def build_call(
    prompt: str,
    spec: FunctionSpec,
    arguments: dict[str, Any],
) -> FunctionCall:
    """Check that ``arguments`` matches ``spec`` and wrap them in a FunctionCall.

    Raises:
        ValueError: If an argument is missing or unknown.
    """
    expected = set(spec.parameters)
    if set(arguments) != expected:
        raise ValueError(
            f"{spec.name}: expected arguments {sorted(expected)}, "
            f"got {sorted(arguments)}"
        )
    return FunctionCall(prompt=prompt, name=spec.name, parameters=arguments)
