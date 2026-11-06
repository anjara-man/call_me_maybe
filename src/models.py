"""Pydantic models for the input files and the generated output.

Input files are parsed permissively (``extra="ignore"``) so that an unexpected
extra field in a peer-review dataset does not make the whole run fail. The
output model is strict (``extra="forbid"``) because the subject requires
exactly the keys ``prompt``, ``name`` and ``parameters``.
"""

from __future__ import annotations

from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator

from src.errors import SchemaValidationError

JSONType = Literal["string", "number", "integer", "boolean", "array", "object", "null"]

JSONValue = Any
"""Any value allowed inside the ``parameters`` object of a generated call."""


class ParameterSpec(BaseModel):
    """Describe one function argument (or one return value)."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    type: JSONType
    description: str | None = None
    items: ParameterSpec | None = None
    properties: dict[str, ParameterSpec] | None = None
    required: list[str] | None = None


class FunctionSpec(BaseModel):
    """One callable function, as described in ``functions_definition.json``."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, ParameterSpec] = Field(default_factory=dict)
    returns: ParameterSpec | None = None


class FunctionCatalog(RootModel[list[FunctionSpec]]):
    """The complete list of functions the model may call."""

    @model_validator(mode="after")
    def _no_duplicate_names(self) -> FunctionCatalog:
        seen: set[str] = set()
        for spec in self.root:
            if spec.name in seen:
                raise ValueError(f"duplicate function name: {spec.name}")
            seen.add(spec.name)
        return self

    @property
    def names(self) -> list[str]:
        """Return the function names, in declaration order."""
        return [spec.name for spec in self.root]

    def by_name(self, name: str) -> FunctionSpec | None:
        """Return the function called ``name``, or ``None`` if unknown."""
        for spec in self.root:
            if spec.name == name:
                return spec
        return None


class TestPrompt(BaseModel):
    """One natural language request to translate into a function call."""

    model_config = ConfigDict(extra="ignore")

    prompt: str


class FunctionCall(BaseModel):
    """One entry of ``data/output/function_calling_results.json``."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, JSONValue]

    @classmethod
    def build(
        cls,
        prompt: str,
        spec: FunctionSpec,
        parameters: Mapping[str, JSONValue],
    ) -> FunctionCall:
        """Build a validated call for ``spec`` from raw generated arguments.

        Args:
            prompt: The original natural language request.
            spec: The function that was selected.
            parameters: The arguments produced by the decoder.

        Returns:
            A validated :class:`FunctionCall`.

        Raises:
            SchemaValidationError: If an argument is missing, unexpected, or
                has a type incompatible with the function definition.
        """
        return cls(
            prompt=prompt,
            name=spec.name,
            parameters=coerce_parameters(spec, parameters),
        )


def coerce_parameters(
    spec: FunctionSpec,
    parameters: Mapping[str, JSONValue],
) -> dict[str, JSONValue]:
    """Validate generated arguments against a function definition.

    Args:
        spec: The function that was selected.
        parameters: The raw arguments produced by the decoder.

    Returns:
        The arguments, ordered as in ``spec.parameters`` and coerced to the
        Python type implied by each ``ParameterSpec`` (``number`` becomes a
        ``float``, for instance).

    Raises:
        SchemaValidationError: If the arguments do not match the definition.
    """
    missing = [name for name in spec.parameters if name not in parameters]
    if missing:
        raise SchemaValidationError(
            f"{spec.name}: missing argument(s): {', '.join(missing)}"
        )
    unexpected = [name for name in parameters if name not in spec.parameters]
    if unexpected:
        raise SchemaValidationError(
            f"{spec.name}: unexpected argument(s): {', '.join(unexpected)}"
        )
    return {
        name: coerce_value(spec.name, name, param, parameters[name])
        for name, param in spec.parameters.items()
    }


def coerce_value(
    function: str,
    argument: str,
    param: ParameterSpec,
    value: JSONValue,
) -> JSONValue:
    """Check one generated value and return it with the right Python type.

    Args:
        function: The function name, used in error messages.
        argument: The argument name, used in error messages.
        param: The specification of that argument.
        value: The decoded value.

    Returns:
        The value, coerced when needed (``number`` -> ``float``).

    Raises:
        SchemaValidationError: If the value does not match the specification.
    """
    where = f"{function}.{argument}"
    kind = param.type
    if kind == "string":
        if not isinstance(value, str):
            raise SchemaValidationError(f"{where}: expected string, got {_kind(value)}")
        return value
    if kind == "boolean":
        if not isinstance(value, bool):
            raise SchemaValidationError(
                f"{where}: expected boolean, got {_kind(value)}"
            )
        return value
    if kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaValidationError(
                f"{where}: expected integer, got {_kind(value)}"
            )
        return value
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SchemaValidationError(f"{where}: expected number, got {_kind(value)}")
        return float(value)
    if kind == "null":
        if value is not None:
            raise SchemaValidationError(f"{where}: expected null, got {_kind(value)}")
        return None
    if kind == "array":
        if not isinstance(value, list):
            raise SchemaValidationError(f"{where}: expected array, got {_kind(value)}")
        return value
    if kind == "object":
        if not isinstance(value, dict):
            raise SchemaValidationError(f"{where}: expected object, got {_kind(value)}")
        return value
    raise SchemaValidationError(f"{where}: unsupported type {kind!r}")


def _kind(value: JSONValue) -> str:
    """Return a short human readable JSON type name for an error message."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__
