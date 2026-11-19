# ABOUTME: Implementations of the callable functions described in data/input/functions_definition.json.
# ABOUTME: Maps the function names emitted by the model to plain Python callables.

from __future__ import annotations

import math
import re
from typing import Any, Callable


def fn_add_numbers(a: float, b: float) -> float:
    return a + b


def fn_greet(name: str) -> str:
    return f"Hello, {name}!"


def fn_reverse_string(s: str) -> str:
    return s[::-1]


def fn_get_square_root(a: float) -> float:
    return math.sqrt(a)


def fn_substitute_string_with_regex(source_string: str, regex: str, replacement: str) -> str:
    return re.sub(regex, replacement, source_string)


REGISTRY: dict[str, Callable[..., Any]] = {
    "fn_add_numbers": fn_add_numbers,
    "fn_greet": fn_greet,
    "fn_reverse_string": fn_reverse_string,
    "fn_get_square_root": fn_get_square_root,
    "fn_substitute_string_with_regex": fn_substitute_string_with_regex,
}


def call_function(name: str, parameters: dict) -> Any:
    """Run the decoded call. Unknown names raise instead of silently failing."""
    try:
        function = REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown function {name!r}") from None
    return function(**parameters)
