"""Construction of the raw text prompt sent to the model.

The prompt only *guides* the model: the structure of the answer is guaranteed
by constrained decoding (see :mod:`src.grammar` and :mod:`src.decoder`).
Keeping the prompt short and deterministic matters, because the prompt is
re-encoded at every generation step.
"""

from __future__ import annotations

from src.models import FunctionCatalog, FunctionSpec, ParameterSpec

INSTRUCTIONS = (
    "You are a function calling engine. "
    "Read the user request and select the single function that answers it. "
    "Fill every argument with the correct value. "
    "Reply with JSON only."
)


def describe_parameters(parameters: dict[str, ParameterSpec]) -> str:
    """Render an argument list as ``a: number, b: number``.

    Args:
        parameters: The parameters of one function.

    Returns:
        A short signature fragment, or ``""`` when there are no arguments.
    """
    return ", ".join(f"{name}: {spec.type}" for name, spec in parameters.items())


def describe_function(spec: FunctionSpec) -> str:
    """Render one function definition on a single line.

    Args:
        spec: The function to describe.

    Returns:
        A line such as ``- fn_add_numbers(a: number, b: number): Add ...``.
    """
    signature = describe_parameters(spec.parameters)
    description = spec.description.strip()
    if description:
        return f"- {spec.name}({signature}): {description}"
    return f"- {spec.name}({signature})"


def build_prompt(catalog: FunctionCatalog, question: str) -> str:
    """Build the prompt for one user request.

    Args:
        catalog: The functions available to the model.
        question: The natural language request.

    Returns:
        The raw prompt text, ready to be encoded.
    """
    lines = [INSTRUCTIONS, "", "Functions:"]
    lines.extend(describe_function(spec) for spec in catalog.root)
    lines.extend(
        [
            "",
            f"Request: {question}",
            "Function call:",
        ]
    )
    return "\n".join(lines)
