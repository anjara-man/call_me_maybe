"""Reading the two input files and writing the result file.

Every bad file raises ``ValueError`` with a readable message; ``main`` catches it
and prints it, so the user never sees a traceback.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.models import FunctionCall, FunctionSpec


def load_json(path: Path) -> Any:
    """Return the parsed content of a JSON file.

    Raises:
        ValueError: If the file is missing, unreadable or not valid JSON.
    """
    if not path.exists():
        raise ValueError(f"input file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path}: cannot read file ({exc})") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON at line {exc.lineno}") from exc


def load_functions(path: Path) -> list[FunctionSpec]:
    """Load ``functions_definition.json``.

    Raises:
        ValueError: If the document is not a list of valid definitions.
    """
    document = load_json(path)
    if not isinstance(document, list):
        raise ValueError(f"{path}: a list of functions is expected")
    try:
        return [FunctionSpec.model_validate(item) for item in document]
    except ValidationError as exc:
        raise ValueError(f"{path}: invalid function definition ({exc})") from exc


def load_prompts(path: Path) -> list[str]:
    """Load ``function_calling_tests.json`` as a list of questions.

    Accepts ``{"prompt": "..."}`` entries and bare strings.

    Raises:
        ValueError: If the document is not a list, or an entry has no prompt.
    """
    document = load_json(path)
    if not isinstance(document, list):
        raise ValueError(f"{path}: a list of prompts is expected")
    prompts: list[str] = []
    for index, item in enumerate(document):
        if isinstance(item, str):
            prompts.append(item)
        elif isinstance(item, dict) and isinstance(item.get("prompt"), str):
            prompts.append(item["prompt"])
        else:
            raise ValueError(f"{path}: entry #{index} has no 'prompt' field")
    return prompts


def save_results(path: Path, calls: list[FunctionCall]) -> None:
    """Write the calls as a JSON array, creating the directory if needed.

    Raises:
        OSError: If the file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [call.model_dump() for call in calls]
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
