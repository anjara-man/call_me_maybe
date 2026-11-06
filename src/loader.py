"""Reading the input files and writing the result file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from pydantic import ValidationError

from src.errors import InputFileError, OutputFileError
from src.models import FunctionCall, FunctionCatalog, TestPrompt


def read_json_file(path: Path) -> Any:
    """Read and parse a JSON file.

    Args:
        path: The file to read.

    Returns:
        The decoded JSON document.

    Raises:
        InputFileError: If the file is missing, unreadable or not valid JSON.
    """
    if not path.exists():
        raise InputFileError(f"input file not found: {path}")
    if not path.is_file():
        raise InputFileError(f"not a regular file: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise InputFileError(
            f"{path}: invalid JSON ({exc.msg} at line {exc.lineno}, "
            f"column {exc.colno})"
        ) from exc
    except OSError as exc:
        raise InputFileError(f"{path}: cannot read file ({exc})") from exc
    except UnicodeDecodeError as exc:
        raise InputFileError(f"{path}: file is not valid UTF-8 ({exc})") from exc


def load_catalog(path: Path) -> FunctionCatalog:
    """Load the functions the model is allowed to call.

    Both a bare JSON array and an object with a ``functions`` key are accepted.

    Args:
        path: Path to ``functions_definition.json``.

    Returns:
        The parsed catalog.

    Raises:
        InputFileError: If the file is unusable or the schema does not match.
    """
    document = read_json_file(path)
    if isinstance(document, dict) and "functions" in document:
        document = document["functions"]
    if not isinstance(document, list):
        raise InputFileError(
            f"{path}: expected a JSON array of function definitions, "
            f"got {type(document).__name__}"
        )
    try:
        return FunctionCatalog.model_validate(document)
    except ValidationError as exc:
        raise InputFileError(f"{path}: invalid function definition ({exc})") from exc


def load_prompts(path: Path) -> list[TestPrompt]:
    """Load the natural language requests to process.

    Each entry is normally ``{"prompt": "..."}``; a bare JSON string is also
    accepted.

    Args:
        path: Path to ``function_calling_tests.json``.

    Returns:
        The parsed prompts.

    Raises:
        InputFileError: If the file is unusable or an entry has no prompt.
    """
    document = read_json_file(path)
    if not isinstance(document, list):
        raise InputFileError(
            f"{path}: expected a JSON array of prompts, got {type(document).__name__}"
        )
    prompts: list[TestPrompt] = []
    for index, entry in enumerate(document):
        if isinstance(entry, str):
            entry = {"prompt": entry}
        if not isinstance(entry, dict) or "prompt" not in entry:
            raise InputFileError(f"{path}: entry #{index} has no 'prompt' field")
        try:
            prompts.append(TestPrompt.model_validate(entry))
        except ValidationError as exc:
            raise InputFileError(f"{path}: invalid entry #{index} ({exc})") from exc
    return prompts


def write_results(path: Path, calls: Sequence[FunctionCall]) -> None:
    """Write the generated calls as a JSON array.

    The parent directory is created when needed and the file is replaced
    atomically, so a crash never leaves a half-written result behind.

    Args:
        path: Destination file.
        calls: The calls to serialise.

    Raises:
        OutputFileError: If the directory cannot be created or the file cannot
            be written.
    """
    payload = [call.model_dump() for call in calls]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        temporary.replace(path)
    except OSError as exc:
        raise OutputFileError(f"{path}: cannot write results ({exc})") from exc
