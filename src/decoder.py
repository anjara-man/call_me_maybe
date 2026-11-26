"""Prompt building, vocabulary access and the constrained decoding loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.models import FunctionSpec


def build_prompt(functions: list[FunctionSpec], question: str) -> str:
    """Return the text sent to the model for one question."""
    lines = [
        "You are a function calling engine. Reply with JSON only.",
        "",
        "Functions:",
    ]
    for spec in functions:
        params = ", ".join(f"{name}: {p.type}" for name, p in spec.parameters.items())
        lines.append(f"- {spec.name}({params}): {spec.description}")
    lines += ["", f"Request: {question}", "Function call:"]
    return "\n".join(lines)


def load_vocab(path: str) -> dict[int, str]:
    """Read the vocabulary file and return ``{token id: raw token string}``.

    A ``{token: id}`` file raises a clear error: the id is always the key here.

    Raises:
        ValueError: If the file is unreadable or has an unexpected layout.
    """
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"vocabulary unreadable ({path}): {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{path}: a JSON object is expected")
    vocab: dict[int, str] = {}
    for key, value in document.items():
        if not isinstance(value, str):
            raise ValueError(f"{path}: bad vocabulary entry {key!r}")
        try:
            vocab[int(key)] = value
        except ValueError as exc:
            raise ValueError(f"{path}: bad token id {key!r}") from exc
    return vocab


class ConstrainedDecoder:
    """Turn a question into a function name and its arguments."""

    def __init__(
        self,
        model: Any,
        vocab: dict[int, str],
        max_new_tokens: int = 256,
    ) -> None:
        """Store the SDK model wrapper and its vocabulary."""
        self.model = model
        self.vocab = vocab
        self.max_new_tokens = max_new_tokens

    def generate_call(
        self,
        functions: list[FunctionSpec],
        question: str,
    ) -> tuple[FunctionSpec, dict[str, Any]]:
        """Generate one call for ``question``.

        The loop to write, once the token -> text mapping is right (import
        ``CallGrammar`` from :mod:`src.grammar`)::

            input_ids = model.encode(build_prompt(functions, question))
            text = ""
            while not grammar.is_complete:
                logits = model.get_logits_from_input_ids(input_ids)
                allowed = [tid for tid, tok in vocab if grammar.can_accept(tok)]
                best = max(allowed, key=lambda tid: logits[tid])
                text += vocab[best]
                grammar.accept(vocab[best])
                input_ids += [best]

        Returns:
            The selected function and its decoded arguments.

        Raises:
            ValueError: If no token is allowed or the budget is exhausted.
        """
        raise NotImplementedError("ConstrainedDecoder.generate_call")
