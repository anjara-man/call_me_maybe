"""Access to the model vocabulary.

Constrained decoding needs the *text* of every token of the vocabulary: the
decoder asks "may the next token be ``'"a"``?" before allowing it.

Two things must be checked against the real file returned by
``Small_LLM_Model.get_path_to_vocab_file()`` before going further:

1. the JSON layout (``{"token": id}``, ``{id: token}`` or a list of tokens);
2. how a token string maps to actual text. Byte-level BPE vocabularies store
   a space as ``Ġ`` (or as ``Ġ``-like glyphs) and non-ASCII bytes as escapes,
   so the raw string is *not* the text the model produces. Writing that
   conversion is the first real task of the project.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from src.errors import InputFileError


@dataclass(frozen=True)
class Vocab:
    """Immutable mapping between token ids and raw token strings."""

    id_to_token: Mapping[int, str]
    token_to_id: Mapping[str, int]

    def __len__(self) -> int:
        """Return the number of tokens in the vocabulary."""
        return len(self.id_to_token)

    def raw(self, token_id: int) -> str:
        """Return the raw vocabulary string of ``token_id``.

        Args:
            token_id: A token id produced by the model.

        Returns:
            The string exactly as stored in the vocabulary file.

        Raises:
            KeyError: If the id is not part of the vocabulary.
        """
        return self.id_to_token[token_id]

    # TODO(you): ``text(self, token_id: int) -> str`` converting the raw token
    # string into the text it actually appends to the generated output. This is
    # the single most important detail of the whole project: get it right on a
    # few tricky tokens (" ", "\\n", quotes, accents, "\\u00e9", multi-byte
    # characters) before writing any decoding logic.


def load_vocab(path: Path) -> Vocab:
    """Load the vocabulary file of the model.

    Args:
        path: Path returned by ``get_path_to_vocab_file()``.

    Returns:
        The loaded vocabulary.

    Raises:
        InputFileError: If the file is missing, invalid, or uses an unsupported
            layout.
    """
    import json

    if not path.exists():
        raise InputFileError(f"vocabulary file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            document: Any = json.load(handle)
    except json.JSONDecodeError as exc:
        raise InputFileError(f"{path}: invalid JSON ({exc})") from exc
    except OSError as exc:
        raise InputFileError(f"{path}: cannot read file ({exc})") from exc

    id_to_token: dict[int, str] = _to_mapping(document, path)
    token_to_id = {token: token_id for token_id, token in id_to_token.items()}
    if len(token_to_id) != len(id_to_token):
        raise InputFileError(f"{path}: several ids share the same token string")
    return Vocab(id_to_token=id_to_token, token_to_id=token_to_id)


def _to_mapping(document: Any, path: Path) -> dict[int, str]:
    """Normalise the three plausible vocabulary layouts into ``id -> token``."""
    if isinstance(document, list):
        return {index: str(token) for index, token in enumerate(document)}
    if isinstance(document, dict):
        mapping: dict[int, str] = {}
        for key, value in document.items():
            try:
                if isinstance(value, int):
                    mapping[value] = str(key)
                else:
                    mapping[int(key)] = str(value)
            except (TypeError, ValueError) as exc:
                raise InputFileError(
                    f"{path}: unexpected vocabulary entry {key!r}"
                ) from exc
        return mapping
    raise InputFileError(
        f"{path}: unsupported vocabulary layout ({type(document).__name__})"
    )
