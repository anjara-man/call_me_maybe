"""The grammar that constrains generation of one function call.

Target text, for ``fn_add_numbers(a: number, b: number)``::

    {"name":"fn_add_numbers","parameters":{"a":12,"b":3}}
"""

from __future__ import annotations

from src.models import FunctionSpec


class CallGrammar:
    """Tells, at each step, whether a token's text may be appended.

    ``can_accept`` must not modify the state: the decoder calls it for many
    candidate tokens and then calls ``accept`` once for the chosen one.
    """

    def __init__(self, spec: FunctionSpec) -> None:
        """Start in the state before the first character of the call."""
        self.spec = spec

    @property
    def is_complete(self) -> bool:
        """True when the generated text is a full, valid call (stop here)."""
        raise NotImplementedError("CallGrammar.is_complete")

    def can_accept(self, text: str) -> bool:
        """True if appending ``text`` keeps the output a prefix of a valid call."""
        raise NotImplementedError("CallGrammar.can_accept")

    def accept(self, text: str) -> None:
        """Append ``text`` and move to the next state.

        Raises:
            ValueError: If ``can_accept(text)`` is false.
        """
        raise NotImplementedError("CallGrammar.accept")
