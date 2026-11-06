"""The grammar enforced during generation.

The decoder produces the text of a function call one token at a time. Before a
candidate token is allowed, the grammar must say whether the text of that token
keeps the output a *prefix* of a valid answer. That is the whole idea of
constrained decoding: invalid tokens get ``-inf`` logits, so the model can only
produce JSON that both parses and matches the schema.

Target language, for a function ``fn_add_numbers(a: number, b: number)``::

    {"name":"fn_add_numbers","parameters":{"a":<number>,"b":<number>}}

The suggested state machine (implement it as ``_State`` in this module):

1. ``ObjectStart``     expects ``{``
2. ``NameKey``         expects exactly ``"name"`` (write the characters one by
                       one, or accept them as a single token)
3. ``NameSeparator``   expects ``:``
4. ``NameValue``       expects ``"`` then one of ``catalog.names`` then ``"``;
                       this is the only place where the model chooses freely,
                       and only among valid names (a "one-of" state)
5. ``ParametersKey``   expects ``,`` ``"parameters"`` ``:`` ``{``
6. ``ArgumentList``    for each parameter of the selected function, in order:
                       ``"<name>"`` ``:`` <value of that parameter's type>
                       followed by ``;`` (a comma, unless it is the last one)
7. ``ObjectEnd``       expects ``}`` ``}``; the grammar is then complete.

Value sub-machines, one per JSON type:

* ``string``  -> ``"``, escaped characters (``\\"``, ``\\\\``, ``\\n``, ``\\uXXXX``)
                 and then the closing ``"``. The closing quote must be
                 reachable without breaking the escape state.
* ``number``  -> ``-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?``, and the
                 value must be *terminated* before the next ``,`` or ``}``.
* ``boolean`` -> ``true`` or ``false``.
* ``null``    -> ``null``.
* ``array``   -> ``[`` values separated by ``,`` then ``]`` (bonus).
* ``object``  -> nested key/value pairs (bonus).

Two invariants to check with unit tests:

* at every state, at least one token of the vocabulary is allowed, otherwise
  generation can never progress;
* a finished grammar always yields text that ``json.loads`` accepts.
"""

from __future__ import annotations

from src.models import FunctionSpec


class CallGrammar:
    """Incremental validator of the JSON text of one function call.

    The decoder calls :meth:`can_accept` on a copy of the current state for
    every candidate token, then :meth:`accept` once for the chosen one.

    Attributes:
        spec: The function call being generated.
    """

    def __init__(self, spec: FunctionSpec) -> None:
        """Create a grammar in its initial state.

        Args:
            spec: The function whose arguments must be generated.
        """
        self.spec = spec

    @property
    def is_complete(self) -> bool:
        """Return ``True`` when the generated text is a full, valid call."""
        raise NotImplementedError("CallGrammar.is_complete is not implemented yet")

    def can_accept(self, text: str) -> bool:
        """Tell whether ``text`` can be appended to the current state.

        Args:
            text: The text of a candidate token (possibly several characters,
                possibly an incomplete number or string).

        Returns:
            ``True`` if the output would still be a prefix of a valid call.
        """
        raise NotImplementedError("CallGrammar.can_accept is not implemented yet")

    def accept(self, text: str) -> None:
        """Append ``text`` and move to the next state.

        Args:
            text: The text of the accepted token.

        Raises:
            ValueError: If ``text`` is not accepted by the current state.
        """
        raise NotImplementedError("CallGrammar.accept is not implemented yet")

    def copy(self) -> CallGrammar:
        """Return an independent copy of this state, for look-ahead checks."""
        raise NotImplementedError("CallGrammar.copy is not implemented yet")
