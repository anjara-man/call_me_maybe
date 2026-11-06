"""The constrained decoding loop.

One step of the loop:

1. ``logits = model.get_logits_from_input_ids(input_ids)``
2. mask: for every candidate token, test its text against the grammar and set
   the logit of invalid tokens to ``-inf``;
3. pick the best remaining token (**greedy** argmax: deterministic and more
   accurate than sampling with a 0.6B model);
4. append the token text to the output, advance the grammar, append the token
   id to ``input_ids`` and repeat until the grammar is complete.

Performance notes, because the SDK only exposes full-sequence logits (no KV
cache) and every step re-encodes the whole sequence:

* keep the prompt short and the output minimal (no indentation, no spaces);
* stop the moment the grammar reaches its final state;
* iterating over the whole vocabulary at every step is expensive: group tokens
  by their first character once, and prune with the grammar state, instead of
  testing every token every time.
"""

from __future__ import annotations

from typing import Any, Protocol

from src.grammar import CallGrammar
from src.models import FunctionCatalog, FunctionSpec
from src.vocab import Vocab


class LogitsModel(Protocol):
    """The part of ``llm_sdk.Small_LLM_Model`` this project relies on."""

    def get_logits_from_input_ids(self, input_ids: list[int]) -> Any:
        """Return one logit per token of the vocabulary."""

    def get_path_to_vocab_file(self) -> str:
        """Return the path to the vocabulary JSON file."""

    def encode(self, text: str) -> Any:
        """Encode a text into a tensor of token ids."""


class ConstrainedDecoder:
    """Turn a prompt into a valid function name and argument mapping.

    Attributes:
        model: The LLM wrapper.
        vocab: The model vocabulary.
        max_new_tokens: Safety bound on the number of generated tokens.
    """

    def __init__(
        self,
        model: LogitsModel,
        vocab: Vocab,
        max_new_tokens: int = 256,
    ) -> None:
        """Store the model and vocabulary used for generation.

        Args:
            model: The LLM wrapper.
            vocab: The model vocabulary.
            max_new_tokens: Safety bound on the number of generated tokens.
        """
        self.model = model
        self.vocab = vocab
        self.max_new_tokens = max_new_tokens

    def select_function(
        self,
        catalog: FunctionCatalog,
        question: str,
    ) -> FunctionSpec:
        """Ask the model which function answers ``question``.

        The model must be the one choosing (no keyword heuristics): restrict its
        choice to the valid names and take the token with the best logit.

        Args:
            catalog: The available functions.
            question: The user request.

        Returns:
            The selected function.

        Raises:
            GenerationError: If no choice can be made.
        """
        raise NotImplementedError(
            f"function selection is not implemented yet ({len(catalog.root)} "
            "function(s) available)"
        )

    def generate_arguments(
        self,
        spec: FunctionSpec,
        question: str,
    ) -> dict[str, Any]:
        """Generate the arguments of ``spec`` for ``question``.

        Args:
            spec: The selected function.
            question: The user request.

        Returns:
            A mapping of argument names to decoded JSON values.

        Raises:
            GenerationError: If generation fails or exceeds ``max_new_tokens``.
        """
        raise NotImplementedError(
            f"argument generation is not implemented yet for {spec.name}"
        )

    def generate_call(
        self,
        catalog: FunctionCatalog,
        question: str,
    ) -> tuple[FunctionSpec, dict[str, Any]]:
        """Select a function and generate its arguments.

        Implement this by building the prompt (:func:`src.prompt.build_prompt`),
        generating the call text with a :class:`~src.grammar.CallGrammar`, and
        parsing the result.

        Args:
            catalog: The available functions.
            question: The user request.

        Returns:
            The selected function and its arguments.

        Raises:
            GenerationError: If no valid call can be generated.
        """
        raise NotImplementedError("generate_call is not implemented yet")

    def _allowed_logits(self, grammar: CallGrammar, logits: list[float]) -> list[float]:
        """Return ``logits`` with ``-inf`` on every token the grammar rejects.

        Args:
            grammar: The current grammar state.
            logits: The raw logits of the model.

        Returns:
            The masked logits.

        Raises:
            GenerationError: If no token is allowed in the current state.
        """
        raise NotImplementedError("token masking is not implemented yet")
