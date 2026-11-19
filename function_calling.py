# ABOUTME: Constrained decoding that forces a small LLM to emit valid function-call JSON.
# ABOUTME: Builds a small automaton for the JSON grammar and masks the logits at every step.

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

WS_CHARS = " \t\n\r"
DIGITS = "0123456789"
HEX_CHARS = "0123456789abcdefABCDEF"
ESCAPABLE = '"\\/bfnrt'

END_PROGRAM = "__end__"  # pseudo program reached when the JSON is fully written


# ---------------------------------------------------------------------------
# Byte level <-> token string helpers (GPT-2 style byte-level BPE vocabularies)
# ---------------------------------------------------------------------------

def _bytes_to_unicode() -> dict[int, str]:
    """Mapping used by byte-level BPE tokenizers to make every byte printable."""
    visible = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = visible[:]
    extra = 0
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            codepoints.append(256 + extra)
            extra += 1
    return {byte: chr(cp) for byte, cp in zip(visible, codepoints)}


BYTES_TO_UNICODE = _bytes_to_unicode()
UNICODE_TO_BYTES = {char: byte for byte, char in BYTES_TO_UNICODE.items()}


class TokenInventory:
    """Every vocabulary entry as raw bytes, plus an index on the first byte."""

    def __init__(self, vocab: dict[str, int]) -> None:
        if not vocab:
            raise ValueError("empty vocabulary")
        self.tokens: list[bytes] = [b""] * (max(vocab.values()) + 1)
        for token, token_id in vocab.items():
            raw = bytearray()
            for char in token:
                byte = UNICODE_TO_BYTES.get(char)
                if byte is None:  # added/special token that is not byte-level
                    raw = bytearray()
                    break
                raw.append(byte)
            if raw:
                self.tokens[token_id] = bytes(raw)

        self.by_first_byte: dict[int, list[int]] = {}
        for token_id, raw in enumerate(self.tokens):
            if raw:
                self.by_first_byte.setdefault(raw[0], []).append(token_id)

        self._safe_string_ids: list[int] | None = None
        self._special_string_ids: list[int] | None = None

    @classmethod
    def from_file(cls, path: str) -> "TokenInventory":
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        # tokenizer.json stores the vocabulary under "model"."vocab"
        if "model" in data and "vocab" in data["model"]:
            data = data["model"]["vocab"]
        return cls(data)

    @property
    def safe_string_ids(self) -> list[int]:
        """Tokens that stay inside a JSON string without ending it.

        They hold no quote, no backslash and no control byte, so they are valid
        in every string body and leave the automaton in the same state.
        """
        if self._safe_string_ids is None:
            self._safe_string_ids = [
                token_id
                for token_id, raw in enumerate(self.tokens)
                if raw and not any(byte in (0x22, 0x5C) or byte < 0x20 for byte in raw)
            ]
        return self._safe_string_ids

    @property
    def special_string_ids(self) -> list[int]:
        """Tokens holding a quote or a backslash: they may close or escape a string.

        Whether they fit depends on the string being written, so the grammar
        checks them one by one.
        """
        if self._special_string_ids is None:
            safe = set(self.safe_string_ids)
            self._special_string_ids = [
                token_id for token_id, raw in enumerate(self.tokens) if raw and token_id not in safe
            ]
        return self._special_string_ids


# ---------------------------------------------------------------------------
# Grammar
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class State:
    """Position inside the grammar automaton."""

    program: str  # "prefix" or a function name
    pc: int  # index of the current instruction
    aux: tuple = ()  # sub-state of the current instruction
    name: str | None = None  # function chosen during the "name" instruction


def _build_trie(names: Iterable[str]) -> dict:
    root: dict[str, Any] = {}
    for name in names:
        node = root
        for char in name:
            node = node.setdefault(char, {})
        node["\0"] = True
    return root


class CallGrammar:
    """JSON grammar of ``{"name": <function>, "parameters": {...}}``.

    The allowed language is finite in shape: the function name must be one of
    the declared ones and the parameters are exactly those of that function.
    """

    def __init__(self, functions: Sequence[dict]) -> None:
        self.functions = {fn["name"]: fn for fn in functions}
        self.names = tuple(sorted(self.functions))
        self.names_set = set(self.names)
        self.trie = _build_trie(self.names)

        self.programs: dict[str, list[tuple]] = {"prefix": self._prefix_program()}
        for name, fn in self.functions.items():
            self.programs[name] = self._parameter_program(fn)

        self.start = State("prefix", 0)
        self.end_state = State(END_PROGRAM, 0)
        self._allowed_cache: dict[State, list[int]] = {}

    # -- program construction ------------------------------------------------

    def _prefix_program(self) -> list[tuple]:
        return [
            ("ws",),
            ("lit", "{"),
            ("ws",),
            ("lit", '"name"'),
            ("ws",),
            ("lit", ":"),
            ("ws",),
            ("lit", '"'),
            ("name", self.trie),
            ("lit", '"'),
            ("ws",),
            ("lit", ","),
            ("ws",),
            ("lit", '"parameters"'),
            ("ws",),
            ("lit", ":"),
            ("ws",),
            ("lit", "{"),
            ("select",),
        ]

    def _parameter_program(self, fn: dict) -> list[tuple]:
        program: list[tuple] = []
        params = list(fn.get("parameters", {}).items())
        for index, (param_name, spec) in enumerate(params):
            program += [
                ("ws",),
                ("lit", json.dumps(param_name)),
                ("ws",),
                ("lit", ":"),
                ("ws",),
            ]
            program += self._value_program(param_name, spec.get("type"))
            if index < len(params) - 1:
                program += [("ws",), ("lit", ",")]
        program += [("ws",), ("lit", "}"), ("ws",), ("lit", "}")]
        return program

    @staticmethod
    def _value_program(param_name: str, param_type: Any) -> list[tuple]:
        if param_type in ("number", "integer"):
            return [("num",)]
        if param_type == "string":
            return [("lit", '"'), ("str",), ("lit", '"')]
        if param_type == "boolean":
            return [("bool",)]
        raise ValueError(
            f"unsupported type {param_type!r} for parameter {param_name!r}"
        )

    # -- automaton -----------------------------------------------------------

    def _goto(self, state: State, pc: int) -> State | None:
        """Move to ``pc`` in the current program, resolving program switches."""
        while True:
            program = self.programs[state.program]
            if pc < len(program) and program[pc][0] == "select":
                if state.name is None:  # pragma: no cover - defensive
                    raise RuntimeError("parameter program selected before the name")
                state = State(state.name, 0, (), state.name)
                program = self.programs[state.program]
                pc = 0
                continue
            if pc >= len(program):
                return self.end_state
            return State(state.program, pc, (), state.name)

    def advance(self, state: State | None, char: str) -> State | None:
        """Feed one character; ``None`` means the character is not allowed."""
        if state is None or state.program == END_PROGRAM:
            return None
        instruction = self.programs[state.program][state.pc]
        kind = instruction[0]

        if kind == "ws":
            if char in WS_CHARS:
                return State(state.program, state.pc, (), state.name)
            return self.advance(self._goto(state, state.pc + 1), char)

        if kind == "lit":
            text = instruction[1]
            offset = state.aux[0] if state.aux else 0
            if char != text[offset]:
                return None
            if offset + 1 == len(text):
                return self._goto(state, state.pc + 1)
            return State(state.program, state.pc, (offset + 1,), state.name)

        if kind == "name":
            prefix = state.aux[0] if state.aux else ""
            node = self._trie_node(prefix)
            if char != "\0" and char in node:
                return State(state.program, state.pc, (prefix + char,), state.name)
            if node.get("\0") and char == '"':
                chosen = self._goto(State(state.program, state.pc, (), prefix), state.pc + 1)
                return self.advance(chosen, char)
            return None

        if kind == "num":
            stage = state.aux[0] if state.aux else "start"
            if stage == "start":
                if char == "-":
                    return State(state.program, state.pc, ("int0",), state.name)
                if char in DIGITS:
                    return State(state.program, state.pc, ("int",), state.name)
                return None
            if stage == "int0":
                if char in DIGITS:
                    return State(state.program, state.pc, ("int",), state.name)
                return None
            if stage == "int":
                if char in DIGITS:
                    return State(state.program, state.pc, ("int",), state.name)
                if char == ".":
                    return State(state.program, state.pc, ("dot",), state.name)
                return self.advance(self._goto(state, state.pc + 1), char)
            if stage == "dot":
                if char in DIGITS:
                    return State(state.program, state.pc, ("frac",), state.name)
                return None
            if stage == "frac":
                if char in DIGITS:
                    return State(state.program, state.pc, ("frac",), state.name)
                return self.advance(self._goto(state, state.pc + 1), char)
            return None

        if kind == "str":
            stage = state.aux[0] if state.aux else "body"
            if stage == "body":
                if char == "\\":
                    return State(state.program, state.pc, ("esc",), state.name)
                if char == '"':
                    return self.advance(self._goto(state, state.pc + 1), char)
                if ord(char) < 0x20:
                    return None
                return State(state.program, state.pc, ("body",), state.name)
            if stage == "esc":
                if char in ESCAPABLE:
                    return State(state.program, state.pc, ("body",), state.name)
                if char == "u":
                    return State(state.program, state.pc, ("u1",), state.name)
                return None
            if stage.startswith("u"):
                remaining = int(stage[1])
                if char not in HEX_CHARS:
                    return None
                if remaining == 4:
                    return State(state.program, state.pc, ("body",), state.name)
                return State(state.program, state.pc, (f"u{remaining + 1}",), state.name)
            return None

        if kind == "bool":
            written = state.aux[0] if state.aux else ""
            for literal in ("true", "false"):
                if literal.startswith(written + char):
                    candidate = written + char
                    if candidate == literal:
                        return self._goto(state, state.pc + 1)
                    return State(state.program, state.pc, (candidate,), state.name)
            return None

        raise RuntimeError(f"unknown instruction {instruction!r}")  # pragma: no cover

    def _trie_node(self, prefix: str) -> dict:
        node = self.trie
        for char in prefix:
            node = node[char]
        return node

    # -- token level ---------------------------------------------------------

    def in_plain_string_body(self, state: State | None) -> bool:
        if state is None or state.program == END_PROGRAM:
            return False
        instruction = self.programs[state.program][state.pc]
        return instruction[0] == "str" and state.aux in ((), ("body",))

    def feed(self, state: State | None, raw: bytes) -> State | None:
        """Feed a whole token; ``None`` means the token is not allowed here."""
        if state is None or state.program == END_PROGRAM:
            return None
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            # A token may hold half of a multi-byte character: fine inside a string
            # as long as it cannot terminate it or introduce a control byte.
            if self.in_plain_string_body(state):
                if any(byte in (0x22, 0x5C) or byte < 0x20 for byte in raw):
                    return None
                return state
            return None
        for char in text:
            state = self.advance(state, char)
            if state is None:
                return None
        return state

    def allowed_tokens(self, state: State, inventory: TokenInventory) -> list[int]:
        """Token ids that keep the output on a valid path of the grammar."""
        if state is None or state.program == END_PROGRAM:
            return []
        cached = self._allowed_cache.get(state)
        if cached is not None:
            return cached

        if self.in_plain_string_body(state):
            # Most tokens simply stay inside the string; the few that hold a quote
            # or a backslash have to be checked against the following instructions.
            allowed = list(inventory.safe_string_ids) + [
                token_id
                for token_id in inventory.special_string_ids
                if self.feed(state, inventory.tokens[token_id]) is not None
            ]
        else:
            # Only tokens starting with a character that is allowed right now can work.
            first_bytes = [
                byte for byte in range(256) if self.feed(state, bytes([byte])) is not None
            ]
            candidates: list[int] = []
            for byte in first_bytes:
                candidates.extend(inventory.by_first_byte.get(byte, ()))
            allowed = [
                token_id
                for token_id in candidates
                if self.feed(state, inventory.tokens[token_id]) is not None
            ]

        if not allowed:  # pragma: no cover - defensive
            raise RuntimeError(f"no token allowed in state {state!r}")
        self._allowed_cache[state] = allowed
        return allowed

    def is_complete(self, state: State | None) -> bool:
        return state is not None and state.program == END_PROGRAM


# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------

def build_messages(functions: Sequence[dict], prompt: str) -> list[dict]:
    lines = [
        "You are a function calling engine. Read the user request and call exactly one function.",
        'Answer with a single JSON object: {"name": "<function name>", "parameters": {...}}',
        "",
        "Available functions:",
    ]
    for fn in functions:
        params = fn.get("parameters", {})
        signature = ", ".join(f"{name}: {spec.get('type')}" for name, spec in params.items())
        returns = fn.get("returns", {}).get("type", "any")
        lines.append(f"- {fn['name']}({signature}) -> {returns}: {fn['description']}")
    lines += [
        "",
        "Rules:",
        "- name is one of the available function names.",
        "- parameters holds exactly the parameters of the chosen function.",
        "- Copy the values from the user request, without quotes or extra wording.",
    ]
    return [
        {"role": "system", "content": "\n".join(lines)},
        {"role": "user", "content": prompt},
    ]


def encode_messages(model: Any, messages: list[dict]) -> list[int]:
    tokenizer = getattr(model, "_tokenizer", None)
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        for extra in ({"enable_thinking": False}, {}):
            try:
                encoded = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    **extra,
                )
            except TypeError:
                continue
            # Recent transformers wrap the ids in a BatchEncoding.
            if hasattr(encoded, "keys") and "input_ids" in encoded:
                encoded = encoded["input_ids"]
            ids = list(encoded)
            return list(ids[0]) if ids and isinstance(ids[0], list) else ids
    # Fallback: plain ChatML, which every Qwen checkpoint understands.
    text = "".join(
        f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        for message in messages
    ) + "<|im_start|>assistant\n"
    return model.encode(text)[0].tolist()


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

class LogitsEngine:
    """Next-token logits, keeping the KV cache when the SDK exposes the raw model."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self._torch = getattr(model, "_model", None)
        self._device = getattr(model, "_device", None)
        self._past = None
        self._logits: list[float] = []
        self.token_ids: list[int] = []

    def reset(self, token_ids: Sequence[int]) -> None:
        self.token_ids = list(token_ids)
        self._past = None
        if self._torch is not None:
            import torch

            with torch.no_grad():
                out = self._torch(
                    input_ids=torch.tensor([self.token_ids], device=self._device),
                    use_cache=True,
                )
            self._past = out.past_key_values
            self._logits = [float(x) for x in out.logits[0, -1]]
        else:
            self._logits = self._model.get_logits_from_input_ids(self.token_ids)

    @property
    def logits(self) -> list[float]:
        return self._logits

    def push(self, token_id: int) -> None:
        self.token_ids.append(token_id)
        if self._torch is not None:
            import torch

            with torch.no_grad():
                out = self._torch(
                    input_ids=torch.tensor([[token_id]], device=self._device),
                    past_key_values=self._past,
                    use_cache=True,
                )
            self._past = out.past_key_values
            self._logits = [float(x) for x in out.logits[0, -1]]
        else:
            self._logits = self._model.get_logits_from_input_ids(self.token_ids)


def decode_call(
    model: Any,
    grammar: CallGrammar,
    inventory: TokenInventory,
    prompt: str,
    functions: Sequence[dict],
    *,
    max_new_tokens: int = 200,
    engine: LogitsEngine | None = None,
) -> dict:
    """Greedy decoding under the grammar constraints; always returns valid JSON."""
    engine = engine or LogitsEngine(model)
    engine.reset(encode_messages(model, build_messages(functions, prompt)))

    state = grammar.start
    produced = bytearray()
    for _ in range(max_new_tokens):
        if grammar.is_complete(state):
            break
        allowed = grammar.allowed_tokens(state, inventory)
        logits = engine.logits
        best = max(allowed, key=lambda token_id: logits[token_id])
        next_state = grammar.feed(state, inventory.tokens[best])
        if next_state is None:  # pragma: no cover - defensive
            raise RuntimeError(f"token {best} rejected by the grammar it came from")
        produced += inventory.tokens[best]
        state = next_state
        engine.push(best)
    else:
        raise RuntimeError(f"generation exceeded {max_new_tokens} tokens")

    if not grammar.is_complete(state):
        raise RuntimeError("generation stopped before the JSON was complete")

    completion = produced.decode("utf-8", "strict")
    return json.loads(completion)
