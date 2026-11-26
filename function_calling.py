# ABOUTME: Constrained decoding that forces a small local LLM to write a valid function call.
# ABOUTME: The fixed JSON text is written by us; the model only chooses names and values.

"""Comment ça marche, en trois idées.

1. La forme du JSON est toujours la même : ``{"name": "...", "parameters": {...}}``.
   On n'a donc pas besoin que le modèle l'écrive. On l'ajoute nous-mêmes au
   contexte (``engine.feed_text(...)``) : impossible d'avoir une virgule oubliée.
   Le modèle ne génère que ce qui varie : le nom de la fonction et les valeurs.

2. Quand le modèle génère, on l'empêche d'écrire n'importe quoi. À chaque
   étape on lui interdit presque tout le vocabulaire et on ne garde que les
   tokens encore acceptables :
   - pour le nom : les tokens qui gardent un préfixe d'un nom connu ;
   - pour un nombre : les tokens composés de chiffres, ``-`` et ``.`` ;
   - pour une chaîne : les tokens sans guillemet et sans antislash.
   C'est le "décodage contraint" : la sortie ne peut pas être invalide.

3. Parmi les tokens autorisés, on prend le plus probable (décodage glouton).
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

# Un nombre est construit caractère par caractère : ces deux regex disent
# "ce texte peut encore devenir un nombre" et "ce texte est un nombre fini".
NUMBER_PARTIAL = re.compile(r"-?\d*\.?\d*")
NUMBER_COMPLETE = re.compile(r"-?\d+(\.\d+)?")

# Familles de tokens que l'on extrait une seule fois du vocabulaire.
NAME_TOKEN = re.compile(r"[A-Za-z0-9_]+")  # utilisable dans un nom de fonction
NUMBER_TOKEN = re.compile(r"-?[\d.]+")  # utilisable dans un nombre

MAX_NUMBER_TOKENS = 32
MAX_STRING_TOKENS = 128


# ---------------------------------------------------------------------------
# Le modèle, vu comme "donne-moi les logits du prochain token"
# ---------------------------------------------------------------------------


class Engine:
    """Suit la conversation avec le modèle et fournit les logits du token suivant.

    On passe par le modèle brut (``model._model``) pour conserver le cache KV :
    sans lui, chaque token coûterait un passage complet sur toute la séquence.
    Si le SDK ne l'expose pas, on retombe sur la méthode publique du SDK.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        self.tokenizer = getattr(model, "_tokenizer", None)
        self.raw = getattr(model, "_model", None)
        self.device = getattr(model, "_device", None)
        self.ids: list[int] = []
        self.logits: list[float] = []
        self._past = None

    def start(self, prompt_ids: list[int]) -> None:
        """Démarre une nouvelle génération à partir des tokens du prompt."""
        self.ids = []
        self._past = None
        self._run(prompt_ids)

    def feed_text(self, text: str) -> None:
        """Ajoute du texte imposé (la ponctuation du JSON) sans le générer."""
        if not text:
            return
        self._run(self.tokenizer.encode(text, add_special_tokens=False))

    def feed(self, token_ids: list[int]) -> None:
        """Ajoute un ou plusieurs tokens déjà choisis."""
        if token_ids:
            self._run(token_ids)

    def _run(self, new_ids: list[int]) -> None:
        if self.raw is None:  # SDK minimal : on recalcule tout à chaque fois
            self.ids += new_ids
            self.logits = self.model.get_logits_from_input_ids(self.ids)
            return

        import torch

        with torch.no_grad():
            out = self.raw(
                input_ids=torch.tensor([new_ids], device=self.device),
                past_key_values=self._past,
                use_cache=True,
            )
        self.ids += new_ids
        self._past = out.past_key_values
        self.logits = [float(x) for x in out.logits[0, -1]]


class Vocab:
    """Le vocabulaire du modèle, découpé en familles de tokens utilisables.

    On demande une fois au tokenizer le texte de chaque token, puis on garde
    les listes d'ids dont on a besoin. Cela évite de parcourir 150 000 tokens
    à chaque étape de génération.
    """

    def __init__(self, model: Any) -> None:
        tokenizer = getattr(model, "_tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("the SDK must expose the tokenizer")

        # Texte de chaque token, par paquets pour ne pas tout charger d'un coup.
        size = len(tokenizer)
        self.text: list[str] = []
        for start in range(0, size, 4096):
            chunk = range(start, min(start + 4096, size))
            self.text += tokenizer.batch_decode(
                [[token_id] for token_id in chunk], skip_special_tokens=True
            )

        self.name_ids = [
            i for i, text in enumerate(self.text) if NAME_TOKEN.fullmatch(text)
        ]
        self.number_ids = [
            i for i, text in enumerate(self.text) if NUMBER_TOKEN.fullmatch(text)
        ]
        # Une chaîne JSON ne peut contenir ni guillemet, ni antislash, ni retour
        # à la ligne : on écarte donc les tokens qui en contiennent.
        self.string_ids = [
            i
            for i, text in enumerate(self.text)
            if text and '"' not in text and "\\" not in text and min(text) >= " "
        ]
        # Tokens qui ouvrent/ferment une chaîne : ils servent à décider de l'arrêt.
        self.quote_ids = [i for i, text in enumerate(self.text) if text.startswith('"')]
        # Tokens qui commencent la suite du JSON (virgule ou accolade fermante).
        self.close_ids = [i for i, text in enumerate(self.text) if text[:1] in (",", "}")]
        if not (self.name_ids and self.number_ids and self.string_ids):
            raise RuntimeError("could not classify the vocabulary")


# ---------------------------------------------------------------------------
# Génération d'une valeur, token par token
# ---------------------------------------------------------------------------


def _best(engine: Engine, allowed: Sequence[int]) -> int:
    """Le token le plus probable parmi ceux qui sont autorisés."""
    if not allowed:
        raise RuntimeError("no token allowed here")
    logits = engine.logits
    return max(allowed, key=logits.__getitem__)


def read_name(engine: Engine, vocab: Vocab, names: Sequence[str]) -> str:
    """Choisit un nom de fonction : chaque token doit garder un nom possible."""
    text = ""
    while text not in names:
        allowed = [
            i
            for i in vocab.name_ids
            if any(name.startswith(text + vocab.text[i]) for name in names)
        ]
        token = _best(engine, allowed)
        text += vocab.text[token]
        engine.feed([token])
    return text


def read_number(engine: Engine, vocab: Vocab) -> str:
    """Écrit un nombre ; il s'arrête quand la suite du JSON devient plus probable."""
    text = ""
    for _ in range(MAX_NUMBER_TOKENS):
        # Tokens qui gardent un texte encore convertible en nombre.
        allowed = [
            i
            for i in vocab.number_ids
            if NUMBER_PARTIAL.fullmatch(text + vocab.text[i])
        ]
        if NUMBER_COMPLETE.fullmatch(text):
            # Le nombre se suffit à lui-même : le modèle arbitre entre continuer
            # ("26" puis "5") et passer à la suite (virgule, accolade).
            stop = max(engine.logits[i] for i in vocab.close_ids)
            if not allowed or stop > max(engine.logits[i] for i in allowed):
                return text
        token = _best(engine, allowed)
        text += vocab.text[token]
        engine.feed([token])
    return text


def read_string(engine: Engine, vocab: Vocab) -> str:
    """Écrit le contenu d'une chaîne ; le modèle décide quand la fermer."""
    text = ""
    for _ in range(MAX_STRING_TOKENS):
        stop = max(engine.logits[i] for i in vocab.quote_ids)
        token = _best(engine, vocab.string_ids)
        if stop > engine.logits[token]:  # fermer la chaîne est plus probable
            return text
        text += vocab.text[token]
        engine.feed([token])
    return text


# ---------------------------------------------------------------------------
# Le prompt
# ---------------------------------------------------------------------------


def build_messages(functions: Sequence[dict], prompt: str) -> list[dict]:
    """Le texte donné au modèle : les fonctions disponibles, puis la demande."""
    lines = [
        "You are a function calling engine. Read the user request and call exactly one function.",
        'Answer with a single JSON object: {"name": "<function name>", "parameters": {...}}',
        "",
        "Available functions:",
    ]
    for function in functions:
        params = function.get("parameters", {})
        signature = ", ".join(f"{name}: {spec.get('type')}" for name, spec in params.items())
        returns = function.get("returns", {}).get("type", "any")
        lines.append(f"- {function['name']}({signature}) -> {returns}: {function['description']}")
    lines += [
        "",
        "Rules:",
        "- name is one of the available function names.",
        "- parameters holds exactly the parameters of the chosen function.",
        "- Copy the values from the user request, without quotes or extra wording.",
        # Sans cet exemple, le petit modèle recopie parfois le mot de remplacement
        # dans ``regex`` au lieu d'écrire un motif.
        "- A regex parameter holds the pattern, e.g. ([0-9]+) for numbers or ([aeiouAEIOU]) for vowels.",
    ]
    return [
        {"role": "system", "content": "\n".join(lines)},
        {"role": "user", "content": prompt},
    ]


def encode_chat(model: Any, messages: list[dict]) -> list[int]:
    """Transforme les messages en tokens, avec le gabarit de chat du modèle."""
    tokenizer = getattr(model, "_tokenizer", None)
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        for extra in ({"enable_thinking": False}, {}):
            try:
                encoded = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, **extra
                )
            except TypeError:
                continue
            # Selon la version de transformers, on reçoit une liste ou un BatchEncoding.
            if hasattr(encoded, "keys") and "input_ids" in encoded:
                encoded = encoded["input_ids"]
            ids = list(encoded)
            return list(ids[0]) if ids and isinstance(ids[0], list) else ids
    # Repli : ChatML à la main, que tous les modèles Qwen comprennent.
    text = "".join(
        f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        for message in messages
    ) + "<|im_start|>assistant\n"
    return model.encode(text)[0].tolist()


# ---------------------------------------------------------------------------
# Assemblage : on écrit le JSON fixe, le modèle remplit les trous
# ---------------------------------------------------------------------------


def decode_call(
    model: Any,
    functions: Sequence[dict],
    prompt: str,
    *,
    engine: Engine | None = None,
    vocab: Vocab | None = None,
) -> dict:
    """Construit un appel de fonction. Le résultat est toujours du JSON valide."""
    by_name = {function["name"]: function for function in functions}
    vocab = vocab or Vocab(model)
    engine = engine or Engine(model)
    engine.start(encode_chat(model, build_messages(functions, prompt)))

    # Le nom de la fonction.
    engine.feed_text('{"name": "')
    name = read_name(engine, vocab, sorted(by_name))
    engine.feed_text('", "parameters": {')

    # Les paramètres, dans l'ordre de la définition.
    parameters: dict[str, Any] = {}
    specs = by_name[name].get("parameters", {})
    for position, (param, spec) in enumerate(specs.items()):
        engine.feed_text((", " if position else "") + json.dumps(param) + ": ")
        kind = spec.get("type")
        if kind in ("number", "integer"):
            value: Any = json.loads(read_number(engine, vocab))
            if kind == "integer" and not float(value).is_integer():
                raise ValueError(f"{param!r} must be an integer, got {value}")
            if kind == "integer":
                value = int(value)
        elif kind == "string":
            engine.feed_text('"')
            value = read_string(engine, vocab)
            engine.feed_text('"')
        else:
            raise ValueError(f"unsupported parameter type {kind!r} for {param!r}")
        parameters[param] = value

    engine.feed_text("}}")
    return {"name": name, "parameters": parameters}
