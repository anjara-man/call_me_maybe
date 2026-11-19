#!/usr/bin/env python3
# ABOUTME: Entry point: turns natural-language prompts into function calls with a local LLM.
# ABOUTME: Reads the function definitions and the test prompts, writes the JSON results file.

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Sequence

from function_calling import (
    CallGrammar,
    LogitsEngine,
    TokenInventory,
    decode_call,
)
from functions import call_function


def load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Function calling with constrained decoding on a local small LLM."
    )
    parser.add_argument("--functions", default="data/input/functions_definition.json")
    parser.add_argument("--prompts", default="data/input/function_calling_tests.json")
    parser.add_argument("--output", default="data/output/function_calling_results.json")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--quiet", action="store_true", help="only print the final JSON")
    return parser.parse_args(argv)


def load_model(model_name: str):
    from llm_sdk import Small_LLM_Model

    started = time.time()
    model = Small_LLM_Model(model_name=model_name)
    return model, time.time() - started


def load_inventory(model) -> TokenInventory:
    try:
        return TokenInventory.from_file(model.get_path_to_vocab_file())
    except Exception:
        # Models without a byte-level vocab.json still ship a tokenizer.json.
        return TokenInventory.from_file(model.get_path_to_tokenizer_file())


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    functions = load_json(args.functions)
    prompts = load_json(args.prompts)

    model, load_seconds = load_model(args.model)
    inventory = load_inventory(model)
    grammar = CallGrammar(functions)
    engine = LogitsEngine(model)
    if not args.quiet:
        print(f"model loaded in {load_seconds:.1f}s; vocab size {len(inventory.tokens)}")

    results = []
    started = time.time()
    for index, item in enumerate(prompts, start=1):
        prompt = item["prompt"]
        call = decode_call(
            model,
            grammar,
            inventory,
            prompt,
            functions,
            max_new_tokens=args.max_new_tokens,
            engine=engine,
        )
        result = None
        try:
            result = call_function(call["name"], call["parameters"])
        except Exception as error:  # the JSON is valid, the execution may still fail
            result = {"error": f"{type(error).__name__}: {error}"}

        record = {
            "prompt": prompt,
            "name": call["name"],
            "parameters": call["parameters"],
            "result": result,
        }
        results.append(record)
        if not args.quiet:
            print(f"[{index}/{len(prompts)}] {prompt!r} -> {json.dumps(record)}")

    directory = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(directory, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    if not args.quiet:
        print(f"{len(results)} calls in {time.time() - started:.1f}s -> {args.output}")
    else:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
