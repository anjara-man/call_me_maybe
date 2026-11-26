"""Command line interface: ``python -m src``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

from src.data import load_functions, load_prompts, save_results
from src.decoder import ConstrainedDecoder, load_vocab
from src.models import FunctionCall, build_call

FUNCTIONS_PATH = Path("data/input/functions_definition.json")
INPUT_PATH = Path("data/input/function_calling_tests.json")
OUTPUT_PATH = Path("data/output/function_calling_results.json")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line described by the subject."""
    parser = argparse.ArgumentParser(prog="python -m src")
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=FUNCTIONS_PATH,
        metavar="FILE",
        help=f"function definitions (default: {FUNCTIONS_PATH})",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        metavar="FILE",
        help=f"prompts to process (default: {INPUT_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        metavar="FILE",
        help=f"result file (default: {OUTPUT_PATH})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="only load the input files, without running the model",
    )
    return parser.parse_args(argv)


def load_model() -> Any:
    """Import and instantiate the model wrapper provided by the subject.

    Raises:
        ValueError: If ``llm_sdk`` is missing or cannot start.
    """
    try:
        from llm_sdk import Small_LLM_Model
    except ImportError as exc:
        raise ValueError(
            "llm_sdk not found: copy the llm_sdk/ directory provided with "
            "the subject next to src/"
        ) from exc
    return Small_LLM_Model()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the program; return the process exit status."""
    args = parse_args(argv)
    try:
        functions = load_functions(args.functions_definition)
        questions = load_prompts(args.input)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"{len(functions)} function(s), {len(questions)} prompt(s)", file=sys.stderr)
    if args.dry_run:
        for spec in functions:
            print(f"  {spec.name}: {list(spec.parameters)}", file=sys.stderr)
        return 0

    try:
        model = load_model()
        decoder = ConstrainedDecoder(model, load_vocab(model.get_path_to_vocab_file()))
    except (ValueError, AttributeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    calls: list[FunctionCall] = []
    for index, question in enumerate(questions, start=1):
        try:
            spec, arguments = decoder.generate_call(functions, question)
            calls.append(build_call(question, spec, arguments))
        except (ValueError, NotImplementedError) as exc:
            print(f"warning: prompt #{index}: {exc}", file=sys.stderr)

    try:
        save_results(args.output, calls)
    except OSError as exc:
        print(f"error: cannot write {args.output}: {exc}", file=sys.stderr)
        return 2
    print(f"{len(calls)}/{len(questions)} call(s) written to {args.output}")
    return 0 if len(calls) == len(questions) else 1
