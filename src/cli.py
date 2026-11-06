"""Command line interface: ``python -m src``.

The whole program is driven from here: parse the arguments, load the input
files, generate one call per prompt and write the result file. Every failure is
reported as a readable message with a non-zero exit status, never as a
traceback.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence, cast

from src.decoder import ConstrainedDecoder, LogitsModel
from src.errors import InputFileError, OutputFileError, ProjectError, SdkError
from src.loader import load_catalog, load_prompts, write_results
from src.models import FunctionCall, FunctionCatalog, TestPrompt
from src.vocab import load_vocab

DEFAULT_FUNCTIONS_PATH = Path("data/input/functions_definition.json")
DEFAULT_INPUT_PATH = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT_PATH = Path("data/output/function_calling_results.json")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser of the program.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description=(
            "Translate natural language prompts into function calls using a "
            "small LLM and constrained decoding."
        ),
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=DEFAULT_FUNCTIONS_PATH,
        metavar="FILE",
        help=f"function definitions (default: {DEFAULT_FUNCTIONS_PATH})",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        metavar="FILE",
        help=f"prompts to process (default: {DEFAULT_INPUT_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        metavar="FILE",
        help=f"result file (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="load and describe the input files, without running the model",
    )
    return parser


def load_model() -> LogitsModel:
    """Instantiate the model wrapper provided by the subject.

    Returns:
        The model, used only through the public methods of ``llm_sdk``.

    Raises:
        SdkError: If ``llm_sdk`` is missing or cannot be initialised.
    """
    try:
        from llm_sdk import Small_LLM_Model
    except ImportError as exc:
        raise SdkError(
            "the llm_sdk package was not found: copy the llm_sdk/ directory "
            "provided with the subject next to src/, then rerun the program"
        ) from exc
    try:
        model = Small_LLM_Model()
    except Exception as exc:  # noqa: BLE001 - the SDK may fail in many ways
        raise SdkError(f"cannot initialise the model: {exc}") from exc
    return cast(LogitsModel, model)


def process(
    decoder: ConstrainedDecoder,
    catalog: FunctionCatalog,
    prompts: Sequence[TestPrompt],
    output_path: Path,
) -> int:
    """Generate one function call per prompt and write the result file.

    Args:
        decoder: The constrained decoder.
        catalog: The available functions.
        prompts: The prompts to process.
        output_path: Where to write the results.

    Returns:
        ``0`` if every prompt was processed, ``1`` if some of them failed.

    Raises:
        OutputFileError: If the result file cannot be written.
    """
    calls: list[FunctionCall] = []
    failures = 0
    for index, entry in enumerate(prompts, start=1):
        try:
            spec, arguments = decoder.generate_call(catalog, entry.prompt)
            calls.append(FunctionCall.build(entry.prompt, spec, arguments))
        except ProjectError as exc:
            failures += 1
            print(f"warning: prompt #{index}: {exc}", file=sys.stderr)
    write_results(output_path, calls)
    print(
        f"{len(calls)}/{len(prompts)} prompt(s) processed, "
        f"{failures} failure(s), results in {output_path}"
    )
    return 0 if failures == 0 else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the program.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when ``None``.

    Returns:
        The process exit status.
    """
    args = build_parser().parse_args(argv)
    try:
        catalog = load_catalog(args.functions_definition)
        prompts = load_prompts(args.input)
    except InputFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"loaded {len(catalog.root)} function(s) and {len(prompts)} prompt(s)",
        file=sys.stderr,
    )
    if args.dry_run:
        for spec in catalog.root:
            print(f"  {spec.name}: {list(spec.parameters)}", file=sys.stderr)
        return 0

    try:
        model = load_model()
        vocab = load_vocab(Path(model.get_path_to_vocab_file()))
    except (SdkError, InputFileError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"loaded vocabulary ({len(vocab)} tokens)", file=sys.stderr)

    decoder = ConstrainedDecoder(model, vocab)
    try:
        return process(decoder, catalog, prompts, args.output)
    except OutputFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
