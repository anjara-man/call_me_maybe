*This project has been created as part of the 42 curriculum by <login1>[, <login2>[, <login3>[...]]].*

# call me maybe — function calling with a 0.6B model

## Description

This project turns natural language requests into structured function calls.
Given `"What is the sum of 2 and 3?"`, the program does not answer `5`: it
returns the name of the function to call and its typed arguments.

```json
{ "prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers",
  "parameters": { "a": 2.0, "b": 3.0 } }
```

The output is guaranteed to be valid JSON that matches the schema of
`functions_definition.json`, because the tokens the model is allowed to produce
are restricted at every generation step (constrained decoding). Qwen3-0.6B is
small and would only produce well-formed JSON by chance; the structure comes
from the decoder, not from the prompt.

## Instructions

Requirements: Python 3.10+, [uv](https://docs.astral.sh/uv/), and the `llm_sdk/`
package provided with the subject, copied at the root of the repository (next
to `src/`).

```bash
make install        # uv sync: creates the environment from uv.lock
make run            # uv run python -m src
make debug          # uv run python -m pdb -m src
make lint           # flake8 . + mypy . (subject flags)
make lint-strict    # optional, mypy --strict
make clean          # removes caches and __pycache__
make test           # uv run pytest (not graded)
```

Explicit paths (the reviewer may change the input files):

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

`--dry-run` loads and validates the input files without loading the model,
which is handy while developing. Results are written to
`data/output/function_calling_results.json` by default; that directory is
generated at runtime and is **not** committed.

## Algorithm

TODO: describe the constrained decoding approach.

Suggested outline:

1. The prompt lists the available functions and the user request.
2. A grammar (state machine) describes, for the selected function, the exact
   JSON text to generate: `{"name": ..., "parameters": {...}}`.
3. At each step the model's logits are masked: a token is kept only if its text
   keeps the output a prefix of a valid call. Invalid tokens get `-inf`.
4. The best remaining token is chosen (greedy), appended, and the grammar
   advances. Generation stops when the grammar is complete.
5. Numbers, strings (with JSON escapes) and booleans each have their own
   sub-machine, which is why the produced JSON is both syntactically valid and
   schema-compliant.

Also explain: how tokens are mapped to text (vocabulary file, byte-level
details), how the function name is chosen among the valid names only, and why
greedy decoding is used.

## Design decisions

TODO: key choices, for example:

- `pydantic` models for the input schema and for the output format;
- a deliberately small code base, one file per concern: `models` (schemas),
  `data` (input/output), `grammar` (what may be generated), `decoder` (how it
  is generated) and `cli` (the command line);
- bad files raise `ValueError` with a readable message, which `main` catches:
  the user never sees a traceback;
- one failing prompt is reported and skipped instead of aborting the run.

## Performance analysis

TODO: measured numbers on the reference dataset.

| Metric | Value |
| --- | --- |
| Valid JSON output | TODO % |
| Correct function selection | TODO % |
| Correct arguments | TODO % |
| Total runtime (all prompts) | TODO s |

## Challenges faced

TODO: for example the vocabulary/token mapping, multi-character tokens spanning
several grammar states, terminating numbers, keeping generation fast without a
KV cache, and handling malformed input files.

## Testing strategy

TODO: unit tests (`make test`), a validation script that re-parses the output
and checks it against the definitions, and manual edge cases (empty string,
special characters, ambiguous prompts, missing file, invalid JSON).

## Resources

- Qwen3-0.6B model card: <https://huggingface.co/Qwen/Qwen3-0.6B>
- JSON specification (RFC 8259): <https://www.rfc-editor.org/rfc/rfc8259>
- Constrained decoding / grammar-guided generation, e.g. the Outlines
  documentation (ideas only, the library is forbidden here):
  <https://dottxt-ai.github.io/outlines/>
- Pydantic documentation: <https://docs.pydantic.dev/>
- Flake8 and mypy documentation: <https://flake8.pycqa.org/>, <https://mypy.readthedocs.io/>

### Use of AI

TODO: state honestly which tasks AI helped with (for example: understanding
constrained decoding, reviewing the grammar state machine, drafting tests) and
which parts were written and verified by hand. Never claim AI wrote less than it
did, and do not include AI-written code you cannot explain.
