"""Command line: read the input files, write one call per prompt, save.

Every expected problem becomes one clear "Error: ..." line on stderr and
a non-zero exit code. The program never shows a Python traceback.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

from pydantic import BaseModel, Field, ValidationError

from .decoder import ConstrainedDecoder, Stats
from .files import check_output, load_functions, load_prompts, save_calls
from .llm import LLM
from .models import FunctionCall, FunctionDefinition
from .prompt import build_prompt


class Settings(BaseModel):
    """Command line options, validated by pydantic."""

    functions_definition: Path = Path("data/input/functions_definition.json")
    input: Path = Path("data/input/function_calling_tests.json")
    output: Path = Path("data/output/function_calls.json")
    model: str = "Qwen/Qwen3-0.6B"
    max_tokens: int = Field(default=100, ge=1)
    verbose: bool = False


def parse_args(argv: Optional[Sequence[str]] = None) -> Settings:
    """Read the command line options."""
    default = Settings()
    parser = argparse.ArgumentParser(
        prog="uv run python -m src",
        description="Translate natural language requests into function "
        "calls, with constrained decoding.",
    )
    parser.add_argument(
        "--functions_definition", type=Path,
        default=default.functions_definition, metavar="FILE",
        help=f"available functions (default: {default.functions_definition})",
    )
    parser.add_argument(
        "--input", type=Path, default=default.input, metavar="FILE",
        help=f"prompts to process (default: {default.input})",
    )
    parser.add_argument(
        "--output", type=Path, default=default.output, metavar="FILE",
        help=f"where to write the calls (default: {default.output})",
    )
    parser.add_argument(
        "--model", default=default.model, metavar="NAME",
        help=f"model to use (default: {default.model})",
    )
    parser.add_argument(
        "--max_tokens", type=int, default=default.max_tokens, metavar="N",
        help="max tokens for one argument value "
        f"(default: {default.max_tokens})",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="show every generation step",
    )
    try:
        return Settings(**vars(parser.parse_args(argv)))
    except ValidationError as exc:
        error = exc.errors()[0]
        parser.error(f"--{error['loc'][0]}: {error['msg']}")  # exits


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the program and return the exit code (0 = success)."""
    try:
        return run(parse_args(argv))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # safety net: never show a traceback
        print(f"Unexpected error: {exc!r}", file=sys.stderr)
        return 1


def run(settings: Settings) -> int:
    """Do the work once the options are known."""
    functions = load_functions(settings.functions_definition)
    prompts = load_prompts(settings.input)
    check_output(settings.output)
    print(f"Loaded {len(functions)} functions and {len(prompts)} prompts.")
    if not prompts:
        save_calls(settings.output, [])
        print(f"Nothing to do: wrote an empty list to {settings.output}")
        return 0

    print(f"Loading {settings.model} ...", flush=True)
    decoder = ConstrainedDecoder.create(
        LLM(model_name=settings.model),
        max_tokens=settings.max_tokens,
        verbose=settings.verbose,
    )

    calls: List[FunctionCall] = []
    total = Stats()
    failed = 0
    started = time.perf_counter()
    for index, item in enumerate(prompts, start=1):
        print(f"[{index}/{len(prompts)}] {item.prompt}", flush=True)
        call = solve(decoder, functions, item.prompt, total)
        if call is None:
            failed += 1
            call = FunctionCall.placeholder(item.prompt, functions[0])
        else:
            arguments = json.dumps(call.parameters, ensure_ascii=False)
            print(f"      -> {call.name} {arguments}", flush=True)
        calls.append(call)

    save_calls(settings.output, calls)
    seconds = time.perf_counter() - started
    print(
        f"\nDone: {len(prompts) - failed}/{len(prompts)} calls in "
        f"{seconds:.1f}s ({total.llm_tokens} tokens chosen by the LLM, "
        f"{total.fixed_tokens} written without it)."
    )
    print(f"Results written to {settings.output}")
    return 1 if failed else 0


def solve(
    decoder: ConstrainedDecoder,
    functions: List[FunctionDefinition],
    prompt: str,
    total: Stats,
) -> Optional[FunctionCall]:
    """Return the call for one prompt, or None if it failed.

    A failure is reported but does not stop the other prompts.
    """
    try:
        gen = decoder.generate(build_prompt(functions, prompt), functions)
        total.llm_tokens += gen.stats.llm_tokens
        total.fixed_tokens += gen.stats.fixed_tokens
        return FunctionCall.from_generated(prompt, gen.output(), functions)
    except Exception as exc:
        print(f"      Error on this prompt: {exc}", file=sys.stderr)
        return None
