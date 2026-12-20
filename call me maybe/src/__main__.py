"""Entry point: uv run python -m src."""

import argparse
import json
import sys
import time
from pathlib import Path

from .decoder import generate
from .files import load, save
from .llm import load_llm
from .models import Function, Prompt


def parse_args() -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(prog="python -m src")
    parser.add_argument("--functions_definition", type=Path,
                        default=Path("data/input/functions_definition.json"))
    parser.add_argument("--input", type=Path,
                        default=Path("data/input/function_calling_tests.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/output/function_calls.json"))
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--verbose", action="store_true",
                        help="show every generation step")
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    """Read the files, generate one call per prompt, save the calls."""
    functions = load(args.functions_definition, Function)
    prompts = load(args.input, Prompt)
    if not functions:
        raise ValueError(f"no valid function in {args.functions_definition}")
    save(args.output, [])  # fail now, not at the end, if we cannot write

    llm = load_llm(args.model)
    calls = []
    start = time.time()
    for item in prompts:
        print(item.prompt)
        call = generate(llm, functions, item.prompt, args.verbose)
        print(f"  -> {call.name} {json.dumps(call.parameters)}")
        calls.append(call)
    save(args.output, calls)
    print(f"{len(calls)} calls saved in {args.output} "
          f"({time.time() - start:.1f}s)")


def main() -> int:
    """Run the program; every error becomes a clear message."""
    try:
        run(parse_args())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
