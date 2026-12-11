"""Reading and writing the JSON files, with clear error messages.

Every problem (missing file, invalid JSON, wrong shape...) is turned into
a ``ValueError`` whose message tells the user what is wrong. The entry
point prints that message instead of a traceback.
"""

import json
import sys
from pathlib import Path
from typing import Any, List

from pydantic import ValidationError

from .models import FunctionCall, FunctionDefinition, PromptItem


def read_json(path: Path, what: str) -> Any:
    """Return the parsed content of the JSON file *path*.

    Args:
        path: File to read.
        what: Name of the file for error messages ("prompt file"...).

    Raises:
        ValueError: if the file is missing, unreadable or not valid JSON.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise ValueError(f"{what} not found: {path}") from None
    except IsADirectoryError:
        raise ValueError(f"{what} is a directory: {path}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{what} is not valid JSON ({path}, line {exc.lineno}, "
            f"column {exc.colno}): {exc.msg}"
        ) from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read {what} ({path}): {exc}") from None


def load_functions(path: Path) -> List[FunctionDefinition]:
    """Load the function definitions, skipping invalid entries.

    Raises:
        ValueError: if the file cannot be used at all, or if it contains
            no valid function.
    """
    what = "function definition file"
    data = read_json(path, what)
    if not isinstance(data, list):
        raise ValueError(f"{what} must contain a JSON array: {path}")
    functions: List[FunctionDefinition] = []
    for index, entry in enumerate(data):
        try:
            function = FunctionDefinition.model_validate(entry)
        except ValidationError as exc:
            _warn(f"{what}: entry #{index} ignored: {_short(exc)}")
            continue
        if any(f.name == function.name for f in functions):
            _warn(f"{what}: duplicate function {function.name!r} ignored")
            continue
        functions.append(function)
    if not functions:
        raise ValueError(f"{what} contains no valid function: {path}")
    return functions


def load_prompts(path: Path) -> List[PromptItem]:
    """Load the prompts, skipping invalid entries.

    Raises:
        ValueError: if the file is missing, invalid, or not an array.
    """
    what = "prompt file"
    data = read_json(path, what)
    if not isinstance(data, list):
        raise ValueError(f"{what} must contain a JSON array: {path}")
    prompts: List[PromptItem] = []
    for index, entry in enumerate(data):
        try:
            prompts.append(PromptItem.model_validate(entry))
        except ValidationError as exc:
            _warn(f"{what}: entry #{index} ignored: {_short(exc)}")
    return prompts


def check_output(path: Path) -> None:
    """Fail early if the output file could not be written.

    Done before loading the model, so a bad ``--output`` is reported in
    one second instead of after the whole run.

    Raises:
        ValueError: if the path is a directory or cannot be created.
    """
    if path.is_dir():
        raise ValueError(f"output path is a directory: {path}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"cannot create {path.parent}: {exc}") from None


def save_calls(path: Path, calls: List[FunctionCall]) -> None:
    """Write *calls* to *path* as a JSON array.

    Raises:
        ValueError: if the file cannot be written.
    """
    payload = [call.model_dump() for call in calls]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot write the output ({path}): {exc}") from None


def _short(exc: ValidationError) -> str:
    """Return a one-line summary of a pydantic error."""
    first = exc.errors()[0]
    where = ".".join(str(part) for part in first["loc"]) or "entry"
    return f"{where}: {first['msg']}"


def _warn(message: str) -> None:
    """Print a warning on stderr."""
    print(f"Warning: {message}", file=sys.stderr)
