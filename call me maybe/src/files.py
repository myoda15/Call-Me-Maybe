"""Read the input files and write the output file."""

import json
import sys
from pathlib import Path
from typing import List, Type, TypeVar

from pydantic import BaseModel, ValidationError

from .models import FunctionCall

Model = TypeVar("Model", bound=BaseModel)


def load(path: Path, model: Type[Model]) -> List[Model]:
    """Read a JSON array and turn each entry into a `model` object.

    Invalid entries are skipped with a warning.

    Raises:
        OSError: if the file is missing or cannot be read.
        ValueError: if the file is not a valid JSON array.
    """
    with open(path, encoding="utf-8") as file:
        try:
            data = json.load(file)
        except ValueError as error:
            raise ValueError(f"{path} is not valid JSON: {error}")
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array")
    items: List[Model] = []
    for entry in data:
        try:
            items.append(model.model_validate(entry))
        except ValidationError as error:
            print(f"Warning: entry ignored in {path}: {error}",
                  file=sys.stderr)
    return items


def save(path: Path, calls: List[FunctionCall]) -> None:
    """Write the function calls as a JSON array, creating the folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump([call.model_dump() for call in calls], file,
                  indent=2, ensure_ascii=False)
