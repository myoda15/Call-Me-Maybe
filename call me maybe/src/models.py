"""Pydantic models for the JSON documents the program reads and writes.

* ``functions_definition.json``  -> list of :class:`FunctionDefinition`
* ``function_calling_tests.json`` -> list of :class:`PromptItem`
* ``function_calls.json``         -> list of :class:`FunctionCall`
"""

import json
import math
import sys
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Parameter types the constrained decoder knows how to enforce.
ParamType = Literal["number", "integer", "string", "boolean"]


class ParameterSpec(BaseModel):
    """Type of one function parameter, e.g. ``{"type": "number"}``.

    Attributes:
        type: One of ``number``, ``integer``, ``string`` or ``boolean``.
        description: Optional text, shown to the model in the prompt.
        enum: Optional list of the only values allowed for this parameter.
    """

    model_config = ConfigDict(extra="ignore")

    type: ParamType
    description: str = ""
    enum: Optional[List[Any]] = None

    @model_validator(mode="after")
    def _check_enum(self) -> "ParameterSpec":
        """Make sure every enum value is unique and has the right type."""
        if self.enum is None:
            return self
        if not self.enum:
            raise ValueError("'enum' must not be empty")
        for value in self.enum:
            self.convert(value)
        if len({json.dumps(value) for value in self.enum}) != len(self.enum):
            raise ValueError("'enum' contains the same value twice")
        return self

    def convert(self, value: Any) -> Any:
        """Return *value* converted to this type, or raise ValueError.

        ``number`` always becomes a float (``2`` -> ``2.0``), like in the
        subject's example output.
        """
        if self.type == "boolean" and isinstance(value, bool):
            return value
        if self.type == "string" and isinstance(value, str):
            return value
        if self.type == "integer" and _is_int(value):
            return int(value)
        if self.type == "number" and (_is_int(value) or _is_float(value)):
            try:
                number = float(value)
            except OverflowError:  # an int too big for a float
                number = math.inf if value > 0 else -math.inf
            # "1e999" would become inf, written "Infinity": not valid JSON.
            # Keep the largest float instead.
            return max(-sys.float_info.max, min(sys.float_info.max, number))
        raise ValueError(f"{value!r} is not a valid {self.type}")

    def describe(self) -> str:
        """Return the type as shown in the prompt, e.g. ``string``."""
        if self.enum is None:
            return self.type
        options = ", ".join(json.dumps(value) for value in self.enum)
        return f"{self.type} (one of {options})"


class ReturnSpec(BaseModel):
    """Return type of a function. Only informative: never decoded."""

    model_config = ConfigDict(extra="ignore")

    type: str = "any"


class FunctionDefinition(BaseModel):
    """One function the model may call."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1)
    description: str = ""
    parameters: Dict[str, ParameterSpec] = Field(default_factory=dict)
    returns: Optional[ReturnSpec] = None

    def signature(self) -> str:
        """Return ``name(a: number, b: number) -> number`` for the prompt."""
        args = ", ".join(
            f"{name}: {spec.describe()}"
            for name, spec in self.parameters.items()
        )
        result = self.returns.type if self.returns else "any"
        return f"{self.name}({args}) -> {result}"


class PromptItem(BaseModel):
    """One natural-language request from the input file."""

    model_config = ConfigDict(extra="ignore")

    prompt: str


class FunctionCall(BaseModel):
    """One entry of the output file: exactly these three keys."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: Dict[str, Any]

    @classmethod
    def from_generated(
        cls,
        prompt: str,
        text: str,
        functions: List[FunctionDefinition],
    ) -> "FunctionCall":
        """Check the text written by the decoder and build the call.

        Constrained decoding already guarantees valid JSON with the right
        keys and types; this is a last safety check that also converts the
        values (``number`` -> float).

        Raises:
            ValueError: if the text does not describe a valid call.
        """
        data = json.loads(text)
        function = next(
            (f for f in functions if f.name == data["name"]), None
        )
        if function is None:
            raise ValueError(f"unknown function {data['name']!r}")
        arguments = data["parameters"]
        if set(arguments) != set(function.parameters):
            raise ValueError(f"wrong arguments for {function.name}")
        parameters = {
            name: spec.convert(arguments[name])
            for name, spec in function.parameters.items()
        }
        return cls(prompt=prompt, name=function.name, parameters=parameters)

    @classmethod
    def placeholder(
        cls, prompt: str, function: FunctionDefinition
    ) -> "FunctionCall":
        """Return a schema-valid call with default values.

        Used only when a prompt fails, so that the output still has one
        entry per prompt, in the same order as the input.
        """
        defaults: Dict[str, Any] = {
            "number": 0.0, "integer": 0, "string": "", "boolean": False,
        }
        parameters = {
            name: spec.convert(spec.enum[0]) if spec.enum
            else defaults[spec.type]
            for name, spec in function.parameters.items()
        }
        return cls(prompt=prompt, name=function.name, parameters=parameters)


def _is_int(value: Any) -> bool:
    """Return True for ints (bool is a subclass of int, so exclude it)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_float(value: Any) -> bool:
    """Return True for floats."""
    return isinstance(value, float)
