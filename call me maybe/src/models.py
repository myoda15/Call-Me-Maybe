"""Pydantic models for the two input files and the output file."""

from typing import Any, Dict, List, Literal

from pydantic import BaseModel


class Parameter(BaseModel):
    """One function parameter; `enum` lists its allowed values, if any."""

    type: Literal["number", "integer", "string", "boolean"]
    enum: List[Any] = []


class Function(BaseModel):
    """One function the model can call."""

    name: str
    description: str = ""
    parameters: Dict[str, Parameter] = {}


class Prompt(BaseModel):
    """One request written in natural language."""

    prompt: str


class FunctionCall(BaseModel):
    """One entry of the output file."""

    prompt: str
    name: str
    parameters: Dict[str, Any]
