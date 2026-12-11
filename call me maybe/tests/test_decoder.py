"""Tests for the constrained decoder, with a fake LLM."""

import json
from typing import List

import pytest

from src.models import FunctionCall, FunctionDefinition

from .helpers import functions_json, make_decoder, tiny_vocab


def catalogue() -> List[FunctionDefinition]:
    """Return the test functions as pydantic models."""
    return [FunctionDefinition.model_validate(f) for f in functions_json()]


def test_vocabulary_tokens() -> None:
    """Fixed text uses the longest tokens; prefix_mask stays in target."""
    vocab = tiny_vocab()
    assert vocab.tokenize(b'{"name": "fn') == [
        vocab.ids_by_bytes[b'{"'],
        vocab.ids_by_bytes[b"name"],
        vocab.ids_by_bytes[b'":'],
        vocab.ids_by_bytes[b' "'],
        vocab.ids_by_bytes[b"fn"],
    ]
    mask = vocab.prefix_mask(b'"}}')
    allowed = {vocab.text_of(i) for i in range(vocab.size) if mask[i]}
    assert allowed == {b'"', b'"}', b'"}}'}


@pytest.mark.parametrize(
    "wanted",
    [
        '{"name": "fn_add_numbers", "parameters": {"a": 12, "b": -3.5}}',
        '{"name": "fn_greet", "parameters": {"name": "hello world"}}',
        '{"name": "fn_greet", "parameters": {"name": ""}}',
        '{"name": "fn_greet", "parameters": {"name": "a \\"quote\\"\\n"}}',
        '{"name": "fn_greet", "parameters": {"name": "/home/user"}}',
        '{"name": "fn_greet", "parameters": {"name": "[aeiou]"}}',
        '{"name": "fn_add_numbers", "parameters": {"a": -7, "b": 0.5}}',
        '{"name": "fn_set", "parameters": '
        '{"count": 3, "enabled": false, "mode": "safe"}}',
        '{"name": "fn_ping", "parameters": {}}',
    ],
)
def test_writes_what_the_llm_wants(wanted: str) -> None:
    """When the wanted text is valid, it is written exactly."""
    decoder = make_decoder(wanted=wanted.encode())
    gen = decoder.generate("prompt", catalogue())
    assert gen.output() == wanted


def test_wrong_type_is_impossible() -> None:
    """The fake LLM wants a string where a number is required."""
    wanted = b'{"name": "fn_add_numbers", "parameters": {"a": "two", "b": 1}}'
    gen = make_decoder(wanted=wanted).generate("prompt", catalogue())
    call = FunctionCall.from_generated("p", gen.output(), catalogue())
    assert call.name == "fn_add_numbers"
    assert isinstance(call.parameters["a"], float)
    assert isinstance(call.parameters["b"], float)


@pytest.mark.parametrize("seed", range(40))
def test_random_llm_always_gives_valid_calls(seed: int) -> None:
    """Whatever the logits are, the output is a valid call."""
    decoder = make_decoder(seed=seed, max_tokens=8)
    gen = decoder.generate("prompt", catalogue())
    data = json.loads(gen.output())
    assert set(data) == {"name", "parameters"}
    call = FunctionCall.from_generated("p", gen.output(), catalogue())
    function = next(f for f in catalogue() if f.name == call.name)
    assert set(call.parameters) == set(function.parameters)


def test_number_becomes_float() -> None:
    """A ``number`` written as 2 is stored as 2.0."""
    wanted = b'{"name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}}'
    gen = make_decoder(wanted=wanted).generate("prompt", catalogue())
    call = FunctionCall.from_generated("p", gen.output(), catalogue())
    assert call.parameters == {"a": 2.0, "b": 3.0}
    assert isinstance(call.parameters["a"], float)
