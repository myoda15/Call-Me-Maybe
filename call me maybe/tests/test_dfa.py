"""Tests for the byte automata."""

import pytest

from src.dfa import DEAD, INTEGER, NUMBER, STRING, ByteDFA, split


def accepts(dfa: ByteDFA, text: str) -> bool:
    """Return True if *dfa* accepts *text* (after its leading space)."""
    prefix = ' "' if dfa is STRING else " "
    state = dfa.run(dfa.start, (prefix + text).encode())
    return state != DEAD and dfa.accepting(state)


def test_value_starts_with_a_space() -> None:
    """Values start with the space written by the model."""
    assert NUMBER.run(NUMBER.start, b"5") == DEAD
    assert NUMBER.run(NUMBER.start, b" -") != DEAD
    assert STRING.run(STRING.start, b'"/') == DEAD
    assert STRING.run(STRING.start, b' "/') != DEAD


@pytest.mark.parametrize(
    "text", ["0", "7", "42", "-3", "3.14", "-0.5", "1e10", "2E-3", "1.5e+2"]
)
def test_number_accepts(text: str) -> None:
    """Valid JSON numbers are accepted."""
    assert accepts(NUMBER, text)


@pytest.mark.parametrize(
    "text", ["", "-", "01", "1.", ".5", "1e", "1e+", "+1", "1,5", "abc"]
)
def test_number_rejects(text: str) -> None:
    """Invalid JSON numbers are rejected."""
    assert not accepts(NUMBER, text)


def test_integer_has_no_fraction() -> None:
    """Integers accept a sign but no '.' and no exponent."""
    assert accepts(INTEGER, "-12")
    assert not accepts(INTEGER, "1.5")
    assert not accepts(INTEGER, "1e3")


@pytest.mark.parametrize(
    "text", ["", "hello", "a b", 'say \\"hi\\"', "C:\\\\dir", "é ü 😀"]
)
def test_string_accepts(text: str) -> None:
    """Valid string contents are accepted."""
    assert accepts(STRING, text)


@pytest.mark.parametrize("text", ['a"b', "a\\", "bad \\x escape", "a\nb"])
def test_string_rejects(text: str) -> None:
    """Raw quotes, bad escapes and control characters are rejected."""
    assert not accepts(STRING, text)


def test_split_finds_where_the_closing_starts() -> None:
    """split() finds where the closing text starts inside a token."""
    closing = b'", "b":'
    assert split(STRING, 2, b']",', closing) == 1
    assert split(STRING, 2, b'"', closing) == 0
    assert split(STRING, 2, b"hello", closing) is None
    assert split(STRING, 3, b'"', closing) is None  # \" is text, not the end
    assert split(NUMBER, 4, b",", b', "b":') == 0
    assert split(NUMBER, 2, b",", b', "b":') is None  # "-" is not a number
