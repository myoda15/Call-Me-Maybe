"""Small automata (DFA) that say which bytes a JSON value may contain.

A DFA reads a value one byte at a time. It is always in a *state* (an
int); each byte moves it to a new state, or to ``DEAD`` if the byte is
not allowed there. Some states are *accepting*: the value may end there.

Example with the number DFA, reading `` -1.5`` (with its leading space)::

    0 --' '--> 1 --'-'--> 2 --'1'--> 4 --'.'--> 5 --'5'--> 6 (accepting)

Why does a value start with a space? After ``"a":`` the JSON has a space
and then the value. The tokenizer glues that space to the first symbol of
the value: `` -`` or `` "/`` are single tokens. If we wrote the space
ourselves, the model would have to continue after a lonely space token,
something it almost never saw in training, and it would drop the ``-`` of
``-7`` or the ``/`` of ``/home``. So the model writes the space itself.

:class:`TokenMasks` then lifts a DFA from bytes to whole tokens: for a
given state, it tests every token of the vocabulary once and remembers
which ones are allowed (a boolean numpy mask).
"""

from typing import Dict, Optional, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, PrivateAttr

from .vocabulary import Vocabulary

#: The state reached after a forbidden byte.
DEAD = -1


class ByteDFA(BaseModel):
    """Base class: an automaton over bytes.

    Attributes:
        name: Unique name, used as a cache key.
        start: The state before any byte is read.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    start: int = 0

    def step(self, state: int, byte: int) -> int:
        """Return the state after reading *byte* in *state* (or DEAD)."""
        raise NotImplementedError

    def accepting(self, state: int) -> bool:
        """Return True if the value may end in *state*."""
        raise NotImplementedError

    def run(self, state: int, data: bytes) -> int:
        """Read every byte of *data* starting from *state*."""
        for byte in data:
            state = self.step(state, byte)
            if state == DEAD:
                break
        return state


# The JSON number grammar (with its leading space) as a transition table.
# A leading 0 cannot be followed by digits ("01" is not JSON).
NUMBER_TABLE: Dict[int, Dict[str, int]] = {
    0: {" ": 1},                               # before the space
    1: {"-": 2, "0": 3, "1-9": 4},             # start of the number
    2: {"0": 3, "1-9": 4},                     # after '-'
    3: {".": 5, "e": 7},                       # after a leading '0'
    4: {"0": 4, "1-9": 4, ".": 5, "e": 7},     # integer digits
    5: {"0": 6, "1-9": 6},                     # after '.'
    6: {"0": 6, "1-9": 6, "e": 7},             # decimals
    7: {"+": 8, "-": 8, "0": 9, "1-9": 9},     # after 'e'
    8: {"0": 9, "1-9": 9},                     # after the exponent sign
    9: {"0": 9, "1-9": 9},                     # exponent digits
}
NUMBER_ACCEPTING = {3, 4, 6, 9}


def _byte_kind(byte: int) -> str:
    """Group a byte into the columns of NUMBER_TABLE."""
    char = chr(byte)
    if char in "123456789":
        return "1-9"
    if char in "eE":
        return "e"
    return char  # " ", "0", "-", "+", "." or anything else (not in table)


class NumberDFA(ByteDFA):
    """JSON numbers: ``42``, ``-3.5``, ``1e10``...

    Attributes:
        integer: If True, no '.' and no exponent (type ``integer``).
    """

    name: str = "number"
    integer: bool = False

    def step(self, state: int, byte: int) -> int:
        """Look up the next state in NUMBER_TABLE (DEAD if missing)."""
        kind = _byte_kind(byte)
        if self.integer and kind in (".", "e"):
            return DEAD
        return NUMBER_TABLE.get(state, {}).get(kind, DEAD)

    def accepting(self, state: int) -> bool:
        """Return True if a complete number has been read."""
        return state in NUMBER_ACCEPTING


class StringDFA(ByteDFA):
    """A JSON string with its leading space, but without the closing quote.

    States: 0 before the space, 1 before the opening quote, 2 inside the
    text, 3 just after a backslash. Inside the text, a ``"`` would end the
    string and control characters must be escaped, so both are forbidden.
    The closing quote is handled by the decoder.
    """

    name: str = "string"

    def step(self, state: int, byte: int) -> int:
        """Return the state after reading *byte* (see the class docstring)."""
        if state == 0:
            return 1 if byte == ord(" ") else DEAD
        if state == 1:
            return 2 if byte == ord('"') else DEAD
        if state == 2:
            if byte == ord('"') or byte < 0x20:
                return DEAD
            return 3 if byte == ord("\\") else 2
        if state == 3 and chr(byte) in '"\\/bfnrt':
            return 2  # a valid escape: \" \\ \/ \b \f \n \r \t
        return DEAD

    def accepting(self, state: int) -> bool:
        """Return True inside the text: the string may be closed there."""
        return state == 2


NUMBER = NumberDFA()
INTEGER = NumberDFA(name="integer", integer=True)
STRING = StringDFA()


class TokenMasks(BaseModel):
    """Masks of the tokens allowed while the model writes a value.

    Testing the 150k tokens takes a fraction of a second, so each mask is
    computed the first time it is needed and then kept in a cache.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vocab: Vocabulary
    _continue: Dict[Tuple[str, int], np.ndarray] = PrivateAttr(
        default_factory=dict
    )
    _end: Dict[Tuple[str, int, bytes], np.ndarray] = PrivateAttr(
        default_factory=dict
    )

    def continuing(self, dfa: ByteDFA, state: int) -> np.ndarray:
        """Return the mask of tokens that continue the value.

        Example: inside a string, ``hello`` or `` world`` (but not ``"``).
        """
        key = (dfa.name, state)
        if key not in self._continue:
            mask = np.zeros(self.vocab.size, dtype=bool)
            for token_id, raw in enumerate(self.vocab.token_bytes):
                if raw and dfa.run(state, raw) != DEAD:
                    mask[token_id] = True
            self._continue[key] = mask
        return self._continue[key]

    def ending(self, dfa: ByteDFA, state: int, closing: bytes) -> np.ndarray:
        """Return the mask of tokens that end the value and start *closing*.

        Such a token is "end of the value" + "beginning of *closing*",
        e.g. ``"``, ``",`` or ``]",`` at the end of the regex ``[aeiou]``.
        The tokenizer glues these together, so the model expects them.
        """
        key = (dfa.name, state, closing)
        if key not in self._end:
            mask = np.zeros(self.vocab.size, dtype=bool)
            for token_id, raw in enumerate(self.vocab.token_bytes):
                if raw and closing[0] in raw:
                    if split(dfa, state, raw, closing) is not None:
                        mask[token_id] = True
            self._end[key] = mask
        return self._end[key]


def split(
    dfa: ByteDFA, state: int, token: bytes, closing: bytes
) -> Optional[int]:
    """Return where *closing* starts inside *token*, or None.

    ``token[:k]`` must complete the value (accepting state) and
    ``token[k:]`` must be the beginning of *closing*.
    Example: ``split(STRING, 2, b']",', b'", "b":')`` returns 1.
    """
    for k in range(len(token)):
        if token[k] == closing[0] and closing.startswith(token[k:]):
            if dfa.accepting(dfa.run(state, token[:k])):
                return k
    return None
