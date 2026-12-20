"""Constrained decoding: the model can only write a valid function call.

The call always looks like this:

    {"name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}}

`write` adds the parts we already know. The model only writes the parts
we do not know: `choose` picks from a list (function name, true/false,
enum) and `write_value` writes a number or a string. Both use
`next_token`, where the tokens that break the JSON get a score of -inf.
"""

import json
import sys
from typing import Callable, List

import numpy as np
from pydantic import BaseModel

from .llm import LLM
from .models import Function, FunctionCall
from .prompt import build_prompt

MAX_TOKENS = 100  # longest number or string the model can write

# An unfinished value is valid if one of these endings completes it:
# '12' + '', '-' + '0', ' "hel' + '"', ' ' + '""', ' "a\' + 'n"'
ENDINGS = ["", "0", '"', '""', 'n"']


def is_value(text: str, kind: str) -> bool:
    """Is `text` one space followed by a complete JSON value of this type?"""
    if text != " " + text.strip():
        return False
    try:
        value = json.loads(text)
    except ValueError:
        return False
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return type(value) is int
    # Comparing with the biggest float refuses Infinity and NaN.
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def is_started(text: str, kind: str) -> bool:
    """Is `text` the beginning of a value of this type?"""
    return any(is_value(text + ending, kind) for ending in ENDINGS)


def is_finished(text: str, kind: str, closing: str) -> bool:
    """Is `text` a complete value followed by `closing`?"""
    return text.endswith(closing) and is_value(text[:-len(closing)], kind)


class Decoder(BaseModel):
    """Writes one function call.

    Attributes:
        llm: The model.
        ids: Everything the model reads: the prompt, then the answer.
        answer: The JSON written so far.
        verbose: Print every step.
    """

    llm: LLM
    ids: List[int]
    answer: bytes = b""
    verbose: bool = False

    def write(self, text: str) -> None:
        """Add a text we already know, without asking the model."""
        self.ids += self.llm.encode(text)
        self.answer += text.encode()
        if self.verbose:
            print(f"    fixed {text!r}")

    def next_token(self, start: int, is_valid: Callable[[str], bool]) -> str:
        """Add the best token that keeps `answer[start:]` valid.

        This is the constrained decoding: take the token with the highest
        score; if it is not valid, its score becomes -inf and we try again.
        Returns the new `answer[start:]`.
        """
        logits = self.llm.logits(self.ids)
        refused = []
        while True:
            best = int(np.argmax(logits))
            if logits[best] == -np.inf:
                raise RuntimeError("no valid token")
            token = self.llm.tokens.get(best, b"")
            text = (self.answer[start:] + token).decode(errors="replace")
            if token and is_valid(text):
                break
            logits[best] = -np.inf
            refused.append(token)
        self.ids.append(best)
        self.answer += token
        if self.verbose:
            print(f"    LLM   {token.decode(errors='replace')!r}"
                  f" ({len(refused)} refused: {refused[:3]})")
        return text

    def choose(self, options: List[str]) -> str:
        """Let the model write one of the options, and return it."""
        start = len(self.answer)
        text = ""
        while len(options) > 1:
            text = self.next_token(
                start, lambda new: any(o.startswith(new) for o in options)
            )
            options = [o for o in options if o.startswith(text)]
        self.write(options[0][len(text):])  # only one left: finish it
        return options[0]

    def write_value(self, kind: str, closing: str) -> None:
        """Let the model write a number or a string, then `closing`."""
        start = len(self.answer)
        text = ""
        for _ in range(MAX_TOKENS):
            text = self.next_token(
                start, lambda new: is_started(new, kind)
                or is_finished(new, kind, closing)
            )
            if is_finished(text, kind, closing):
                return
        # Too long: we finish it ourselves, so the JSON is always complete.
        ending = next(e for e in ENDINGS if is_value(text + e, kind))
        self.write(ending + closing)


def generate(
    llm: LLM, functions: List[Function], request: str, verbose: bool = False
) -> FunctionCall:
    """Translate one request into a function call."""
    ids = llm.encode(build_prompt(functions, request))
    decoder = Decoder(llm=llm, ids=ids, verbose=verbose)

    decoder.write('{"name": "')
    options = {json.dumps(f.name)[1:] + ', "parameters": {': f
               for f in functions}
    function = options[decoder.choose(list(options))]

    last = len(function.parameters) - 1
    for i, (name, param) in enumerate(function.parameters.items()):
        decoder.write(("" if i == 0 else " ") + json.dumps(name) + ":")
        closing = "}}" if i == last else ","
        if param.enum:
            values = {f" {json.dumps(v)}{closing}" for v in param.enum}
            decoder.choose(list(values))
        elif param.type == "boolean":
            decoder.choose([f" true{closing}", f" false{closing}"])
        else:
            decoder.write_value(param.type, closing)
    if not function.parameters:
        decoder.write("}}")

    call = json.loads(decoder.answer.decode(errors="replace"))
    for name, param in function.parameters.items():
        if param.type == "number":  # 2 -> 2.0
            call["parameters"][name] = float(call["parameters"][name])
    return FunctionCall(prompt=request, **call)
