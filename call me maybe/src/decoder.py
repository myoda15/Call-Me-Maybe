"""Constrained decoding: the LLM writes a function call that is always
valid JSON and always matches the function definitions.

Every call has the same shape. For ``fn_add_numbers(a, b)``::

    {"name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}}

Most of it is fixed text that we write ourselves, without running the
model. The LLM only decides the parts that are not known in advance: the
function name and the argument values. For those, it runs once per
token, and every token that would break the JSON or the schema gets a
score of -inf, so it can never be chosen::

    logits -> -inf on forbidden tokens -> argmax -> next token

Three building blocks do all the work:

* ``_write``  -- fixed text, written without the model;
* ``_choose`` -- the LLM picks one option from a closed list
  (function name, ``true``/``false``, enum values);
* ``_free``   -- the LLM writes a number or a string, guided by a DFA.
"""

import json
from typing import Any, List

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .dfa import INTEGER, NUMBER, STRING, ByteDFA, TokenMasks, split
from .llm import LLM
from .models import FunctionDefinition, ParameterSpec
from .vocabulary import Vocabulary


class Stats(BaseModel):
    """Token counters for one generation."""

    llm_tokens: int = 0  # tokens chosen by the model (one forward each)
    fixed_tokens: int = 0  # tokens we wrote ourselves (no forward pass)


class Generation(BaseModel):
    """One function call being written.

    Attributes:
        ids: Token ids of the prompt followed by the output so far
            (this is what the model reads at each step).
        text: Bytes of the output so far.
        stats: Token counters.
    """

    ids: List[int]
    text: bytes = b""
    stats: Stats = Field(default_factory=Stats)

    def output(self) -> str:
        """Return the output as a string."""
        return self.text.decode("utf-8", errors="replace")


class ConstrainedDecoder(BaseModel):
    """Writes function calls with the LLM, token by token, under rules.

    Attributes:
        llm: The model.
        vocab: Bytes of every token.
        masks: Cache of DFA masks.
        max_tokens: Maximum tokens for one free value (number or string).
            After that, the value can only be closed, so a run always
            ends, with valid JSON.
        verbose: Print every step (visualization of the generation).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: LLM
    vocab: Vocabulary
    masks: TokenMasks
    max_tokens: int = 100
    verbose: bool = False

    @classmethod
    def create(
        cls, llm: LLM, max_tokens: int = 100, verbose: bool = False
    ) -> "ConstrainedDecoder":
        """Build a decoder, reading the vocabulary of *llm*."""
        vocab = Vocabulary.from_file(llm.vocab_path())
        return cls(
            llm=llm,
            vocab=vocab,
            masks=TokenMasks(vocab=vocab),
            max_tokens=max_tokens,
            verbose=verbose,
        )

    # -- the shape of a function call ------------------------------------

    def generate(
        self, prompt: str, functions: List[FunctionDefinition]
    ) -> Generation:
        """Write the function call answering *prompt*."""
        gen = Generation(ids=self.llm.encode(prompt))

        # 1. The function name. Each option is the text from the name up
        #    to the first argument value, for example:
        #    fn_add_numbers", "parameters": {"a":
        self._write(gen, b'{"name": "')
        options = [
            _json(f.name)[1:] + b', "parameters": {' + _glue(f)[0]
            for f in functions
        ]
        function = functions[self._choose(gen, options)]

        # 2. The arguments, in the order of the definition. Each value is
        #    followed by the next piece of glue (', "b":' or '}}').
        glue = _glue(function)
        for index, spec in enumerate(function.parameters.values()):
            self._value(gen, spec, after=glue[index + 1])
        return gen

    def _value(
        self, gen: Generation, spec: ParameterSpec, after: bytes
    ) -> None:
        """Let the LLM write one value (with its leading space), then *after*.

        The leading space belongs to the value: see the docstring of dfa.py.
        """
        if spec.enum is not None:
            options = [b" " + _json(value) + after for value in spec.enum]
            self._choose(gen, options)
        elif spec.type == "boolean":
            self._choose(gen, [b" true" + after, b" false" + after])
        elif spec.type == "string":
            self._free(gen, STRING, b'"' + after)
        elif spec.type == "integer":
            self._free(gen, INTEGER, after)
        else:
            self._free(gen, NUMBER, after)

    # -- the three building blocks ---------------------------------------

    def _write(self, gen: Generation, data: bytes) -> None:
        """Append fixed text to the output, without running the LLM."""
        if not data:
            return
        ids = self.vocab.tokenize(data)
        gen.ids.extend(ids)
        gen.text += data
        gen.stats.fixed_tokens += len(ids)
        self._trace("fixed", data)

    def _choose(self, gen: Generation, options: List[bytes]) -> int:
        """Let the LLM pick one of *options*; return the index picked.

        While several options are still possible, the LLM picks the next
        token among the beginnings of those options. As soon as a single
        option is left, its end is written without running the LLM.
        """
        done = b""
        while True:
            live = [i for i, opt in enumerate(options) if opt.startswith(done)]
            if len(live) == 1:
                self._write(gen, options[live[0]][len(done):])
                return live[0]
            rests = [options[i][len(done):] for i in live]
            done += self._pick(gen, self.vocab.prefix_mask(*rests))

    def _free(self, gen: Generation, dfa: ByteDFA, closing: bytes) -> None:
        """Let the LLM write a value accepted by *dfa*, then *closing*.

        At each step the LLM may pick:
        * a token that continues the value (the DFA accepts it), or
        * a token that ends the value and starts *closing*: ``"``, ``",``
          or even ``]",`` at the end of the regex ``[aeiou]``.
        After max_tokens tokens only ending tokens are allowed (if there
        are some), so the value always ends.
        """
        state = dfa.start
        count = 0
        while True:
            allowed = self.masks.ending(dfa, state, closing)
            if count < self.max_tokens or not allowed.any():
                allowed = allowed | self.masks.continuing(dfa, state)
            token = self._pick(gen, allowed)
            count += 1
            end = split(dfa, state, token, closing)
            if end is not None:  # the value is finished inside this token
                self._write(gen, closing[len(token) - end:])
                return
            state = dfa.run(state, token)

    def _pick(self, gen: Generation, allowed: np.ndarray) -> bytes:
        """Run the LLM once and append the best *allowed* token.

        This is the constrained decoding step: forbidden tokens get -inf,
        so argmax can only return an allowed token.

        Raises:
            RuntimeError: if no token at all is allowed (never expected).
        """
        logits = self.llm.logits(gen.ids)
        size = min(len(logits), allowed.size)
        allowed = allowed[:size]
        if not allowed.any():
            raise RuntimeError(f"no token is allowed after {gen.text!r}")
        scores = np.where(allowed, logits[:size], -np.inf)
        token_id = int(np.argmax(scores))
        token = self.vocab.text_of(token_id)
        gen.ids.append(token_id)
        gen.text += token
        gen.stats.llm_tokens += 1
        self._trace("LLM", token, int(allowed.sum()))
        return token

    def _trace(self, who: str, data: bytes, allowed: int = 0) -> None:
        """In verbose mode, print one step of the generation."""
        if not self.verbose:
            return
        text = data.decode("utf-8", errors="replace")
        extra = f"   ({allowed} tokens allowed)" if allowed else ""
        print(f"      {who:<5} {text!r}{extra}")


def _json(value: Any) -> bytes:
    """Return *value* written as JSON, e.g. ``'hi'`` -> ``b'"hi"'``."""
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def _glue(function: FunctionDefinition) -> List[bytes]:
    """Return the fixed text between the argument values of *function*.

    ``glue[i]`` is written right before value *i*; the last item closes
    the call. For ``fn_add_numbers(a: number, b: number)``::

        ['"a":', ', "b":', '}}']

    The space after each ``:`` is written by the model, with the value.
    """
    glue: List[bytes] = []
    for index, name in enumerate(function.parameters):
        separator = b", " if index > 0 else b""
        glue.append(separator + _json(name) + b":")
    return glue + [b"}}"]
