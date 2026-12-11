"""Test helpers: a tiny vocabulary and a fake LLM (no real model)."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import PrivateAttr

from src.decoder import ConstrainedDecoder
from src.dfa import TokenMasks
from src.llm import LLM
from src.vocabulary import Vocabulary, bytes_to_unicode

#: Multi-byte tokens added on top of the 256 single bytes.
EXTRA_TOKENS = [
    b'{"', b"name", b'":', b' "', b"fn", b"_add", b"_numbers", b"_greet",
    b'",', b'"}}', b'"}', b"}}", b"hello", b" world", b"12", b"3.5",
    b"true", b"false", b", ", b"\\n", b" -", b' "/', b" true", b" false",
    b']",', b'"[', b' "[', b"aeiou",
]


def tiny_vocab() -> Vocabulary:
    """Return a vocabulary with every single byte plus EXTRA_TOKENS."""
    table = bytes_to_unicode()
    tokens = [bytes([b]) for b in range(256)] + EXTRA_TOKENS
    entries = {
        "".join(table[byte] for byte in raw): token_id
        for token_id, raw in enumerate(tokens)
    }
    return Vocabulary.from_tokens(entries)


class FakeLLM(LLM):
    """An LLM that does not load anything.

    With *wanted*, it prefers the longest token that continues *wanted*
    (so it "wants" to write that text). Without it, logits are random.
    """

    wanted: Optional[bytes] = None
    seed: int = 0
    vocab: Any = None
    prompt_len: int = 0
    _rng: Any = PrivateAttr(default=None)

    def model_post_init(self, context: Any) -> None:
        """Do not load a real model."""
        self._rng = np.random.default_rng(self.seed)

    def encode(self, text: str) -> List[int]:
        """Pretend the prompt is 3 tokens long."""
        self.prompt_len = 3
        return [0, 1, 2]

    def logits(self, input_ids: List[int]) -> np.ndarray:
        """Return random scores, or scores that favour *wanted*."""
        size = self.vocab.size
        if self.wanted is None:
            return np.asarray(self._rng.normal(size=size), dtype=np.float32)
        done = b"".join(
            self.vocab.text_of(i) for i in input_ids[self.prompt_len:]
        )
        rest = self.wanted[len(done):]
        scores = np.full(size, -100.0, dtype=np.float32)
        for token_id in range(size):
            raw = self.vocab.text_of(token_id)
            if raw and rest.startswith(raw):
                scores[token_id] = len(raw)
        return scores

    def vocab_path(self) -> Path:
        """Not used by the tests."""
        return Path("unused")


def make_decoder(
    wanted: Optional[bytes] = None, seed: int = 0, max_tokens: int = 20
) -> ConstrainedDecoder:
    """Return a decoder using the tiny vocabulary and a fake LLM."""
    vocab = tiny_vocab()
    llm = FakeLLM(wanted=wanted, seed=seed, vocab=vocab)
    return ConstrainedDecoder(
        llm=llm, vocab=vocab, masks=TokenMasks(vocab=vocab),
        max_tokens=max_tokens,
    )


def functions_json() -> List[Dict[str, Any]]:
    """Return a small function catalogue covering every type."""
    return [
        {
            "name": "fn_add_numbers",
            "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
        },
        {"name": "fn_greet", "parameters": {"name": {"type": "string"}}},
        {
            "name": "fn_set",
            "parameters": {
                "count": {"type": "integer"},
                "enabled": {"type": "boolean"},
                "mode": {"type": "string", "enum": ["fast", "safe"]},
            },
        },
        {"name": "fn_ping", "parameters": {}},
    ]
