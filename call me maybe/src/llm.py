"""The model: the only file that uses llm_sdk (public methods only)."""

import json
from typing import Any, Dict, List

import numpy as np
from llm_sdk import Small_LLM_Model
from pydantic import BaseModel


class LLM(BaseModel):
    """The loaded model and the text of each of its tokens."""

    sdk: Any
    tokens: Dict[int, bytes]

    def encode(self, text: str) -> List[int]:
        """Turn a text into a list of token ids."""
        ids: List[int] = self.sdk.encode(text)[0].tolist()
        return ids

    def logits(self, ids: List[int]) -> np.ndarray:
        """Return the score of every token to be the next one."""
        return np.array(self.sdk.get_logits_from_input_ids(ids))


def load_llm(name: str) -> LLM:
    """Load the model and its vocabulary."""
    sdk = Small_LLM_Model(name)
    return LLM(sdk=sdk, tokens=read_vocab(sdk.get_path_to_vocab_file()))


def read_vocab(path: str) -> Dict[int, bytes]:
    """Read vocab.json and return the real bytes of each token id.

    vocab.json cannot store every byte as it is, so the "invisible" ones
    are written with another character: a space is "Ġ", a newline is "Ċ".
    `real` is the table that gives back the real byte of each character.
    """
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    hidden = [byte for byte in range(256) if byte not in visible]
    real = {chr(byte): byte for byte in visible}
    real.update({chr(256 + i): byte for i, byte in enumerate(hidden)})
    with open(path, encoding="utf-8") as file:
        vocab = json.load(file)
    return {
        token_id: bytes(real[char] for char in token)
        for token, token_id in vocab.items()
    }
