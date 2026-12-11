"""The vocabulary: which bytes each token id stands for.

The model gives one logit per token id, but to know whether a token keeps
the JSON valid we must know its text. ``vocab.json`` maps each token to
its id, written in the "byte-level" alphabet used by GPT-2 style models
(a space is written ``Ġ``, a newline ``Ċ``...). This module undoes that
alphabet to get the real bytes of every token.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel


def bytes_to_unicode() -> Dict[int, str]:
    """Return the GPT-2 table: byte value -> character used in vocab.json.

    Printable bytes keep their own character; the others (space, control
    characters...) are moved to characters from 256 upwards, which is why
    a space (byte 32) appears as ``Ġ`` (chr(256 + 32)).
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    table: Dict[int, str] = {byte: chr(byte) for byte in printable}
    extra = 0
    for byte in range(256):
        if byte not in table:
            table[byte] = chr(256 + extra)
            extra += 1
    return table


class Vocabulary(BaseModel):
    """Bytes of every token, plus the lookups the decoder needs.

    Attributes:
        token_bytes: ``token_bytes[id]`` is the bytes of token *id*
            (``None`` for ids that are not real text tokens).
        ids_by_bytes: The reverse table, bytes -> token id.
        max_token_len: Length in bytes of the longest token.
    """

    token_bytes: List[Optional[bytes]]
    ids_by_bytes: Dict[bytes, int]
    max_token_len: int

    @classmethod
    def from_file(cls, path: Path) -> "Vocabulary":
        """Build the vocabulary from a ``vocab.json`` file.

        Raises:
            ValueError: if the file cannot be read or has a wrong format.
        """
        try:
            with open(path, "r", encoding="utf-8") as handle:
                entries = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot read vocabulary {path}: {exc}") from None
        if not isinstance(entries, dict) or not entries:
            raise ValueError(f"vocabulary {path} is not a token->id object")
        return cls.from_tokens(entries)

    @classmethod
    def from_tokens(cls, entries: Dict[str, int]) -> "Vocabulary":
        """Build the vocabulary from a ``{token text: id}`` dictionary."""
        to_byte = {char: byte for byte, char in bytes_to_unicode().items()}
        size = max(entries.values()) + 1
        token_bytes: List[Optional[bytes]] = [None] * size
        ids_by_bytes: Dict[bytes, int] = {}
        for text, token_id in entries.items():
            if not all(char in to_byte for char in text):
                continue  # not written in the byte alphabet: never generated
            raw = bytes(to_byte[char] for char in text)
            token_bytes[token_id] = raw
            ids_by_bytes.setdefault(raw, token_id)
        return cls(
            token_bytes=token_bytes,
            ids_by_bytes=ids_by_bytes,
            max_token_len=max(len(raw) for raw in ids_by_bytes),
        )

    @property
    def size(self) -> int:
        """Number of token ids."""
        return len(self.token_bytes)

    def text_of(self, token_id: int) -> bytes:
        """Return the bytes of *token_id* (empty for special tokens)."""
        return self.token_bytes[token_id] or b""

    def prefix_mask(self, *targets: bytes) -> np.ndarray:
        """Return a mask of the tokens that are a prefix of a target.

        Example: for target ``b'"}}'`` the tokens ``"``, ``"}`` and
        ``"}}`` are allowed. A token can never go past the target.
        """
        mask = np.zeros(self.size, dtype=bool)
        for target in targets:
            for length in range(1, min(len(target), self.max_token_len) + 1):
                token_id = self.ids_by_bytes.get(target[:length])
                if token_id is not None:
                    mask[token_id] = True
        return mask

    def tokenize(self, data: bytes) -> List[int]:
        """Split *data* into tokens, always taking the longest one.

        Used for the fixed text we write ourselves (``{"name": `` ...),
        which never goes through the model.

        Raises:
            ValueError: if some bytes match no token (cannot happen with a
                byte-level vocabulary, which has all 256 single bytes).
        """
        ids: List[int] = []
        while data:
            longest = min(len(data), self.max_token_len)
            for length in range(longest, 0, -1):
                token_id = self.ids_by_bytes.get(data[:length])
                if token_id is not None:
                    ids.append(token_id)
                    data = data[length:]
                    break
            else:
                raise ValueError(f"cannot tokenize {data!r}")
        return ids
