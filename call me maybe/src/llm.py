"""The only module that talks to ``llm_sdk``.

Only public methods of ``Small_LLM_Model`` are used:
``encode``, ``get_logits_from_input_ids`` and ``get_path_to_vocab_file``.
"""

from pathlib import Path
from typing import Any, List

import numpy as np
from pydantic import BaseModel, PrivateAttr


class LLM(BaseModel):
    """Loads the model (when created) and gives next-token logits.

    Attributes:
        model_name: Hugging Face name of the model.
    """

    model_name: str = "Qwen/Qwen3-0.6B"
    _sdk: Any = PrivateAttr(default=None)

    def model_post_init(self, context: Any) -> None:
        """Load the model right after the object is created.

        Raises:
            RuntimeError: if llm_sdk is missing or the model cannot load.
        """
        try:
            from llm_sdk import Small_LLM_Model
        except ImportError as exc:
            raise RuntimeError(
                f"cannot import llm_sdk (did you run 'uv sync'?): {exc}"
            ) from None
        try:
            self._sdk = Small_LLM_Model(self.model_name)
        except Exception as exc:
            raise RuntimeError(
                f"cannot load the model {self.model_name!r}: {exc}"
            ) from None

    def encode(self, text: str) -> List[int]:
        """Return the token ids of *text*."""
        return [int(i) for i in self._sdk.encode(text)[0].tolist()]

    def logits(self, input_ids: List[int]) -> np.ndarray:
        """Return the model's score for every possible next token."""
        scores = self._sdk.get_logits_from_input_ids(input_ids)
        return np.asarray(scores, dtype=np.float32)

    def vocab_path(self) -> Path:
        """Return the path of the model's ``vocab.json``."""
        return Path(self._sdk.get_path_to_vocab_file())
