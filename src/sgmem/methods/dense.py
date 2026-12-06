"""Normalized E5 message retrieval."""

from typing import Any

import numpy as np

from sgmem.core.embeddings import E5Embedder
from sgmem.core.text import content_text


class DenseRetriever:
    def __init__(
        self,
        messages: list[dict[str, Any]],
        model_name: str,
        device: str | None,
        batch_size: int,
        revision: str | None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.messages = messages
        self.model = SentenceTransformer(model_name, device=device, revision=revision)
        self.batch_size = batch_size
        self.embedder = E5Embedder(self.model, batch_size)
        self.vectors = self.embedder.passages(content_text(message) for message in messages)

    def retrieve(self, query: str, top_k: int, *, asking_user_id=None) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_vector = self.embedder.query(query, asking_user_id)
        scores = self.vectors @ query_vector
        # kind="stable" 保证精确同分沿用输入顺序。例如 [0.4, 0.7, 0.7] 得到 [1, 2, 0]。
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [{"message": self.messages[int(i)], "score": float(scores[i])} for i in order]
