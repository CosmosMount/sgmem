"""Content-only BM25 with stable source-order ties."""
from typing import Any
import numpy as np
from groupmem.text import _content, _tokenize

class BM25Retriever:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        from rank_bm25 import BM25Okapi

        self.messages = messages
        self.index = BM25Okapi([_tokenize(_content(message)) for message in messages])

    def rank_content(self, query: str, top_k: int) -> tuple[np.ndarray, list[int]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        tokens = _tokenize(query)
        if not tokens:
            return np.array([]), []
        scores = self.index.get_scores(tokens)
        # Python's stable sort preserves upstream message order when scores tie.
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return scores, order

    def retrieve(self, query: str, top_k: int, *, asking_user_id=None) -> list[dict[str, Any]]:
        query = f"{asking_user_id} {query}" if asking_user_id else query
        scores, order = self.rank_content(query, top_k)
        return [{"message": self.messages[i], "score": float(scores[i])} for i in order]

