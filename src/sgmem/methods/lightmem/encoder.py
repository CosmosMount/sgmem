"""Encode LightMem passages and turns with the frozen E5 profile."""

from __future__ import annotations

from collections import Counter
from threading import Lock

import numpy as np

from sgmem.core.embeddings import PASSAGE_PREFIX, QUERY_PREFIX, split_by_tokens
from sgmem.methods.lightmem.snapshot import DIMENSIONS, E5_MAX_TOKENS


class E5Encoder:
    """Encode LightMem passages, symmetric turn pairs, and retrieval queries."""

    def __init__(self, model):
        self.model = model
        self.calls = Counter()
        self.length_stats = Counter()
        if model.get_sentence_embedding_dimension() != DIMENSIONS:
            raise ValueError(f"LightMem requires the {DIMENSIONS}-dimensional E5-small-v2")
        self.tokenizer = model.tokenizer
        if model.max_seq_length != E5_MAX_TOKENS or not self.tokenizer.is_fast:
            raise ValueError(f"LightMem requires the fast E5 tokenizer with a {E5_MAX_TOKENS}-token limit")
        self._lock = Lock()

    def _token_count(self, text, *, special=True):
        return len(self.tokenizer.encode(text, add_special_tokens=special, truncation=False))

    def _encode(self, prefix, text, use):
        with self._lock:
            prefixed = prefix + text
            length = self._token_count(prefixed)
            chunks = None
            if length > E5_MAX_TOKENS:
                if use != "passage":
                    raise ValueError(f"E5 LightMem {use} has {length} tokens and exceeds {E5_MAX_TOKENS}")
                chunks = list(
                    split_by_tokens(
                        self.tokenizer, text, E5_MAX_TOKENS, prefix=prefix, special=True, use_token_ends=True
                    )
                )
                prefixed = [prefix + chunk for chunk in chunks]
            self.calls[use] += 1
            vectors = self.model.encode(prefixed, normalize_embeddings=True, convert_to_numpy=True)
            array = np.asarray(vectors, dtype=np.float32)
            if chunks is not None:
                if array.shape != (len(chunks), DIMENSIONS) or not np.isfinite(array).all():
                    raise ValueError("Invalid E5 LightMem passage chunk embeddings")
                weights = [self._token_count(chunk, special=False) for chunk in chunks]
                average = np.average(array, axis=0, weights=weights)
                norm = np.linalg.norm(average)
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError("Invalid E5 LightMem pooled passage embedding")
                array = (average / norm).astype(np.float32)
                self.length_stats["long_passages"] += 1
                self.length_stats["long_passage_chunks"] += len(chunks)
        if array.shape != (DIMENSIONS,) or not np.isfinite(array).all():
            raise ValueError(f"Invalid E5 {use} embedding")
        return array

    def embed(self, text):
        return self._encode(PASSAGE_PREFIX, text, "passage").tolist()

    def embed_turn(self, text):
        return self._encode(QUERY_PREFIX, text, "turn").tolist()

    def query(self, text):
        return self._encode(QUERY_PREFIX, text, "query")

    def get_stats(self):
        return {"total_calls": sum(self.calls.values()), "total_tokens": 0}
