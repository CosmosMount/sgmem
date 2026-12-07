"""Shared E5 encoding and lossless tokenizer-boundary splitting."""

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from sgmem.core.text import format_query

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


class E5Embedder:
    def __init__(self, model, batch_size=64, *, reject_truncation=False):
        self.model = model
        self.batch_size = batch_size
        self.reject_truncation = reject_truncation

    def encode(self, texts: Iterable[str], *, normalize: bool = True) -> np.ndarray:
        texts = list(texts)
        if not texts:
            raise ValueError("E5 needs at least one input")
        tokenizer = getattr(self.model, "tokenizer", None)
        if self.reject_truncation and tokenizer is not None:
            lengths = tokenizer(texts, truncation=False, return_length=True)["length"]
            if max(lengths) > self.model.max_seq_length:
                raise ValueError("An E5 input would be truncated")
        vectors = np.asarray(
            self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(texts)
            or not vectors.shape[1]
            or not np.isfinite(vectors).all()
            or not np.any(vectors, axis=1).all()
        ):
            raise ValueError("The E5 encoder returned invalid or empty embeddings")
        return vectors

    def passages(self, texts):
        return self.encode([PASSAGE_PREFIX + text for text in texts])

    def query(self, text, asking_user_id=None):
        return self.encode([QUERY_PREFIX + format_query(text, asking_user_id)])[0]


def split_by_tokens(
    tokenizer, text: str, limit: int, *, prefix: str = "", special: bool = False, use_token_ends: bool = False
) -> Iterator[str]:
    """Preserve the original text while reserving room for a repeated prefix."""

    def tokens(chunk):
        return tokenizer.encode(prefix + chunk, add_special_tokens=special, truncation=False)

    if limit < 1:
        raise ValueError("Token split limit must be positive")
    boundary_index = 1 if use_token_ends else 0
    boundary_count = limit if use_token_ends else limit + 1
    while len(tokens(text)) > limit:
        offsets = tokenizer(
            prefix + text, add_special_tokens=special, truncation=False, return_offsets_mapping=True
        )["offset_mapping"]
        bounds = sorted(
            {offset[boundary_index] - len(prefix) for offset in offsets[:boundary_count]}, reverse=True
        )
        cut = next(
            (bound for bound in bounds if 0 < bound < len(text) and len(tokens(text[:bound])) <= limit), None
        )
        if cut is None:
            raise ValueError("Cannot split text at a valid token boundary")
        yield text[:cut]
        text = text[cut:]
    yield text


def load_frozen_e5(path: str | Path, revision: str):
    from sentence_transformers import SentenceTransformer

    from sgmem.core.constants import E5_REVISION, E5_WEIGHTS
    from sgmem.core.io import model_fingerprint, require_local_model

    path = require_local_model(path, revision, "E5")
    files = model_fingerprint(path, {".json", ".model", ".txt", ".safetensors", ".bin"})
    if revision != E5_REVISION or files.get("model.safetensors") != E5_WEIGHTS:
        raise ValueError("E5 revision or model.safetensors differs from the frozen E5-small-v2 comparator")
    model = SentenceTransformer(
        str(path), device="cpu", local_files_only=True, model_kwargs={"use_safetensors": True}
    )
    return model, {"path": str(path), "revision": revision, "files_sha256": files}
