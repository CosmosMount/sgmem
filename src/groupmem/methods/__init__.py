"""Construct retrieval methods from visible conversation messages."""
from typing import Any
from groupmem.methods.bm25.retriever import BM25Retriever
from groupmem.methods.dense.retriever import DenseRetriever
from groupmem.methods.reply.retriever import BM25ReplyRetriever
from groupmem.methods.structured import STRUCTURED_METHODS

METHODS = ("bm25", "dense", "bm25-reply", "bm25-reply-order", *STRUCTURED_METHODS)

def build_retriever(method: str, messages: list[dict[str, Any]],
                    model_name: str = "intfloat/e5-base-v2",
                    device: str | None = None, batch_size: int = 32,
                    revision: str | None = None) -> BM25Retriever | DenseRetriever:
    """Build a retriever from the visible messages."""
    if not messages:
        raise ValueError("Cannot build a retriever without messages")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if method == "bm25":
        return BM25Retriever(messages)
    if method == "bm25-reply":
        return BM25ReplyRetriever(messages)
    if method == "bm25-reply-order":
        from sentence_transformers import SentenceTransformer

        # Only a short list of replies is encoded; keep QA's GPU available for generation.
        encoder = SentenceTransformer(model_name, device="cpu", revision=revision)
        return BM25ReplyRetriever(messages, encoder, batch_size)
    if method == "dense":
        return DenseRetriever(messages, model_name, device, batch_size, revision)
    if method in STRUCTURED_METHODS:
        from groupmem.methods.structured.retriever import StructuredRetriever

        dense = DenseRetriever(messages, model_name, device, batch_size, revision) if method.startswith("hybrid") else None
        return StructuredRetriever(messages, method, dense=dense)
    raise ValueError(f"Unknown retrieval method: {method!r}")

