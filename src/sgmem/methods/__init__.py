"""Construct online retrievers and load completed memory artifacts."""

from importlib import import_module
from typing import Any

from sgmem.core import NativeRetriever, Retriever
from sgmem.core.constants import E5_MODEL, E5_REVISION
from sgmem.methods.bm25 import BM25Retriever
from sgmem.methods.dense import DenseRetriever
from sgmem.methods.reply import BM25ReplyRetriever
from sgmem.methods.structured import STRUCTURED_METHODS, StructuredRetriever

__all__ = ["METHODS", "build_retriever", "load_retriever"]

METHODS = ("bm25", "dense", "bm25-reply", "bm25-reply-order", *STRUCTURED_METHODS)
MEMORY_LOADERS = {
    "densex": "densex",
    "densex-sentences": "densex",
    "lightmem": "lightmem",
    "lightmem-pre": "lightmem",
    "raptor": "raptor",
    "raptor-leaf": "raptor",
    "hipporag2": "hipporag",
    "hipporag2-dpr": "hipporag",
}


def build_retriever(
    method: str,
    messages: list[dict[str, Any]],
    model_name: str = E5_MODEL,
    device: str | None = None,
    batch_size: int = 32,
    revision: str | None = None,
) -> Retriever:
    """Build a retriever from the visible messages."""
    if model_name == E5_MODEL and revision is None:
        revision = E5_REVISION
    if not messages:
        raise ValueError("Cannot build a retriever without messages")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    # 两个词法分支都建正文 BM25。回复分支额外从同群消息的 reply_to 建邻接表。
    if method == "bm25":
        return BM25Retriever(messages)
    if method == "bm25-reply":
        return BM25ReplyRetriever(messages)
    if method == "bm25-reply-order":
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(model_name, device="cpu", revision=revision)
        return BM25ReplyRetriever(messages, encoder, batch_size)
    if method == "dense":
        return DenseRetriever(messages, model_name, device, batch_size, revision)
    if method in STRUCTURED_METHODS:
        dense = (
            DenseRetriever(messages, model_name, device, batch_size, revision)
            if method.startswith("hybrid")
            else None
        )
        return StructuredRetriever(messages, method, dense=dense)
    raise ValueError(f"Unknown retrieval method: {method!r}")


def load_retriever(args, sources) -> tuple[NativeRetriever, dict, dict]:
    module = import_module(f"sgmem.methods.{MEMORY_LOADERS[args.method]}.retriever")
    index = args.index.resolve(strict=True) if args.index is not None else None
    return module.load_retriever(args, list(sources.values()), index)
