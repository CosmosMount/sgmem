"""Construct retrieval methods from visible conversation messages."""
from typing import Any
from groupmem.methods.bm25.retriever import BM25Retriever
from groupmem.methods.dense.retriever import DenseRetriever
from groupmem.methods.reply.retriever import BM25ReplyRetriever
from groupmem.methods.structured import STRUCTURED_METHODS

# Part 1 的正文基线是 bm25 和 dense。Part 3 的主方案 hybrid-meta 和对照 hybrid
# 共用这两个正文支路，hybrid-meta 再加入公开群聊元数据支路；其余结构化方法是消融对照。
METHODS = ("bm25", "dense", "bm25-reply", "bm25-reply-order", *STRUCTURED_METHODS)

def build_retriever(method: str, messages: list[dict[str, Any]],
                    model_name: str = "intfloat/e5-base-v2",
                    device: str | None = None, batch_size: int = 32,
                    revision: str | None = None) -> BM25Retriever | DenseRetriever:
    """Build a retriever from the visible messages."""
    # 起点是调用方准备好的可见消息列表。这一层构建索引，问题在 retrieve 时传入，
    # 检索方法的入口参数只包括问题文本、top_k 和可选的公开提问者 ID。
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

        # 只对一小批合格回复编码，放在 CPU 上为后续 QA 生成留出 GPU。
        encoder = SentenceTransformer(model_name, device="cpu", revision=revision)
        return BM25ReplyRetriever(messages, encoder, batch_size)
    if method == "dense":
        return DenseRetriever(messages, model_name, device, batch_size, revision)
    if method in STRUCTURED_METHODS:
        from groupmem.methods.structured.retriever import StructuredRetriever

        # 只有 hybrid 家族需要先编码整批正文。Dense 和结构化检索共享同一组消息，
        # 后续以消息 ID 把 Dense 命中对回结构化索引中的行号。
        dense = DenseRetriever(messages, model_name, device, batch_size, revision) if method.startswith("hybrid") else None
        return StructuredRetriever(messages, method, dense=dense)
    raise ValueError(f"Unknown retrieval method: {method!r}")

