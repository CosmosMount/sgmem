"""Construct retrieval methods from visible conversation messages."""
from typing import Any
from groupmem.methods.bm25.retriever import BM25Retriever
from groupmem.methods.dense.retriever import DenseRetriever
from groupmem.methods.reply.retriever import BM25ReplyRetriever
from groupmem.methods.structured import STRUCTURED_METHODS

# Part 1 的正文基线是 bm25 和 dense。Part 3 的主方案 hybrid-meta 和对照 hybrid
# 共用这两个正文支路，hybrid-meta 再加入公开群聊元数据支路。其余结构化方法是消融对照。
METHODS = ("bm25", "dense", "bm25-reply", "bm25-reply-order", *STRUCTURED_METHODS)

def build_retriever(method: str, messages: list[dict[str, Any]],
                    model_name: str = "intfloat/e5-base-v2",
                    device: str | None = None, batch_size: int = 32,
                    revision: str | None = None) -> BM25Retriever | DenseRetriever:
    """Build a retriever from the visible messages."""
    # runner 对每个待处理领域调用 load_messages，再把整个领域的可见消息列表交给这里。
    # 构建一次检索器后，逐题调用同一个对象的 retrieve(question, top_k, asking_user_id=...)。
    # 各实现返回按名次排列的字典列表，至少包含原始 message 和本方法的 score。
    # runner 保存逐题检索结果，并交给 evaluate_question。后者按列表顺序把各命中的 message
    # 交给 format_message 生成问答证据，score 留在逐题记录里。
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

        # 这里创建给回复排序用的 CPU 模型。逐题检索时，expand 按词法门槛筛出合格回复，
        # 同时满足触发条件才调用 e5_scores。相比 Dense，这里没有预编码全库消息的步骤。
        encoder = SentenceTransformer(model_name, device="cpu", revision=revision)
        return BM25ReplyRetriever(messages, encoder, batch_size)
    if method == "dense":
        return DenseRetriever(messages, model_name, device, batch_size, revision)
    if method in STRUCTURED_METHODS:
        from groupmem.methods.structured.retriever import StructuredRetriever

        # structured 构造器继承 BM25ReplyRetriever，因而已有正文 BM25 和回复图。
        # 只有 hybrid 和 hybrid-meta 再构建 Dense。两个索引共享 messages，candidate_orders
        # 用消息 ID 把 Dense 命中转成统一行号，RRF 才能判断不同列表里的项是不是同条消息。
        dense = DenseRetriever(messages, model_name, device, batch_size, revision) if method.startswith("hybrid") else None
        return StructuredRetriever(messages, method, dense=dense)
    raise ValueError(f"Unknown retrieval method: {method!r}")

