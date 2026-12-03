"""Normalized E5 message retrieval."""
from typing import Any
import numpy as np
from groupmem.text import _content

class DenseRetriever:
    def __init__(self, messages: list[dict[str, Any]], model_name: str,
                 device: str | None, batch_size: int, revision: str | None) -> None:
        from sentence_transformers import SentenceTransformer

        self.messages = messages
        self.model = SentenceTransformer(model_name, device=device, revision=revision)
        self.batch_size = batch_size
        # Part 1 稠密基线在建索引时批量编码正文。E5 用 passage: 标明文档侧输入，
        # 每一行保存一条消息的 L2 归一化向量，行号与原消息列表一致。
        self.vectors = np.asarray(self.model.encode(
            ["passage: " + _content(message) for message in messages],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ), dtype=np.float32)

    def retrieve(self, query: str, top_k: int, *, asking_user_id=None) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        # E5 的查询侧使用 query:。公开提问者 ID 放在此标记之后、问题之前，与问题一起编码。
        query = f"{asking_user_id} {query}" if asking_user_id else query
        query_vector = np.asarray(self.model.encode(
            ["query: " + query],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ), dtype=np.float32)[0]
        # 双方都已归一化，矩阵与查询向量的点积等于逐条余弦相似度。全库精确打分，
        # 用稳定降序取前 K 条原消息，同分时沿用输入顺序。
        scores = self.vectors @ query_vector
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [{"message": self.messages[int(i)], "score": float(scores[i])} for i in order]

