"""Normalized E5 message retrieval."""
from typing import Any
import numpy as np
from groupmem.text import _content

class DenseRetriever:
    def __init__(self, messages: list[dict[str, Any]], model_name: str,
                 device: str | None, batch_size: int, revision: str | None) -> None:
        # build_retriever 在 Part 1 稠密基线和 Part 3 混合检索中都用这一套 E5 正文索引。
        # N 是可见消息数，向量维度 D 由 model_name/revision 对应的模型决定。
        # 语料只在构造时编码一次，后续同领域问题共用 self.vectors。
        from sentence_transformers import SentenceTransformer

        self.messages = messages
        self.model = SentenceTransformer(model_name, device=device, revision=revision)
        self.batch_size = batch_size
        # 每条正文先经 _content，再以 passage: 区分文档输入。encode 成批计算，
        # normalize_embeddings=True 把非零文档向量的 L2 范数缩放为 1。
        # 得到 float32 矩阵，形状为 (N, D)，第 i 行与 self.messages[i] 一一对应。
        self.vectors = np.asarray(self.model.encode(
            ["passage: " + _content(message) for message in messages],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ), dtype=np.float32)

    def retrieve(self, query: str, top_k: int, *, asking_user_id=None) -> list[dict[str, Any]]:
        # 独立运行时 runner 直接传最终 K。作为混合支路时 candidate_orders 传各支路的 depth。
        # 输入为单条问题和可选的公开提问者 ID，返回按余弦分降序的原消息及其分数。
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        # 先拼公开提问者 ID，再由 encode 输入加 query: 前缀。例如模型看到
        # query: user_1 What changed?，其中 user_1 与问题一起生成向量，并未限制候选作者。
        query = f"{asking_user_id} {query}" if asking_user_id else query
        # encode 接收只含一个字符串的列表，返回 (1, D)。末尾 [0] 取出形状为 (D,) 的查询向量。
        # 模型配置和 L2 归一化与建库阶段一致。批量维度被去掉后可对每行文档一次求一个标量。
        query_vector = np.asarray(self.model.encode(
            ["query: " + query],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ), dtype=np.float32)[0]
        # self.vectors 的形状为 (N, D)，乘 (D,) 得到 (N,)。scores[i] 等于第 i 行文档向量
        # 与 query_vector 在 D 个维度上逐项相乘后求和。余弦相似度是 dot(p,q)/(||p||·||q||)，
        # 两个向量都已经归一化时分母为 1。这里直接对所有 N 行计算，包含低于零的余弦分。
        scores = self.vectors @ query_vector
        # argsort 返回索引，默认按数值升序，所以对 -scores 排序得到原分数的降序。
        # kind="stable" 保证精确同分沿用输入顺序。例如 [0.4, 0.7, 0.7] 得到 [1, 2, 0]。
        # 切片最多保留 K 个行号。混合检索随后只取这组消息 ID 的排列，RRF 使用名次投票。
        order = np.argsort(-scores, kind="stable")[:top_k]
        # 用原消息对象交给 QA 或混合检索。分数装成普通 float，便于记录和写 JSON。
        return [{"message": self.messages[int(i)], "score": float(scores[i])} for i in order]

