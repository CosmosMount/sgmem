"""Content-only BM25 with stable source-order ties."""
from typing import Any
import numpy as np
from groupmem.text import _content, _tokenize

class BM25Retriever:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        # build_retriever 直接为 Part 1 创建本基线，回复和结构化检索则通过继承复用它。
        # messages 的输入位置就是词法索引的文档行号，后续分数、命中和图节点共用此行号。
        from rank_bm25 import BM25Okapi

        self.messages = messages
        # 传给 BM25Okapi 的是一个 token 列表的列表，外层每项对应一条消息正文。
        # 建库时统计消息数 N，以及每个词出现在多少条消息中 df，用以计算 IDF。
        # rank-bm25 的 Okapi 先算 log(N-df+0.5)-log(df+0.5)，再以平均 IDF 的
        # epsilon 倍替换负 IDF。罕见词通常权重更高，参数使用依赖库的默认值。
        self.index = BM25Okapi([_tokenize(_content(message)) for message in messages])

    def rank_content(self, query: str, top_k: int) -> tuple[np.ndarray, list[int]]:
        # retrieve、回复检索及结构化候选生成共用本函数。输入是已经拼好（或没有）提问者前缀
        # 的查询和正整数 top_k。返回 scores[i] 对应原第 i 条消息的全库数组，以及排序后的行号子集。
        # 保留全库分数供 expand 检查由回复图引入的候选，哪怕它没有进入初始前 K。
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        tokens = _tokenize(query)
        # 分词器无输出时提前返回。这个空数组与“有 token、全库没有命中”的全零数组含义不同。
        if not tokens:
            return np.array([]), []
        # 每个查询 token 各贡献一次。文档里没有该词，词频为零。词在该文档反复出现，
        # Okapi 的词频项逐渐饱和。同样的词频在更长的文档中通常给更低权重。
        # 查询中重复 token 仍逐项计入，BM25 依赖词面命中，对整句语义和词序没有单独评分项。
        scores = self.index.get_scores(tokens)
        # range 按输入行号枚举，Python 的稳定排序在 reverse=True 时仍保留相同 key 的相对顺序。
        # 分数若为 [0.2, 0.8, 0.8] 且 K=2，得到行号 [1, 2]。零分可入选。消息不足 K 时全取。
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return scores, order

    def retrieve(self, query: str, top_k: int, *, asking_user_id=None) -> list[dict[str, Any]]:
        # runner 提供问题和可选的公开提问者 ID。这里加的是词法前缀。例如 ID 为 user_1，
        # 分词后 user_1 可以匹配正文里的同名词。正文索引不读取 speaker，所以前缀没有作者过滤作用。
        query = f"{asking_user_id} {query}" if asking_user_id else query
        scores, order = self.rank_content(query, top_k)
        # 从排序行号映射回完整原消息。float 将 NumPy 标量转换为后续逐题 JSON 可写的 Python 数值。
        # QA 通过 message 取得证据正文，保留下来的 score 供逐题追踪和检索诊断。
        return [{"message": self.messages[i], "score": float(scores[i])} for i in order]

