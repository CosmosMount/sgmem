"""Content-only BM25 with stable source-order ties."""
from typing import Any
import numpy as np
from groupmem.text import _content, _tokenize

class BM25Retriever:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        from rank_bm25 import BM25Okapi

        self.messages = messages
        # Part 1 词法基线以一条消息正文为一个文档，词频和文档长度都在这一粒度统计。
        # BM25Okapi 用文档频率估计 IDF，让较罕见的查询词通常贡献更大，再做词频饱和和长度归一化。
        self.index = BM25Okapi([_tokenize(_content(message)) for message in messages])

    def rank_content(self, query: str, top_k: int) -> tuple[np.ndarray, list[int]]:
        # 返回全库分数和前 K 个行号。回复扩展会查阅初始前 K 条之外的词法分数。
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        tokens = _tokenize(query)
        if not tokens:
            return np.array([]), []
        scores = self.index.get_scores(tokens)
        # 有合法 token 但全库都未命中时，零分仍可入选。稳定降序保留同分消息的输入顺序。
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return scores, order

    def retrieve(self, query: str, top_k: int, *, asking_user_id=None) -> list[dict[str, Any]]:
        # 提问者 ID 作为查询文字前缀，可能命中正文里的同名词，索引仍只读取 content 字段。
        query = f"{asking_user_id} {query}" if asking_user_id else query
        scores, order = self.rank_content(query, top_k)
        return [{"message": self.messages[i], "score": float(scores[i])} for i in order]

