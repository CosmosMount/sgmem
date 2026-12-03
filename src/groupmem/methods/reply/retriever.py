"""Bounded reply expansion and parent-aware E5 ordering."""
import re
from typing import Any
from groupmem.text import _content
from groupmem.methods.bm25.retriever import BM25Retriever

# 回复线索决定是否启用扩展。顺序词另行控制 bm25-reply-order 的 E5 排序，
# 这两组英语关键词都是启发式触发条件。
_REPLY_CUE = re.compile(r"\b(?:should|recommend\w*|suggest\w*|propos\w*|discussion|feedback|"
                        r"repl(?:y|ies|ied)|respond\w*|follow[ -]?up)\b", re.IGNORECASE)
_ORDER_CUE = re.compile(r"\b(?:before|after|first|next)\b", re.IGNORECASE)

class BM25ReplyRetriever(BM25Retriever):
    """Keep the leading content hits and let nearby replies compete for the last slots."""

    def __init__(self, messages, encoder=None, batch_size=32):
        super().__init__(messages)
        self.encoder = encoder
        self.batch_size = batch_size
        by_id = {m["id"]: i for i, m in enumerate(messages)}
        if len(by_id) != len(messages):
            raise ValueError("Reply retrieval requires unique message IDs")
        parents = [None] * len(messages)
        children = [[] for _ in messages]
        # 只连接输入语料中可见、同群的父子消息；缺失父节点、自回复和跨群链接均跳过。
        for i, m in enumerate(messages):
            parent = by_id.get(m.get("reply_to"))
            if parent is None or parent == i:
                continue
            if m.get("group") is not None and m["group"] == messages[parent].get("group"):
                parents[i] = parent
                children[parent].append(i)
        self.parents = parents
        self.links = []
        for parent, replies in zip(parents, children):
            # load_messages 在群内按时间戳和 ID 排序。每条消息保留直接父节点和最多八个子节点，
            # 繁忙线程取最前四个和最后四个子节点，限制两跳扩展时的分支数。
            bounded = replies if len(replies) <= 8 else replies[:4] + replies[-4:]
            self.links.append(([parent] if parent is not None else []) + bounded)

    def e5_scores(self, query, indices, *, include_parent=True):
        # E5 只评分已通过词法门槛的候选。父消息正文只拼接到编码输入，便于比较回复和上文；
        # 输出行号到余弦分数的映射，最终命中仍引用原消息。
        texts = ["query: " + query]
        for i in indices:
            passage = _content(self.messages[i])
            parent = self.parents[i]
            if include_parent and parent is not None:
                passage += "\nParent: " + _content(self.messages[parent])
            texts.append("passage: " + passage)
        vectors = self.encoder.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=False)
        return dict(zip(indices, vectors[1:] @ vectors[0]))

    def expand(self, query, scores, base, *, hops=2, slots=2, require_cue=True, rank_replies=None):
        """Return final hits and finalist IDs. Optional scores only order existing eligible replies."""
        if hops not in (1, 2) or slots not in (0, 1, 2):
            raise ValueError("Use one or two hops and at most two reply slots")
        if not base:
            return [], []
        # 以初始列表长度计算替换预算。前缀全部保留，长度为 10 时默认开放末尾两位，
        # 少于 5 条时没有可替换位置。
        slots = min(slots, len(base) // 5)
        cut = len(base) - slots
        protected = set(base[:cut])
        paths = {}

        def consider(path):
            target = path[-1]
            # 只有尾部命中或列表外的正 BM25 分目标能竞争。多条路径到同一目标时，
            # 记下最短路径，同长保留先遍历到的那条。
            if target in protected or scores[target] <= 0:
                return
            if target not in paths or len(path) < len(paths[target]):
                paths[target] = path

        if slots and (not require_cue or _REPLY_CUE.search(query)):
            # 从受保护前缀最多八条消息出发，沿保留的父子链接遍历一到两跳。
            for seed in base[:min(cut, 8)]:
                for via in self.links[seed]:
                    consider((seed, via))
                    if hops == 2:
                        for target in self.links[via]:
                            consider((seed, via, target))

        # 按 BM25 分降序，同分依次优先初始命中、较短路径、较早输入行。新增候选数
        # 上限为 len(base)，因此返回的候选轨迹最多是初始列表长度的两倍。
        base_set = set(base)
        linked = sorted(paths, key=lambda i: (-scores[i], i not in base_set, len(paths[i]), i))
        extras = [i for i in linked if i not in base_set][:len(base)]
        # 候选还需达到初始列表最后一条消息的 BM25 分数的一半。原尾部命中占一个名额，
        # 剩余空位由原尾部的其他命中依序补齐。
        pool = base + extras
        pool_set = set(pool)
        eligible = [i for i in linked if i in pool_set and scores[i] >= scores[base[-1]] / 2]
        rerank_scores = {}
        if rank_replies is not None and len(eligible) > 1:
            rerank_scores = rank_replies(query, eligible)
            eligible.sort(key=rerank_scores.__getitem__, reverse=True)  # E5 同分沿用词法顺序。
        chosen = eligible[:slots]
        fillers = [i for i in base[cut:] if i not in chosen][:slots - len(chosen)]
        keep = protected.union(chosen, fillers)
        # 保留下来的初始命中延续原顺序，新增消息排在它们之后。主要 score 仍是 BM25，
        # 新增消息带 reply_path，实际用 E5 打过分的命中另带 e5_score。
        final = [i for i in base if i in keep] + [i for i in chosen if i not in base_set]
        hits = []
        for i in final:
            hit = {"message": self.messages[i], "score": float(scores[i])}
            if i not in base_set:
                hit["reply_path"] = [self.messages[node]["id"] for node in paths[i]]
            if i in rerank_scores:
                hit["e5_score"] = float(rerank_scores[i])
            hits.append(hit)
        return hits, [self.messages[i]["id"] for i in pool]

    def retrieve(self, query: str, top_k: int, *, asking_user_id=None) -> list[dict[str, Any]]:
        # 两个回复对照都从原查询的 BM25 列表起步。只有安装了回复编码器且查询命中顺序词，
        # 才给扩展阶段传入 E5 排序函数。
        query = f"{asking_user_id} {query}" if asking_user_id else query
        scores, base = self.rank_content(query, top_k)
        rank_replies = self.e5_scores if self.encoder is not None and _ORDER_CUE.search(query) else None
        return self.expand(query, scores, base, rank_replies=rank_replies)[0]

