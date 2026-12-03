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
        # build_retriever 为回复方法直接构造本类，StructuredRetriever 通过继承复用 BM25 和回复图。
        # messages 必须有唯一 id，reply_to 存父消息 ID，group 决定回复边能否保留。
        # 图内部统一存输入数组的行号，expand 可用同一个行号读取 self.messages 和全库 BM25 分数。
        super().__init__(messages)
        self.encoder = encoder
        self.batch_size = batch_size
        by_id = {m["id"]: i for i, m in enumerate(messages)}
        # 重复 ID 会在字典里覆盖前面的行，令 reply_to 指向错误的消息。长度比较可以发现覆盖。
        if len(by_id) != len(messages):
            raise ValueError("Reply retrieval requires unique message IDs")
        parents = [None] * len(messages)
        children = [[] for _ in messages]
        # parents[i] 存一条可用的父边，children[i] 存反向子边。父节点必须能在可见列表中
        # 通过 ID 找到、与子节点不同，且双方属于同一个有值的群组。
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
            # load_messages 在群内按时间戳和 ID 排序，children 按同样顺序追加行号。
            # 最多取八个子节点，超限时取前四和后四。links[i] 顺序是父在前、子在后，
            # 所以一跳至多访问 9 个邻居，两跳沿这些截断过的邻接表继续访问。
            bounded = replies if len(replies) <= 8 else replies[:4] + replies[-4:]
            self.links.append(([parent] if parent is not None else []) + bounded)

    def e5_scores(self, query, indices, *, include_parent=True):
        # expand 在有排序回调且合格列表至少有两条时调用本函数。query 是带可选 ID 的原查询，
        # indices 保存合格候选行号。返回 {候选行号: 余弦分} 供 expand 在这个列表内排序。
        texts = ["query: " + query]
        for i in indices:
            passage = _content(self.messages[i])
            parent = self.parents[i]
            # 父正文补充「收到」「同意」等短回复省略的上文。这一步只改变 E5 的 passage 字符串。
            # 父节点已在建图时做过可见性与同群检查，最终命中仍通过行号指向原消息。
            if include_parent and parent is not None:
                passage += "\nParent: " + _content(self.messages[parent])
            texts.append("passage: " + passage)
        vectors = self.encoder.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=False)
        # 若有 M 条候选，vectors 为 (M+1, D)，第 0 行是查询，余下 M 行与 indices 顺序一致。
        # (M, D) @ (D,) 得到每个候选的余弦分，zip 恢复用于选回复的行号键。
        return dict(zip(indices, vectors[1:] @ vectors[0]))

    def expand(self, query, scores, base, *, hops=2, slots=2, require_cue=True, rank_replies=None):
        """Return final hits and finalist IDs. Optional scores only order existing eligible replies."""
        # 本类 retrieve 传 BM25 前 K。StructuredRetriever 的回复消融传 RRF 前 K。
        # base 是已经排好序的去重消息行号，两种调用都传同一原查询的全库 BM25 scores，
        # 所以可访问 base 之外的回复分数。返回最终命中和诊断用的候选池 ID 序列。
        if hops not in (1, 2) or slots not in (0, 1, 2):
            raise ValueError("Use one or two hops and at most two reply slots")
        if not base:
            return [], []
        # 替换预算以实际初始结果长度为准，最多占五分之一且不超过调用者给的 slots。
        # 例如用默认 2，初始命中 10、7、4 条时，实际窗口分别为 2、1、0 条。
        slots = min(slots, len(base) // 5)
        # cut 划开前缀和尾巴，protected 集合可快速判断某行是否已经占用保留位置。
        # base 的列表顺序仍用于最后组装，集合仅用于成员判断和合并保留项。
        cut = len(base) - slots
        protected = set(base[:cut])
        paths = {}

        def consider(path):
            target = path[-1]
            # 受保护的消息已保证保留。候选终点还须有正 BM25 分，回复边本身无法证明相关。
            if target in protected or scores[target] <= 0:
                return
            # paths 按目标行号去重，值保存从 seed 到该终点的行号元组。保留最短的关系路径，
            # 严格小于的判断让同长度路径保留先遍历到的一条，供后续输出 reply_path。
            if target not in paths or len(path) < len(paths[target]):
                paths[target] = path

        if slots and (not require_cue or _REPLY_CUE.search(query)):
            # 默认须命中回复线索并有可替换位置。最多取前缀开头八条作 seed，一跳尝试 via，
            # 两跳再沿 via 的邻接表找终点，即使 via 自己未满足终点准入条件也可充当中间节点。
            for seed in base[:min(cut, 8)]:
                for via in self.links[seed]:
                    consider((seed, via))
                    if hops == 2:
                        for target in self.links[via]:
                            consider((seed, via, target))

        base_set = set(base)
        # tuple 先比较负分以实现 BM25 降序，同分优先已有命中（False 在 True 前），
        # 再按路径长度和原行号升序。仅对 paths 里符合初筛的唯一目标排序。
        linked = sorted(paths, key=lambda i: (-scores[i], i not in base_set, len(paths[i]), i))
        # extras 只追加最多 len(base) 条列表外目标。pool 是整条初始列表加新增候选，
        # 至多 2 * len(base)，可用于检查最终命中来源，里头也有随后会被排除的候选。
        extras = [i for i in linked if i not in base_set][:len(base)]
        pool = base + extras
        pool_set = set(pool)
        # 只让已找到路径、进入候选池且分数至少达到 base 末条 BM25 分一半的目标竞争。
        # 如果 base 来自 RRF，这个阈值仍读原查询 BM25 数组里的值，base 末条是按 RRF 决定的。
        eligible = [i for i in linked if i in pool_set and scores[i] >= scores[base[-1]] / 2]
        rerank_scores = {}
        if rank_replies is not None and len(eligible) > 1:
            # rank_replies 可给全部 eligible 行号建立另一套分数。此时只改变它们的先后，
            # 已被词法门槛拒绝或超出候选池的行号无法进入这一轮。
            rerank_scores = rank_replies(query, eligible)
            eligible.sort(key=rerank_scores.__getitem__, reverse=True)  # E5 同分沿用词法顺序。
        # chosen 先占尾部窗口。原尾部里没被选中的消息按原顺序补 fillers。
        # 例如 2 个名额只选中一条新增，保留原尾部的第一条补齐，默认前缀 8 条始终保留。
        chosen = eligible[:slots]
        fillers = [i for i in base[cut:] if i not in chosen][:slots - len(chosen)]
        keep = protected.union(chosen, fillers)
        # 用 keep 过滤 base 还原保留项的原排名，再追加列表外 chosen。一条已有尾部消息被选中时
        # 只会在前半段出现一次。E5 改变谁获得位置，保留下来的原命中继续沿用 base 的相对顺序。
        final = [i for i in base if i in keep] + [i for i in chosen if i not in base_set]
        hits = []
        for i in final:
            # score 取原查询 BM25。新增消息把 seed 到终点的行号路径转成 ID，供逐题诊断。
            # 实际由 E5 回调计算过分数的命中另带 e5_score。结构化消融在上层改用自己的 RRF 分数。
            hit = {"message": self.messages[i], "score": float(scores[i])}
            if i not in base_set:
                hit["reply_path"] = [self.messages[node]["id"] for node in paths[i]]
            if i in rerank_scores:
                hit["e5_score"] = float(rerank_scores[i])
            hits.append(hit)
        # 本类的 retrieve 只用 hits。结构化回复消融还把资格筛选前的候选池转入 trace.reply_pool。
        return hits, [self.messages[i]["id"] for i in pool]

    def retrieve(self, query: str, top_k: int, *, asking_user_id=None) -> list[dict[str, Any]]:
        # runner 给本入口问题、K 和公开提问者 ID。rank_content 先返回词法前 K 与全库分数，
        # expand 决定末尾哪些行被替换，最终返回标准命中列表给 runner。
        query = f"{asking_user_id} {query}" if asking_user_id else query
        scores, base = self.rank_content(query, top_k)
        # bm25-reply 的 encoder 为空，沿用 BM25 次序。bm25-reply-order 还需命中 first 等顺序词
        # 才传回调。是否能扩展由 expand 里的独立回复线索、窗口和相关性检查共同决定。
        rank_replies = self.e5_scores if self.encoder is not None and _ORDER_CUE.search(query) else None
        return self.expand(query, scores, base, rank_replies=rank_replies)[0]

