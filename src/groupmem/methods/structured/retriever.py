"""Small, fixed retrieval comparisons using public conversation metadata."""

import re

import numpy as np

from groupmem.methods.structured.query import build_catalog, normalize, query_hints
from groupmem.methods.reply.retriever import BM25ReplyRetriever
from groupmem.methods.bm25.retriever import BM25Retriever
from groupmem.methods.structured import STRUCTURED_METHODS
from groupmem.text import _content, _tokenize

# Part 3 的主方案 hybrid-meta 融合正文 BM25、E5 和可用的范围／人物支路。
# 每支路最多取 max(50, top_k) 条，K=10 时融合前至多有 150 个不同候选。
DEPTH = 50
FIELDS = ("role", "group", "phase_name", "topic")
PERSON_METHODS = ("bm25-person", "bm25-time", "hybrid-meta")
# 这里列出允许绑定提问者的个人状态谓词。CURRENT_CUE 与 BACKGROUND_CUE 则供独立的
# bm25-time 和 bm25-focus 分支使用，分别追加按最新状态、按主问句排序的候选支路。
PERSON_CUE = re.compile(
    r"\b(?:(?:i (?:am )?|am i )(?:still )?(?:need|monitor|monitoring|watch|watching|prefer|proposed|suggested)"
    r"|my (?:(?:current|latest|open) )?(?:open item|item|risk|concern|preference|proposal|suggestion))\b"
)
CURRENT_CUE = re.compile(r"\b(?:current|updated|latest|most recent|still need)\b")
BACKGROUND_CUE = re.compile(r"\b(?:when incorporating|in light of|given that)\b", re.I)


def reciprocal_rank_fusion(orders):
    # retrieve_with_trace 把 candidate_orders 生成的 {支路名: 行号列表} 传入。列表已经各自排序，
    # 同一行号可出现在多路。RRF 以名次统一词法分、余弦分和元数据支路，返回融合排名及分数字典。
    scores = {}
    for order in orders.values():
        for rank, index in enumerate(order, 1):
            # rank 从 1 开始，因此首位贡献 1/61。常量 60 使相邻名次的折减较平缓。
            # 每条支路等权。例如 A 仅在 BM25 第 1，得 1/61。B 在 BM25 第 2、E5 第 3，
            # 得 1/62 + 1/63，会排在 A 前面。候选缺席某一路时，该路没有分数加到它身上。
            scores[index] = scores.get(index, 0.0) + 1.0 / (60 + rank)
    # 升序比较 (-融合分, 输入行号)，即高分优先，同分取更早的输入消息。
    # scores 的键已经是所有支路的候选并集，selected 随后由调用方截取，不重复返回同一消息。
    return sorted(scores, key=lambda index: (-scores[index], index)), scores


class StructuredRetriever(BM25ReplyRetriever):
    """Ablations share candidate generation and rank fusion; final passages stay raw."""

    def __init__(self, messages, method, *, dense=None):
        # build_retriever 传可见消息、方法名，并且只给 hybrid 家族传 Dense 实例。
        # 检查二者是否对应后，从父类取得全库正文 BM25、同群回复图和原始消息列表。
        if method not in STRUCTURED_METHODS or method.startswith("hybrid") != (dense is not None):
            raise ValueError("Select a structured method, with a dense retriever only for hybrid methods")
        super().__init__(messages)
        self.method = method
        self.dense = dense
        # self.by_id 供 Dense 和回复命中回查行号，self.catalog 供 query_hints 匹配公开名称。
        self.by_id = {m["id"]: i for i, m in enumerate(messages)}
        self.catalog = build_catalog(messages)
        # 每个 values[field] 都是长度 N 的 object 数组，第 i 项是消息 i 的该字段值。
        # 缺失字段映射为空串，保留其余原始值。字段比较得到的布尔数组可以直接与 BM25 分数逐行组合。
        self.values = {field: np.array([m.get(field) or "" for m in messages], dtype=object)
                       for field in (*FIELDS, "speaker", "timestamp")}
        self.speakers = sorted(set(self.values["speaker"]) - {""})
        self.roles = sorted(set(self.values["role"]) - {""})
        if method == "bm25-fields":
            # bm25-fields 按 FIELDS 顺序将角色、群组、阶段和主题拼入索引正文，使用
            # 保持原行序的消息副本。把索引行号转回 self.messages 时，QA 依然收到原始消息。
            # speaker 未列入 FIELDS。说话人相关的线索由 bm25-person、bm25-time 和 hybrid-meta 使用。
            indexed = [{**m, "content": _content(m) + "\n" + " ".join(
                normalize(m.get(field) or "") for field in FIELDS)} for m in messages]
            self.fields = BM25Retriever(indexed)

    def query_plan(self, question, asking_user_id=None):
        # candidate_orders 传原问题和公开提问者 ID。这里返回 matched_names、speakers、roles、
        # content_query、current。前三项决定元数据筛选，剩余问题用于 BM25，current 给时间消融。
        # 名称匹配扫描整句，使用 query_hints 的完整词匹配与最长跨度规则。
        hints = query_hints(question, self.catalog, prefer_longest=True)
        # 先把 I'm 等收缩形式改为 I am，再规范化。subject_text 只截取首个列出的连接词之前的
        # 部分，例如 "Did Alex reply after Bob left?" 在人物识别阶段只看 "did alex reply"。
        text = normalize(re.sub(r"\bi['’]m\b", "I am", question, flags=re.I))
        subject_text = re.split(r"\b(?:after|before|while|if|because|although)\b", text, maxsplit=1)[0]

        def is_subject(name):
            # 枚举语料里真实出现过的成员 ID 或角色名。规范化后按完整词边界，寻找接在列出的
            # 助动词和可选 the 后面的名称。覆盖的是这类问句模板，普通提及不会自动触发人物条件。
            name = re.escape(normalize(name))
            return re.search(r"\b(?:does|did|has|had|is|was|should) (?:the )?" + name + r"\b", subject_text)

        # personal 要求提问者原 ID 出现在可见成员表中，同时满足如 "my current risk" 的模板。
        # 显式成员优先。第一人称条件只在 speakers 为空时补入提问者。roles 单独保留给下一层决策。
        personal = asking_user_id in self.speakers and PERSON_CUE.search(subject_text)
        speakers = [s for s in self.speakers if is_subject(s)]
        if not speakers and personal:
            speakers = [asking_user_id]
        roles = [role for role in self.roles if is_subject(role)]
        # 群组、阶段和主题线索已进入 matched_names，逐条按完整名称模式从 content_query 去除，
        # 避免在范围内排正文时重复奖励这些词。这里只处理已命中目录的名称。全文支路保留原问题。
        content_query = text
        for entry in hints["matched_names"]:
            # 逐条替换会改变后续模式看到的文本。短名若因独立出现而保留，且先于长名被处理，
            # 它也会从长名内部删除匹配词，长名的剩余部分就可能留在 content_query。
            content_query = re.sub(r"\b" + re.escape(normalize(entry["name"])) + r"\b", " ", content_query)
        # 替换后合并空白，剩余问题如果为空，candidate_orders 会跳过范围 BM25。current 仍
        # 扫描删减前的规范化整句，只有 bm25-time 读取它来决定是否构造 time 支路。
        return {"matched_names": hints["matched_names"], "speakers": speakers, "roles": roles,
                "content_query": " ".join(content_query.split()),
                "current": bool(CURRENT_CUE.search(text))}

    def candidate_orders(self, question, top_k, *, asking_user_id=None):
        # retrieve_with_trace 调用此函数生成排名原料。返回 orders（支路名到行号列表）、plan
        # （供 trace 记录）及 content_scores（原查询全库 BM25 分，给回复消融使用）。
        # depth 是每路截断上限。K=10 时取 50，若 K=70 则各路最多收 70 条，再由调用方截前 K。
        depth = max(DEPTH, top_k)
        # BM25 全文支路使用与正文基线相同的提问者前缀。query_plan 则单独拿原问题判定结构线索，
        # 以免仅因前缀出现某个 ID 就认定该成员是问题主语。
        original_query = f"{asking_user_id} {question}" if asking_user_id else question
        content_scores, content_order = self.rank_content(original_query, depth)
        plan = self.query_plan(question, asking_user_id)
        # 原查询的 BM25 分词结果为空时直接返回，后续也不会调用 Dense。若有 token 但没有词面命中，
        # 全零分数组仍会产生按原始顺序排列的候选，后续可继续融合其他支路。
        if not content_order:
            return {}, plan, content_scores
        if self.method == "bm25-fields":
            _, order = self.fields.rank_content(original_query, depth)
            # 字段消融只投这一条列表。单路 RRF 不改变其相对次序，但返回给上层的分数仍是 RRF。
            return {"fields": order}, plan, content_scores
        orders = {"content": content_order}
        if self.dense is not None:
            # Dense 自己拼同样的提问者前缀。这里取有序的消息 ID 转成行号，RRF 读取列表名次。
            hits = self.dense.retrieve(question, depth, asking_user_id=asking_user_id)
            orders["dense"] = [self.by_id[h["message"]["id"]] for h in hits]
        # hybrid 在此返回 content 和 dense。hybrid-meta 继续尝试建立下方 scope 支路。
        if self.method == "hybrid":
            return orders, plan, content_scores

        # names 优先选阶段、主题条目。如果它们组成的列表为空，or 回退到全部已匹配条目，
        # 此时仅有群组条目或没有条目。尚未套用的人物条件会在独立的 actor 里计算。
        names = [e for e in plan["matched_names"] if e["field"] != "group"] or plan["matched_names"]
        scope = np.zeros(len(self.messages), dtype=bool)
        for entry in names:
            # 数组比较为每条消息生成一个布尔值，field 决定读取哪列，name 保持原始字段值。
            # |= 按元素累积多个名称的并集。例如同一消息匹配阶段或主题之一就能进入范围。
            scope |= self.values[entry["field"]] == entry["name"]
        groups = [e["name"] for e in plan["matched_names"] if e["field"] == "group"]
        if len(groups) == 1:
            # 一个显式群组限制范围。若 "launch" 阶段出现在 A、B 两群，问题也明确 A 群，
            # &= 只留下 A 群中符合阶段或主题条件的行。
            scope &= np.isin(self.values["group"], groups)
        elif groups:
            # 多个显式群组改取相关群组的并集，避免把局部阶段条件套到所有比较对象上。
            scope = np.isin(self.values["group"], groups)
        # actor 同样是长度 N 的布尔数组。仅 PERSON_METHODS 启用人物过滤，优先用 speaker。
        # speakers 为空才按 role，np.isin 按行判断原始字段值是否在计划列出的目标中。
        actor = np.zeros(len(self.messages), dtype=bool)
        if self.method in PERSON_METHODS:
            actor = np.isin(self.values["speaker"], plan["speakers"]) if plan["speakers"] else np.isin(
                self.values["role"], plan["roles"])
        # .any() 测的是各自是否真有匹配消息。双方各有命中时按元素取交集，保留同时满足范围与人物
        # 的行。例如 scope=[True, False]、actor=[False, True] 得到全 False，范围支路为空。
        # 一侧全 False 时走 |，保留有匹配的另一侧。这个 mask 只约束单独的 scope 支路。
        mask = scope & actor if scope.any() and actor.any() else scope | actor
        residual = plan["content_query"]
        if mask.any() and residual:
            # 剩余问题复用原全库 BM25 索引和全库 IDF，scores 仍为长度 N。掩码不会重建统计量。
            # 用正分门槛排除只有元数据吻合却没有正词法证据的行，flatnonzero 把布尔数组转回行号。
            # 这里扫描全库，所以能召回全文 BM25 和 E5 各自截断列表之外的消息。
            scores = self.index.get_scores(_tokenize(residual))
            candidates = np.flatnonzero(mask & (scores > 0)).tolist()
            # 范围支路也按词法分降序、同分按行号，最多 depth 条。无候选则不追加此路。
            scoped = sorted(candidates, key=lambda i: (-scores[i], i))[:depth]
            if scoped:
                orders["scope"] = scoped
                # bm25-time 单独触发。先从已截断且有词法相关性的 scoped 取具时间戳且分数
                # 至少为 scoped 首条一半的行，再按原时间戳降序，同值沿用 scoped 次序。
                # 日期字段只参与这个附加列表的顺序，原本的 content 与 scope 支路仍各自投票。
                if self.method == "bm25-time" and plan["current"]:
                    recent = [i for i in scoped if self.values["timestamp"][i] and scores[i] >= scores[scoped[0]] / 2]
                    if recent:
                        orders["time"] = sorted(recent, key=lambda i: self.values["timestamp"][i], reverse=True)
        # bm25-focus 有匹配名称时，检测 "in light of" 等背景短语，仅在发现并截断背景时
        # 加入 focus 列表。主问句去掉范围名称后重新跑全库词法分，最终筛选用 scope 和正分门槛。
        if self.method == "bm25-focus" and names:
            focus = BACKGROUND_CUE.split(question, maxsplit=1)[0].strip()
            if focus != question.strip():
                focus = normalize(focus)
                for entry in names:
                    focus = re.sub(r"\b" + re.escape(normalize(entry["name"])) + r"\b", " ", focus)
                scores = self.index.get_scores(_tokenize(focus))
                candidates = np.flatnonzero(scope & (scores > 0)).tolist()
                if candidates:
                    orders["focus"] = sorted(candidates, key=lambda i: (-scores[i], i))[:depth]

        # content_scores 专指加提问者前缀的原查询全库分。中间计算的 scores 属于剩余问题或主问句。
        # 这样 bm25-scope-reply 后续仍用原查询检验图扩展候选，避免被范围分替换。
        return orders, plan, content_scores

    def retrieve_with_trace(self, query, top_k, *, asking_user_id=None):
        """Return the actual ranking and its candidate lists without repeating an encoder call."""
        # 普通 retrieve 与 scripts/evaluation/explore_retrieval 共用这个入口。前者只取 hits，
        # 后者也取 trace 核对候选深度、最终 ID 和回复路径。每题只生成一次各支路列表。
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        orders, plan, content_scores = self.candidate_orders(query, top_k, asking_user_id=asking_user_id)
        ranked, scores = reciprocal_rank_fusion(orders)
        # 融合先在候选并集上确定全序，再截取 top_k。候选不足时切片只返回实际已有的条数。
        selected, paths, reply_pool = ranked[:top_k], {}, []
        # bm25-scope-reply 才把 RRF 前 K 交给 expand，以原查询 BM25 决定回复是否能进末尾窗口。
        # 回复图可能发现未出现在原支路里的消息，所以这里要重建 selected 和路径映射。
        if self.method == "bm25-scope-reply":
            original_query = f"{asking_user_id} {query}" if asking_user_id else query
            expanded, reply_pool = self.expand(original_query, content_scores, selected)
            selected = [self.by_id[h["message"]["id"]] for h in expanded]
            paths = {self.by_id[h["message"]["id"]]: h["reply_path"] for h in expanded if "reply_path" in h}
        # 反向索引记录 {支路名: {消息行号: 从 1 开始的名次}}，供每条最终命中查自己参加过哪些投票。
        positions = {name: {index: rank for rank, index in enumerate(order, 1)} for name, order in orders.items()}
        hits = []
        for index in selected:
            # message 回到可直接交给 QA 的原消息，score 是扩展前的 RRF 分。新引入的回复如未在
            # 任一支路，可显示 score=0、空 retrieval_sources，并由 reply_path 记录图上来源。
            hit = {"message": self.messages[index], "score": scores.get(index, 0.0),
                   "retrieval_sources": {name: ranks[index] for name, ranks in positions.items() if index in ranks}}
            if index in paths:
                hit["reply_path"] = paths[index]
            hits.append(hit)
        # 轨迹将内部行号转换为跨运行可核对的消息 ID。query_plan 记录触发线索，candidate_lists
        # 保存融合前的各路顺序，reply_pool 保存回复消融的候选池，诊断脚本可与 final_ids 对照。
        return hits, {
            "query_plan": plan,
            "candidate_lists": {name: [self.messages[i]["id"] for i in order] for name, order in orders.items()},
            "reply_pool": reply_pool,
        }

    def retrieve(self, query, top_k, *, asking_user_id=None):
        # runner 使用通用检索接口，只需命中列表给 QA。独立的检索分析调用者可一并取轨迹。
        return self.retrieve_with_trace(query, top_k, asking_user_id=asking_user_id)[0]
