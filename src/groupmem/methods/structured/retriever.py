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
PERSON_CUE = re.compile(
    r"\b(?:(?:i (?:am )?|am i )(?:still )?(?:need|monitor|monitoring|watch|watching|prefer|proposed|suggested)"
    r"|my (?:(?:current|latest|open) )?(?:open item|item|risk|concern|preference|proposal|suggestion))\b"
)
CURRENT_CUE = re.compile(r"\b(?:current|updated|latest|most recent|still need)\b")
BACKGROUND_CUE = re.compile(r"\b(?:when incorporating|in light of|given that)\b", re.I)


def reciprocal_rank_fusion(orders):
    # BM25 和余弦分数量纲不同。RRF 只使用各支路从 1 开始的名次，等权累加
    # 1 / (60 + rank)。未出现的支路贡献零，同分按消息的输入行号排列。
    scores = {}
    for order in orders.values():
        for rank, index in enumerate(order, 1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (60 + rank)
    return sorted(scores, key=lambda index: (-scores[index], index)), scores


class StructuredRetriever(BM25ReplyRetriever):
    """Ablations share candidate generation and rank fusion; final passages stay raw."""

    def __init__(self, messages, method, *, dense=None):
        if method not in STRUCTURED_METHODS or method.startswith("hybrid") != (dense is not None):
            raise ValueError("Select a structured method, with a dense retriever only for hybrid methods")
        super().__init__(messages)
        self.method = method
        self.dense = dense
        # 目录用于名称匹配，字段数组按消息行对齐以构造布尔掩码。缺失元数据按空值处理，
        # Dense 候选根据唯一消息 ID 映射到这些行。
        self.by_id = {m["id"]: i for i, m in enumerate(messages)}
        self.catalog = build_catalog(messages)
        self.values = {field: np.array([m.get(field) or "" for m in messages], dtype=object)
                       for field in (*FIELDS, "speaker", "timestamp")}
        self.speakers = sorted(set(self.values["speaker"]) - {""})
        self.roles = sorted(set(self.values["role"]) - {""})
        if method == "bm25-fields":
            # 字段拼接消融把角色、群组、阶段和主题加入第二个 BM25 索引。
            # speaker 留给明确的目标识别，拼接后的副本只用于排序。
            indexed = [{**m, "content": _content(m) + "\n" + " ".join(
                normalize(m.get(field) or "") for field in FIELDS)} for m in messages]
            self.fields = BM25Retriever(indexed)

    def query_plan(self, question, asking_user_id=None):
        # 从公开问题抽取结构线索。先将 I'm 规范成 I am，人物识别只看首个已列出的
        # 从句连接词之前的文本；名称匹配和最新状态线索仍看完整问题。
        hints = query_hints(question, self.catalog, prefer_longest=True)
        text = normalize(re.sub(r"\bi['’]m\b", "I am", question, flags=re.I))
        subject_text = re.split(r"\b(?:after|before|while|if|because|although)\b", text, maxsplit=1)[0]

        def is_subject(name):
            name = re.escape(normalize(name))
            return re.search(r"\b(?:does|did|has|had|is|was|should) (?:the )?" + name + r"\b", subject_text)

        # 先识别列出的助动词后明确出现的成员或角色。没有显式成员时，只有匹配
        # 已列出的第一人称谓词且提问者出现在可见语料中，才把提问者当成目标成员。
        personal = asking_user_id in self.speakers and PERSON_CUE.search(subject_text)
        speakers = [s for s in self.speakers if is_subject(s)]
        if not speakers and personal:
            speakers = [asking_user_id]
        roles = [role for role in self.roles if is_subject(role)]
        # 范围支路仅用删去已匹配群组、阶段和主题名称后剩下的词重新排名，避免名称本身主导分数。
        content_query = text
        for entry in hints["matched_names"]:
            content_query = re.sub(r"\b" + re.escape(normalize(entry["name"])) + r"\b", " ", content_query)
        return {"matched_names": hints["matched_names"], "speakers": speakers, "roles": roles,
                "content_query": " ".join(content_query.split()),
                "current": bool(CURRENT_CUE.search(text))}

    def candidate_orders(self, question, top_k, *, asking_user_id=None):
        # 全库正文召回保留原问题和可选的提问者 ID 前缀。若 BM25 分词为空，则整题没有候选；
        # 查询有词但没有正文命中时，零分的全库基线候选仍可能进入融合。
        depth = max(DEPTH, top_k)
        original_query = f"{asking_user_id} {question}" if asking_user_id else question
        content_scores, content_order = self.rank_content(original_query, depth)
        plan = self.query_plan(question, asking_user_id)
        if not content_order:
            return {}, plan, content_scores
        if self.method == "bm25-fields":
            _, order = self.fields.rank_content(original_query, depth)
            return {"fields": order}, plan, content_scores
        orders = {"content": content_order}
        if self.dense is not None:
            hits = self.dense.retrieve(question, depth, asking_user_id=asking_user_id)
            orders["dense"] = [self.by_id[h["message"]["id"]] for h in hits]
        if self.method == "hybrid":
            return orders, plan, content_scores

        # 范围取命中的阶段和主题并集，两者都未命中时回退到群组名。若问题还明确了
        # 一个群组，进一步将范围限制在该群；多个显式群组时改用群组并集。
        names = [e for e in plan["matched_names"] if e["field"] != "group"] or plan["matched_names"]
        scope = np.zeros(len(self.messages), dtype=bool)
        for entry in names:
            scope |= self.values[entry["field"]] == entry["name"]
        groups = [e["name"] for e in plan["matched_names"] if e["field"] == "group"]
        if len(groups) == 1:
            scope &= np.isin(self.values["group"], groups)
        elif groups:
            # 跨群比较时，避免把某一问句的阶段条件套到其他群。
            scope = np.isin(self.values["group"], groups)
        # 支持人物线索的方法优先使用明确成员，角色仅在没有明确成员时生效。
        # 如果范围和人物各自都有匹配消息，就取交集，即使交集为空；否则用有匹配的一侧。
        actor = np.zeros(len(self.messages), dtype=bool)
        if self.method in PERSON_METHODS:
            actor = np.isin(self.values["speaker"], plan["speakers"]) if plan["speakers"] else np.isin(
                self.values["role"], plan["roles"])
        mask = scope & actor if scope.any() and actor.any() else scope | actor
        residual = plan["content_query"]
        # 剩余问题仍用全库索引计算 BM25，再应用元数据掩码和正分门槛。这一支路可召回
        # 两个正文列表之外的消息；没有合格的范围候选时，已有正文支路继续参与融合。
        if mask.any() and residual:
            scores = self.index.get_scores(_tokenize(residual))
            candidates = np.flatnonzero(mask & (scores > 0)).tolist()
            scoped = sorted(candidates, key=lambda i: (-scores[i], i))[:depth]
            if scoped:
                orders["scope"] = scoped
                # 时间消融仅在命中最新状态词时增加一条排序支路。已截断的范围候选中，
                # 有时间戳且正文分数达到范围首条一半的消息才按原始时间戳值降序排列。
                if self.method == "bm25-time" and plan["current"]:
                    recent = [i for i in scoped if self.values["timestamp"][i] and scores[i] >= scores[scoped[0]] / 2]
                    if recent:
                        orders["time"] = sorted(recent, key=lambda i: self.values["timestamp"][i], reverse=True)
        # focus 消融只识别指定的背景短语，截去该短语及后面的文本，再用前面的主问句
        # 生成一个正分的范围内词法排序。常规正文和范围支路继续参与 RRF。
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

        return orders, plan, content_scores

    def retrieve_with_trace(self, query, top_k, *, asking_user_id=None):
        """Return the actual ranking and its candidate lists without repeating an encoder call."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        orders, plan, content_scores = self.candidate_orders(query, top_k, asking_user_id=asking_user_id)
        ranked, scores = reciprocal_rank_fusion(orders)
        selected, paths, reply_pool = ranked[:top_k], {}, []
        # 只有回复消融在 RRF 截取前 K 后扩展同群回复，资格检查仍读取全库原查询 BM25 分。
        if self.method == "bm25-scope-reply":
            original_query = f"{asking_user_id} {query}" if asking_user_id else query
            expanded, reply_pool = self.expand(original_query, content_scores, selected)
            selected = [self.by_id[h["message"]["id"]] for h in expanded]
            paths = {self.by_id[h["message"]["id"]]: h["reply_path"] for h in expanded if "reply_path" in h}
        positions = {name: {index: rank for rank, index in enumerate(order, 1)} for name, order in orders.items()}
        hits = []
        for index in selected:
            # score 是扩展前的 RRF 分，retrieval_sources 记录每条命中在来源支路的名次。
            # 新扩展且不在任何支路中的回复分数为零，可由 reply_path 追踪来源。
            hit = {"message": self.messages[index], "score": scores.get(index, 0.0),
                   "retrieval_sources": {name: ranks[index] for name, ranks in positions.items() if index in ranks}}
            if index in paths:
                hit["reply_path"] = paths[index]
            hits.append(hit)
        # trace 保存这次实际使用的查询计划、各支路候选 ID 和回复候选池，供诊断重放。
        return hits, {
            "query_plan": plan,
            "candidate_lists": {name: [self.messages[i]["id"] for i in order] for name, order in orders.items()},
            "reply_pool": reply_pool,
        }

    def retrieve(self, query, top_k, *, asking_user_id=None):
        # Runner 取命中列表，诊断脚本可调用同一实现同时取得轨迹，无需再跑一次编码。
        return self.retrieve_with_trace(query, top_k, asking_user_id=asking_user_id)[0]
