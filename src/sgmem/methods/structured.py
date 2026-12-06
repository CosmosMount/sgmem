"""Small, fixed retrieval comparisons using public conversation metadata."""

import re

import numpy as np

from sgmem.core.query import build_catalog, build_query_plan, normalize, reciprocal_rank_fusion
from sgmem.core.text import content_text, format_query, tokenize
from sgmem.methods.bm25 import BM25Retriever
from sgmem.methods.reply import BM25ReplyRetriever

STRUCTURED_METHODS = (
    "bm25-fields",
    "bm25-scope",
    "bm25-person",
    "bm25-time",
    "hybrid",
    "hybrid-meta",
    "bm25-scope-reply",
    "bm25-focus",
)

DEPTH = 50
FIELDS = ("role", "group", "phase_name", "topic")
BRANCHES = {
    "bm25-fields": {"fields"},
    "bm25-scope": {"scope"},
    "bm25-person": {"scope", "person"},
    "bm25-time": {"scope", "person", "time"},
    "hybrid": {"dense"},
    "hybrid-meta": {"dense", "scope", "person"},
    "bm25-scope-reply": {"scope", "reply"},
    "bm25-focus": {"scope", "focus"},
}
BACKGROUND_CUE = re.compile(r"\b(?:when incorporating|in light of|given that)\b", re.I)


class StructuredRetriever(BM25ReplyRetriever):
    """Ablations share candidate generation and rank fusion; final passages stay raw."""

    def __init__(self, messages, method, *, dense=None):
        # 检查二者是否对应后，从父类取得全库正文 BM25、同群回复图和原始消息列表。
        if method not in BRANCHES or ("dense" in BRANCHES[method]) != (dense is not None):
            raise ValueError("Select a structured method, with a dense retriever only for hybrid methods")
        super().__init__(messages)
        self.method = method
        self.branches = BRANCHES[method]
        self.dense = dense
        self.by_id = {m["id"]: i for i, m in enumerate(messages)}
        self.catalog = build_catalog(messages)
        self.values = {
            field: np.array([m.get(field) or "" for m in messages], dtype=object)
            for field in (*FIELDS, "speaker", "timestamp")
        }
        self.speakers = sorted(set(self.values["speaker"]) - {""})
        self.roles = sorted(set(self.values["role"]) - {""})
        if "fields" in self.branches:
            indexed = [
                {
                    **m,
                    "content": content_text(m)
                    + "\n"
                    + " ".join(normalize(m.get(field) or "") for field in FIELDS),
                }
                for m in messages
            ]
            self.fields = BM25Retriever(indexed)

    def candidate_orders(self, question, top_k, *, asking_user_id=None):
        depth = max(DEPTH, top_k)
        original_query = format_query(question, asking_user_id)
        content_scores, content_order = self.rank_content(original_query, depth)
        plan = build_query_plan(question, self.catalog, self.speakers, self.roles, asking_user_id)
        # 全零分数组仍会产生按原始顺序排列的候选，后续可继续融合其他支路。
        if not content_order:
            return {}, plan, content_scores
        if "fields" in self.branches:
            _, order = self.fields.rank_content(original_query, depth)
            return {"fields": order}, plan, content_scores
        orders = {"content": content_order}
        if "dense" in self.branches:
            hits = self.dense.retrieve(question, depth, asking_user_id=asking_user_id)
            orders["dense"] = [self.by_id[h["message"]["id"]] for h in hits]
        if "scope" not in self.branches:
            return orders, plan, content_scores

        names = [e for e in plan["matched_names"] if e["field"] != "group"] or plan["matched_names"]
        scope = np.zeros(len(self.messages), dtype=bool)
        for entry in names:
            scope |= self.values[entry["field"]] == entry["name"]
        groups = [e["name"] for e in plan["matched_names"] if e["field"] == "group"]
        if len(groups) == 1:
            scope &= np.isin(self.values["group"], groups)
        elif groups:
            scope = np.isin(self.values["group"], groups)
        actor = np.zeros(len(self.messages), dtype=bool)
        if "person" in self.branches:
            actor = (
                np.isin(self.values["speaker"], plan["speakers"])
                if plan["speakers"]
                else np.isin(self.values["role"], plan["roles"])
            )
        mask = scope & actor if scope.any() and actor.any() else scope | actor
        residual = plan["content_query"]
        if mask.any() and residual:
            scores = self.index.get_scores(tokenize(residual))
            candidates = np.flatnonzero(mask & (scores > 0)).tolist()
            # 范围支路也按词法分降序、同分按行号，最多 depth 条。无候选则不追加此路。
            scoped = sorted(candidates, key=lambda i: (-scores[i], i))[:depth]
            if scoped:
                orders["scope"] = scoped
                if "time" in self.branches and plan["current"]:
                    recent = [
                        i
                        for i in scoped
                        if self.values["timestamp"][i] and scores[i] >= scores[scoped[0]] / 2
                    ]
                    if recent:
                        orders["time"] = sorted(
                            recent, key=lambda i: self.values["timestamp"][i], reverse=True
                        )
        if "focus" in self.branches and names:
            focus = BACKGROUND_CUE.split(question, maxsplit=1)[0].strip()
            if focus != question.strip():
                focus = normalize(focus)
                for entry in names:
                    focus = re.sub(r"\b" + re.escape(normalize(entry["name"])) + r"\b", " ", focus)
                scores = self.index.get_scores(tokenize(focus))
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
        if "reply" in self.branches:
            original_query = format_query(query, asking_user_id)
            expanded, reply_pool = self.expand(original_query, content_scores, selected)
            selected = [self.by_id[h["message"]["id"]] for h in expanded]
            paths = {self.by_id[h["message"]["id"]]: h["reply_path"] for h in expanded if "reply_path" in h}
        positions = {
            name: {index: rank for rank, index in enumerate(order, 1)} for name, order in orders.items()
        }
        hits = []
        for index in selected:
            hit = {
                "message": self.messages[index],
                "score": scores.get(index, 0.0),
                "retrieval_sources": {
                    name: ranks[index] for name, ranks in positions.items() if index in ranks
                },
            }
            if index in paths:
                hit["reply_path"] = paths[index]
            hits.append(hit)
        return hits, {
            "query_plan": plan,
            "candidate_lists": {
                name: [self.messages[i]["id"] for i in order] for name, order in orders.items()
            },
            "reply_pool": reply_pool,
        }

    def retrieve(self, query, top_k, *, asking_user_id=None):
        return self.retrieve_with_trace(query, top_k, asking_user_id=asking_user_id)[0]
