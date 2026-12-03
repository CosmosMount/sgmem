"""Export raw-message rankings and before-budget native memory candidates."""
# Part 3 排名导出。统一候选和证据的接口，使主比较沿用 Part 1 基线的原消息协议。

from contextlib import ExitStack
import json
from math import isfinite
from numbers import Real
import os
from pathlib import Path
import re

from groupmem.memory.sources import source_digest, public_sources, public_questions
from groupmem.methods.structured.query import build_catalog
from groupmem.text import _content
from groupmem.runner import write_json
from groupmem.methods.structured.retriever import StructuredRetriever, reciprocal_rank_fusion


# 主方法共用 50 条原消息候选和前 10 条 QA 证据。预算对照使用 3500 个证据 token。
METHODS = ("densex", "lightmem", "raptor", "hipporag2")
ABLATIONS = ("densex-sentences", "lightmem-pre", "raptor-leaf", "hipporag2-dpr")
CONTEXT_BASES = ("densex", "lightmem", "raptor")
CONTEXT_VIEWS = ("native", "raw-budget")
CONTEXT_METHODS = tuple(f"{method}-{view}" for method in CONTEXT_BASES for view in CONTEXT_VIEWS)
CONTEXT_BUDGET = 3500
CANDIDATE_DEPTH, TOP_K = 50, 10
SENTENCE_END = re.compile(r"[.!?]+[\"”'’)\]]*(?=\s|$)")
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "fig", "dept", "e.g", "i.e"}


def sentence_records(messages):
    """Produce deterministic sentence units with the same parent IDs as Dense X."""
    # 切句消融只改变单元构造，后续沿用 Dense X 的编码、父消息聚合及来源校验。
    # 常见缩写与首字母缩写的句点保留在句中，重复单元只在同一条消息内折叠。
    records = []
    for message in messages:
        text = _content(message)
        start, units = 0, []
        for boundary in SENTENCE_END.finditer(text):
            stem = re.search(r"[a-zA-Z]+(?:\.[a-zA-Z]+)*$", text[start:boundary.start()])
            word = stem[0] if stem else ""
            if boundary[0] == "." and (word.lower() in ABBREVIATIONS or re.fullmatch(r"(?:[A-Z]\.)*[A-Z]", word)):
                continue
            units.append(text[start:boundary.end()].strip())
            start = boundary.end()
        units.append(text[start:].strip())
        units = list(dict.fromkeys(unit for unit in units if unit))
        records.append({"domain": message["domain"], "message_id": message["id"],
                        "source_sha256": source_digest(message), "units": units, "status": "ok", "reason": None,
                        "raw_output": json.dumps(units, ensure_ascii=False),
                        "input_tokens": 0, "tokenized_input_tokens": 0, "output_tokens": 0, "seconds": 0})
    return records




class PairedMemoryRetriever:
    # The public query resolver needs only this catalog and these names, not a BM25 index.
    # 借用的是普通实例方法：调用 self.query_plan 时 self 仍是本类对象。
    # 该方法只访问 catalog/speakers/roles，故 __init__ 提供这些字段就能复用查询解析，
    # 不会顺带创建 StructuredRetriever 的 BM25 索引或执行它的全库召回。
    query_plan = StructuredRetriever.query_plan

    def __init__(self, retriever, sources, *, compare_metadata=True):
        self.domain = next(iter(sources))[0]
        self.retriever = retriever
        self.sources = {message["id"]: dict(message) for message in sources.values()}
        self.compare_metadata = compare_metadata
        if compare_metadata:
            self.catalog = build_catalog(self.sources.values())
            self.speakers = sorted({message["speaker"] for message in self.sources.values() if message.get("speaker")})
            self.roles = sorted({message["role"] for message in self.sources.values() if message.get("role")})

    def raw_candidates(self, question, asking_user_id=None):
        # 上游是 rank 或 export_rankings 的 raw-budget 分支；底层方法已把记忆投影回原消息。
        # 返回 (按排名插入的 ID->命中字典, 基础轨迹)，供基础/元数据条件共享同一次检索。
        # 方法必须投影到完整的唯一原消息候选池，且返回内容与公开源包严格一致。
        # 保留顺序、分数与方法轨迹，以便重建重排前的输入并定位某个命中来自哪种记忆。
        depth = min(CANDIDATE_DEPTH, len(self.sources))
        if hasattr(self.retriever, "retrieve_with_trace"):
            hits, native_trace = self.retriever.retrieve_with_trace(question, depth, asking_user_id=asking_user_id)
        else:
            hits, native_trace = self.retriever.retrieve(question, depth, asking_user_id=asking_user_id), {}
        if len(hits) != depth:
            raise ValueError(f"Expected {depth} raw candidates, received {len(hits)}")
        raw = {}
        for hit in hits:
            source = hit.get("message") if isinstance(hit, dict) else None
            message_id = source.get("id") if isinstance(source, dict) else None
            if (not isinstance(message_id, str) or message_id in raw or message_id not in self.sources
                    or source != self.sources[message_id]):
                raise ValueError(f"Wrong-domain, duplicate, unknown or modified original source: {message_id!r}")
            # 不只检查 ID 存在，还要求整条 source 与公开包相等，防止把生成摘要塞进原文条件。
            score = hit.get("score")
            if isinstance(score, bool) or not isinstance(score, Real) or not isfinite(score):
                raise ValueError(f"Invalid retrieval score for {message_id}")
            trace = {**hit.get("trace", {}), **{key: value for key, value in hit.items()
                                              if key not in {"message", "score", "trace"}}}
            raw[message_id] = {"message_id": message_id, "score": float(score), "trace": trace}

        ids = list(raw)
        base_trace = {"base_order": ids, "base_scores": {key: hit["score"] for key, hit in raw.items()},
                      "retriever": native_trace}
        return raw, base_trace

    def rank(self, question, asking_user_id=None):
        # export_rankings 调用此函数；返回若干 (hits, trace) 二元组。
        # 主方法返回基础与元数据两组，消融 compare_metadata=False 时只返回基础一组。
        raw, base_trace = self.raw_candidates(question, asking_user_id)
        # 逗号创建 tuple：base=(基础前十列表, 基础轨迹)，并非给两个变量分别赋值。
        # dict 的插入顺序来自底层检索排序；不能在这里按 ID 排序，否则会改动基线。
        base = list(raw.values())[:TOP_K], base_trace
        if not self.compare_metadata:
            return (base,)

        # 将群组、阶段或主题约束与人物约束相交，只在现有原消息池内筛选。
        # 多个显式群组时，范围由群组集合决定。人物约束优先匹配识别到的说话者，其次是角色。
        plan = self.query_plan(question, asking_user_id)
        groups = {item["name"] for item in plan["matched_names"] if item["field"] == "group"}
        named_fields = [(item["field"], item["name"]) for item in plan["matched_names"] if item["field"] != "group"]
        speakers, roles = set(plan["speakers"]), set(plan["roles"])
        matched = []
        if groups or named_fields or speakers or roles:
            for position, message_id in enumerate(raw):
                message = self.sources[message_id]
                # 未指定条件等价于“不限制”。多个明确群组时忽略局部阶段/主题条件，
                # 以免某一群的阶段名把跨群比较的另一群全部过滤掉。
                scope = (not groups or message.get("group") in groups) and (
                    len(groups) > 1 or not named_fields or any(message.get(field) == name for field, name in named_fields))
                actor = (message.get("speaker") in speakers if speakers else
                         not roles or message.get("role") in roles)
                if scope and actor:
                    # matched 保存候选池里的整数位置，不是消息 ID，也不是全语料的下标。
                    # 此处只过滤、不重排，因此结构支路保留基础相关性的先后顺序。
                    matched.append(position)

        # RRF 按 1/(60 + 名次) 汇合基础与匹配子序列，同分按基础位置。无匹配时沿用基础分数和顺序。
        ids = list(raw)
        if matched:
            # 教学例：base=[0,1,2]，matched=[2] 时，位置2同时得到 base 第3名和
            # metadata 第1名两票：1/63+1/61；这解释了池内消息为什么可能升到前面。
            order, scores = reciprocal_rank_fusion({"base": range(len(ids)), "metadata": matched})
            # order 是融合后的“池内位置”序列，通过 ids[pos] 转回权威消息 ID。
            meta_scores = {ids[pos]: scores[pos] for pos in order}
        else:
            meta_scores = {message_id: hit["score"] for message_id, hit in raw.items()}
        meta_trace = {**base_trace, "metadata": {"triggered": bool(matched), "plan": plan,
                      "matched_ids": [ids[pos] for pos in matched], "scores": meta_scores}}
        meta = [dict(raw[key], score=meta_scores[key]) for key in list(meta_scores)[:TOP_K]]
        # meta 的 score 在触发时是 RRF 分数，base 的 score 是方法原分数；
        # 原分数仍在 base_trace['base_scores']，不能把二者数值差当作相似度提升。
        return base, (meta, meta_trace)


def _native_candidates(retriever, method, sources, domain, question, asking_user_id):
    # export_rankings(native) 的适配层：把各方法不同命名的单元 ID 转成统一 unit_id。
    # 输出最多 50 个带 text/source_ids 的单元，QA 实际用多少由 context.select_units 决定。
    # 统一命题、树节点及事实的 ID 和来源结构。RAPTOR 在这里关闭自身节点文本预算，
    # 由共用 QA 渲染步骤计算包括包装文本在内的实际证据开销。
    if method == "raptor":
        hits = retriever.retrieve_nodes(question, CANDIDATE_DEPTH, asking_user_id=asking_user_id,
                                        max_context_tokens=None)
        id_field = "node_id"
    else:
        hits = retriever.retrieve_native(question, CANDIDATE_DEPTH, asking_user_id=asking_user_id)
        id_field = "id" if method == "lightmem" else "unit_id"
    if not 0 < len(hits) <= CANDIDATE_DEPTH:
        raise ValueError("Expected a nonempty native candidate pool of at most 50 units")
    seen, units, details = set(), [], []
    for hit in hits:
        if not isinstance(hit, dict):
            raise ValueError("Expected a native memory unit object")
        identifier, text, score, source_ids = (hit.get(key) for key in (id_field, "text", "score", "source_ids"))
        if not ((isinstance(identifier, str) and identifier.strip()) or (type(identifier) is int and identifier >= 0)):
            raise ValueError("Invalid native unit ID")
        if identifier in seen or not isinstance(text, str) or not text.strip():
            raise ValueError(f"Duplicate native ID or invalid text: {identifier!r}")
        if (isinstance(score, bool) or not isinstance(score, Real) or not isfinite(score)
                or (units and score > units[-1]["score"])):
            # 只检查分数非递增，允许同分；bool 虽是 Python 数字子类，也不能充当检索分数。
            raise ValueError(f"Invalid native score or ranking order for unit {identifier!r}")
        if (not isinstance(source_ids, list) or not source_ids
                or any(not isinstance(source, str) or (domain, source) not in sources for source in source_ids)
                or len(set(source_ids)) != len(source_ids)):
            raise ValueError(f"Unknown, duplicate or wrong-domain source lineage for native unit {identifier!r}")
        seen.add(identifier)
        units.append({"unit_id": identifier, "text": text, "score": float(score), "source_ids": list(source_ids)})
        extras = {key: hit[key] for key in ("layer", "children", "anchor_dia_id") if key in hit}
        if extras:
            details.append({"unit_id": identifier, **extras})
    return units, {"unit_metadata": details}


def export_rankings(retriever, sources, questions, method, output, provenance, *, context_view=None):
    # 调用链：scripts/retrieve_memories.py -> 本函数 -> 方法检索/配对重排 -> JSONL。
    # 这些 JSONL 后由 precomputed.load_rankings 核对，再送入 runner；此函数不做 QA 或 judge。
    # 主方法为每题成对写出基础与元数据结果。消融只输出自身。预算对照只导出候选。
    if method not in (*METHODS, *ABLATIONS):
        raise ValueError(f"Unknown memory method: {method}")
    domain = next(iter(sources))[0]
    if context_view is None:
        paired = PairedMemoryRetriever(retriever, sources, compare_metadata=method in METHODS)
        names = (method, f"{method}-meta") if paired.compare_metadata else (method,)
    else:
        if f"{method}-{context_view}" not in CONTEXT_METHODS:
            raise ValueError(f"Unsupported context view {context_view!r} for {method}")
        messages_sha = provenance.get("messages_sha256")
        if not isinstance(messages_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", messages_sha):
            raise ValueError("Context export requires the public source pack SHA-256")
        paired = PairedMemoryRetriever(retriever, sources, compare_metadata=False) if context_view == "raw-budget" else None
        names = (f"{method}-{context_view}",)
    questions = public_questions(questions, domain)
    output = Path(output)
    output.mkdir(parents=True)
    path = output / "manifest.json"
    keys = [{"domain": row["domain"], "category": row["category"], "question_id": row["id"]} for row in questions]
    # 完成清单提前声明题目全集。completed_queries 计“题”，不是多条件输出的 JSONL 行数。
    manifest = {**provenance, "schema_version": 1, "status": "incomplete", "domain": domain,
                "methods": list(names), "files": {name: f"{name}.jsonl" for name in names},
                "expected_queries": keys, "completed_queries": 0, "candidate_depth": CANDIDATE_DEPTH, "top_k": TOP_K}
    if context_view is not None:
        manifest.update(top_k=None, context_budget=CONTEXT_BUDGET, context_view=context_view)
    # 先写出问题全集与未完成清单。每题各输出都落盘后才增加计数，完整运行才标记完成。
    write_json(path, manifest)
    try:
        with ExitStack() as stack:
            handles = [stack.enter_context((output / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n"))
                       for name in names]
            for question, key in zip(questions, keys, strict=True):
                query, asker = question["question"], question.get("asking_user_id")
                if context_view == "native":
                    pairs = (_native_candidates(retriever, method, sources, domain, query, asker),)
                elif context_view == "raw-budget":
                    # 沿用方法的原消息排名，每条候选恰好回指一个原消息 ID。
                    raw, trace = paired.raw_candidates(query, asker)
                    units = [{"unit_id": source, "text": _content(paired.sources[source]), "score": hit["score"],
                              "source_ids": [source]} for source, hit in raw.items()]
                    pairs = ((units, trace),)
                else:
                    pairs = paired.rank(query, asker)
                payloads = [json.dumps({**key, "question": question["question"],
                            "asking_user_id": question.get("asking_user_id"), "method": name,
                            "retrieval": hits, "query_trace": trace}, ensure_ascii=False, allow_nan=False) + "\n"
                            for name, (hits, trace) in zip(names, pairs, strict=True)]
                # strict=True 要求方法名与返回组数对应；allow_nan=False 拒绝 JSON 中的 NaN。
                # 先构造本题所有条件，再依次写出；中途失败会留下 incomplete 清单，加载端会拒绝。
                for handle, payload in zip(handles, payloads, strict=True):
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                manifest["completed_queries"] += 1
        manifest["status"] = "complete"
    except Exception as exc:
        # 图查询的识别错误可附带模型响应轨迹。保留失败状态供评测入口拒绝未完成产物。
        manifest["error"] = str(exc)
        if isinstance(getattr(exc, "trace", None), dict):
            manifest["error_trace"] = exc.trace
        raise
    finally:
        write_json(path, manifest)
    return manifest
