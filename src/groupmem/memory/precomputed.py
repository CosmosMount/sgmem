"""Validate a completed memory ranking and resolve its hits to benchmark messages."""
# Part 1 / Part 3 共用评测的离线排名入口。Part 3 方法在统一 QA 运行器中通过此处重用排名。

import hashlib
import json
from math import isfinite
from pathlib import Path

from groupmem.data import load_messages, load_questions
from groupmem.memory.ranking import ABLATIONS, CANDIDATE_DEPTH, CONTEXT_BUDGET, CONTEXT_METHODS, METHODS, public_sources
from groupmem.text import _content
from groupmem.runner import CATEGORIES, question_file


PRECOMPUTED_METHODS = tuple(name for method in METHODS for name in (method, f"{method}-meta")) + ABLATIONS + CONTEXT_METHODS
KEY_FIELDS = ("domain", "category", "question_id")
RANKING_FIELDS = {*KEY_FIELDS, "question", "asking_user_id", "method", "retrieval", "query_trace"}


def context_protocol(method):
    # run_local_baselines 和 runner 共同查询此函数。None 表示普通 K 条原消息，
    # 字典表示 native/raw-budget 条件；view 决定随后如何渲染，budget_tokens 决定截取。
    # 主比较按固定原消息条数消费结果。预算对照把截取推迟到实际 QA 提示的渲染阶段。
    if method in CONTEXT_METHODS:
        view = "raw-budget" if method.endswith("-raw-budget") else "native"
        return {"view": view, "budget_tokens": CONTEXT_BUDGET, "candidate_depth": CANDIDATE_DEPTH,
                "count": "rendered_prompt_delta"}
    return None


def _question_key(row, domain):
    if (not isinstance(row, dict) or row.get("domain") != domain
            or row.get("category") not in CATEGORIES or not isinstance(row.get("question_id"), str)
            or not row["question_id"]):
        raise ValueError(f"Invalid ranking question identity for {domain}")
    return tuple(row[field] for field in KEY_FIELDS)


def _source_digest(messages, domain):
    # Match prepare_memory_inputs.write_rows for the full ordered domain pack.
    digest = hashlib.sha256()
    for message in messages:
        text = json.dumps({"domain": domain, **message}, ensure_ascii=False, sort_keys=True)
        digest.update((text + "\n").encode("utf-8"))
    return digest.hexdigest()


def _resolve_hits(ranking, originals, top_k):
    # load_rankings 的 K 条原文分支：把磁盘 {message_id,score,trace} 转回
    # 在线检索器相同的 {message,score,trace}，evaluate_question 就无需知道排名来自离线文件。
    # 排名只声明命中的 ID。正文和元数据以基准原消息为准，拒绝重复、未知 ID 或不完整前 K。
    if not isinstance(ranking, list) or len(ranking) != min(top_k, len(originals)):
        raise ValueError("Precomputed ranking has the wrong number of raw source IDs")
    hits, seen = [], set()
    for hit in ranking:
        if not isinstance(hit, dict) or set(hit) != {"message_id", "score", "trace"}:
            raise ValueError("Precomputed hits must contain a raw source ID, score and trace")
        message_id, score = hit["message_id"], hit["score"]
        if not isinstance(message_id, str) or message_id not in originals or message_id in seen:
            raise ValueError(f"Unknown or repeated precomputed source ID: {message_id!r}")
        if type(score) not in (int, float) or not isfinite(score) or not isinstance(hit["trace"], dict):
            raise ValueError(f"Invalid precomputed score or trace for {message_id}")
        seen.add(message_id)
        hits.append({"message": originals[message_id], "score": score, "trace": hit["trace"]})
    return hits


def _validate_units(units, originals, *, raw):
    # load_rankings 的 token 预算分支；此处仅验证并原样返回单元，真正截取在 context.py。
    # 原生单元允许对应多条来源。原文预算组每单元恰好对应一条，且正文须与基准一致。
    if not isinstance(units, list) or not 1 <= len(units) <= CANDIDATE_DEPTH:
        raise ValueError("Invalid precomputed context candidate count")
    if raw and len(units) != min(CANDIDATE_DEPTH, len(originals)):
        raise ValueError("Raw budget ranking does not cover its candidate depth")
    seen = set()
    for unit in units:
        if not isinstance(unit, dict) or set(unit) != {"unit_id", "text", "score", "source_ids"}:
            raise ValueError("Invalid precomputed context unit fields")
        identifier, text, score, ids = (unit[field] for field in ("unit_id", "text", "score", "source_ids"))
        if not ((isinstance(identifier, str) and identifier.strip()) or (type(identifier) is int and identifier >= 0)):
            raise ValueError("Invalid precomputed context unit ID")
        if identifier in seen or not isinstance(text, str) or not text.strip() or type(score) not in (int, float) or not isfinite(score):
            raise ValueError(f"Repeated or invalid precomputed context unit: {identifier!r}")
        if (not isinstance(ids, list) or not ids or any(not isinstance(item, str) or item not in originals for item in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError(f"Unknown or invalid precomputed context source lineage: {identifier!r}")
        if raw and (ids != [identifier] or text != _content(originals[ids[0]])):
            # raw-budget 的 unit_id 必须就是唯一原消息 ID，正文也必须逐字匹配规范原文；
            # native 可由多条来源组成，不能套用这个一对一限制。
            raise ValueError(f"Raw budget unit differs from its original source: {identifier!r}")
        seen.add(identifier)
    return units


def load_rankings(directories, method, benchmark, expected, top_k):
    """Verify artifacts before QA and return hits keyed by immutable question identity."""
    # 上游 runner 给出 expected={(域,题型,题ID): 题目}。导出文件可以覆盖更多题，
    # 本函数核验整份声明内容，但只把当前分片需要的题目放入返回的 records。
    # 三个返回值依次是 qid->(hits,trace)、各域文件来源、token 预算需要的原消息包。
    # 每个所需领域只接受一个完成清单，校验方法、文件名及预算或 top-k 协议。
    if method not in PRECOMPUTED_METHODS:
        raise ValueError(f"Precomputed rankings are unsupported for {method}")
    needed_domains = {key[0] for key in expected}
    if not needed_domains:
        raise ValueError("No QA-selected questions for precomputed retrieval")
    context = context_protocol(method)
    records, provenance, sources_by_domain = {}, {}, {}
    for directory in directories:
        directory = Path(directory).resolve()
        manifest_path = directory / "manifest.json"
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        if (not isinstance(manifest, dict) or not isinstance(manifest.get("methods"), list)
                or not isinstance(manifest.get("domain"), str)):
            raise ValueError(f"Invalid ranking manifest: {manifest_path}")
        domain = manifest.get("domain")
        if method not in manifest["methods"] or domain not in needed_domains:
            continue
        if domain in provenance:
            raise ValueError(f"Multiple precomputed {method} artifacts for {domain}")
        if manifest.get("schema_version") != 1 or manifest.get("status") != "complete":
            raise ValueError(f"Precomputed ranking manifest is incomplete or unsupported: {manifest_path}")
        filename = f"{method}.jsonl"
        if not isinstance(manifest.get("files"), dict) or manifest["files"].get(method) != filename:
            raise ValueError(f"Precomputed ranking filename mismatch: {manifest_path}")
        if context is None and manifest.get("top_k") != top_k:
            raise ValueError(f"Precomputed ranking top-k mismatch: {manifest_path}")
        if context is not None and ("top_k" not in manifest or manifest["top_k"] is not None
                                    or manifest.get("context_view") != context["view"]
                                    or manifest.get("context_budget") != CONTEXT_BUDGET
                                    or manifest.get("candidate_depth") != CANDIDATE_DEPTH):
            raise ValueError(f"Precomputed context protocol mismatch: {manifest_path}")
        membership = manifest.get("expected_queries")
        if not isinstance(membership, list) or manifest.get("completed_queries") != len(membership):
            raise ValueError(f"Incomplete precomputed membership: {manifest_path}")
        declared = {_question_key(row, domain) for row in membership}
        # completed_queries 数量相等还不够：声明列表转 set 后变短说明同一题重复声明。
        if not declared or len(declared) != len(membership):
            raise ValueError(f"Duplicate or empty precomputed membership: {manifest_path}")

        # 从固定基准重建语料摘要和问题身份，避免把另一份语料或另一批措辞的排名混入。
        messages = load_messages(benchmark / "data/final" / domain / f"synthetic_domain_channels_rolevariants_{domain}.json")
        if not messages or _source_digest(messages, domain) != manifest.get("messages_sha256"):
            raise ValueError(f"Precomputed source digest differs from the benchmark corpus for {domain}")
        originals = {message["id"]: message for message in messages}
        if context is not None:
            sources_by_domain[domain] = public_sources({"domain": domain, **message} for message in messages)
        official = {(domain, category, row["id"]): row for category in {key[1] for key in declared}
                    for row in load_questions(question_file(benchmark, domain, category), domain, category)}
        ranking_path = directory / filename
        ranking_bytes = ranking_path.read_bytes()
        # 校验清单声明的每一行，仅把本次 QA 要用的问题加入回放映射。
        seen = set()
        for line in ranking_bytes.splitlines():
            row = json.loads(line)
            key = _question_key(row, domain)
            if key not in declared or key in seen or key not in official:
                raise ValueError(f"Undeclared, repeated or unknown precomputed question: {key}")
            selected = expected.get(key, official[key])
            # 题号相同但问题措辞/提问者改变，也可能改变排名；所以不能只按题号复用。
            # 非当前分片的题目依然对照 official 验证，而不是跳过它的有效性检查。
            if (set(row) != RANKING_FIELDS or row["method"] != method or not isinstance(row["query_trace"], dict)
                    or row["question"] != selected["question"] or row["asking_user_id"] != selected["asking_user_id"]):
                raise ValueError(f"Precomputed question wording, asker, method or fields differ: {key}")
            if context is None:
                hits = _resolve_hits(row["retrieval"], originals, top_k)
            else:
                hits = _validate_units(row["retrieval"], originals, raw=context["view"] == "raw-budget")
            if key in expected:
                records[key] = hits, row["query_trace"]
            seen.add(key)
        if seen != declared:
            # set 比较要求每个声明题目恰好有一行。与前面的重复检查结合，防止缺题被重复题抵消。
            raise ValueError(f"Precomputed rows do not match their manifest membership: {ranking_path}")
        provenance[domain] = {"manifest": str(manifest_path), "ranking": str(ranking_path),
                              "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                              "ranking_sha256": hashlib.sha256(ranking_bytes).hexdigest(),
                              "source_pack_sha256": manifest["messages_sha256"]}
    # 必须覆盖全部所选问题。缺题直接报错，避免后续只统计成功匹配的子集。
    if records.keys() != expected.keys():
        # 字典键视图按集合语义比较，不要求文件顺序一致；下游 runner 使用自己的固定题目顺序。
        missing = sorted(expected.keys() - records.keys())
        raise ValueError(f"Precomputed rankings omit {len(missing)} QA-selected questions, first: {missing[:3]}")
    return records, provenance, sources_by_domain
