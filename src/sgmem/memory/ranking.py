"""Export raw-message rankings and before-budget native memory candidates."""

import json
import os
import re
from contextlib import ExitStack
from math import isfinite
from numbers import Real
from pathlib import Path

from sgmem.core.constants import CANDIDATE_DEPTH, CONTEXT_BUDGET, TOP_K
from sgmem.core.io import record_manifest
from sgmem.core.query import build_catalog, build_query_plan, reciprocal_rank_fusion
from sgmem.core.retrieval import NativeRetriever, Retriever, TracedRetriever
from sgmem.core.text import content_text
from sgmem.memory.schema import public_questions, validate_native_units

METHODS = ("densex", "lightmem", "raptor", "hipporag2")
ABLATIONS = ("densex-sentences", "lightmem-pre", "raptor-leaf", "hipporag2-dpr")
CONTEXT_BASES = ("densex", "lightmem", "raptor")
CONTEXT_VIEWS = ("native", "raw-budget")
CONTEXT_METHODS = tuple(f"{method}-{view}" for method in CONTEXT_BASES for view in CONTEXT_VIEWS)


class PairedMemoryRetriever:
    def __init__(self, retriever: Retriever, sources, *, compare_metadata=True):
        self.domain = next(iter(sources))[0]
        self.retriever = retriever
        self.sources = {message["id"]: dict(message) for message in sources.values()}
        self.compare_metadata = compare_metadata
        if compare_metadata:
            self.catalog = build_catalog(self.sources.values())
            self.speakers = sorted(
                {message["speaker"] for message in self.sources.values() if message.get("speaker")}
            )
            self.roles = sorted({message["role"] for message in self.sources.values() if message.get("role")})

    def raw_candidates(self, question, asking_user_id=None):
        depth = min(CANDIDATE_DEPTH, len(self.sources))
        if isinstance(self.retriever, TracedRetriever):
            hits, native_trace = self.retriever.retrieve_with_trace(
                question, depth, asking_user_id=asking_user_id
            )
        else:
            hits, native_trace = self.retriever.retrieve(question, depth, asking_user_id=asking_user_id), {}
        if len(hits) != depth:
            raise ValueError(f"Expected {depth} raw candidates, received {len(hits)}")
        raw = {}
        for hit in hits:
            source = hit.get("message") if isinstance(hit, dict) else None
            message_id = source.get("id") if isinstance(source, dict) else None
            if (
                not isinstance(message_id, str)
                or message_id in raw
                or message_id not in self.sources
                or source != self.sources[message_id]
            ):
                raise ValueError(
                    f"Wrong-domain, duplicate, unknown or modified original source: {message_id!r}"
                )
            score = hit.get("score")
            if isinstance(score, bool) or not isinstance(score, Real) or not isfinite(score):
                raise ValueError(f"Invalid retrieval score for {message_id}")
            trace = {
                **hit.get("trace", {}),
                **{key: value for key, value in hit.items() if key not in {"message", "score", "trace"}},
            }
            raw[message_id] = {"message_id": message_id, "score": float(score), "trace": trace}

        ids = list(raw)
        base_trace = {
            "base_order": ids,
            "base_scores": {key: hit["score"] for key, hit in raw.items()},
            "retriever": native_trace,
        }
        return raw, base_trace

    def rank(self, question, asking_user_id=None):
        raw, base_trace = self.raw_candidates(question, asking_user_id)
        base = list(raw.values())[:TOP_K], base_trace
        if not self.compare_metadata:
            return (base,)

        plan = build_query_plan(question, self.catalog, self.speakers, self.roles, asking_user_id)
        groups = {item["name"] for item in plan["matched_names"] if item["field"] == "group"}
        named_fields = [
            (item["field"], item["name"]) for item in plan["matched_names"] if item["field"] != "group"
        ]
        speakers, roles = set(plan["speakers"]), set(plan["roles"])
        matched = []
        if groups or named_fields or speakers or roles:
            for position, message_id in enumerate(raw):
                message = self.sources[message_id]
                scope = (not groups or message.get("group") in groups) and (
                    len(groups) > 1
                    or not named_fields
                    or any(message.get(field) == name for field, name in named_fields)
                )
                actor = (
                    message.get("speaker") in speakers
                    if speakers
                    else not roles or message.get("role") in roles
                )
                if scope and actor:
                    matched.append(position)

        # RRF 按 1/(60 + 名次) 汇合基础与匹配子序列，同分按基础位置。无匹配时沿用基础分数和顺序。
        ids = list(raw)
        if matched:
            order, scores = reciprocal_rank_fusion({"base": range(len(ids)), "metadata": matched})
            # order 是融合后的“池内位置”序列，通过 ids[pos] 转回权威消息 ID。
            meta_scores = {ids[pos]: scores[pos] for pos in order}
        else:
            meta_scores = {message_id: hit["score"] for message_id, hit in raw.items()}
        meta_trace = {
            **base_trace,
            "metadata": {
                "triggered": bool(matched),
                "plan": plan,
                "matched_ids": [ids[pos] for pos in matched],
                "scores": meta_scores,
            },
        }
        meta = [dict(raw[key], score=meta_scores[key]) for key in list(meta_scores)[:TOP_K]]
        return base, (meta, meta_trace)


def _native_candidates(retriever: NativeRetriever, sources, domain, question, asking_user_id):
    hits = retriever.retrieve_native(question, CANDIDATE_DEPTH, asking_user_id=asking_user_id)
    if not 0 < len(hits) <= CANDIDATE_DEPTH:
        raise ValueError(f"Expected a nonempty native candidate pool of at most {CANDIDATE_DEPTH} units")
    originals = {source_id: source for (scope, source_id), source in sources.items() if scope == domain}
    validate_native_units(hits, originals, ordered=True)
    units, details = [], []
    for hit in hits:
        units.append(
            {
                "unit_id": hit["unit_id"],
                "text": hit["text"],
                "score": float(hit["score"]),
                "source_ids": list(hit["source_ids"]),
            }
        )
        extras = {key: hit[key] for key in ("layer", "children", "anchor_dia_id") if key in hit}
        if extras:
            details.append({"unit_id": hit["unit_id"], **extras})
    return units, {"unit_metadata": details}


def export_rankings(retriever, sources, questions, method, output, provenance, *, context_view=None):
    if method not in (*METHODS, *ABLATIONS):
        raise ValueError(f"Unknown memory method: {method}")
    domain = next(iter(sources))[0]
    if context_view is None:
        paired = PairedMemoryRetriever(retriever, sources, compare_metadata=method in METHODS)
        names = (method, f"{method}-meta") if paired.compare_metadata else (method,)
    else:
        if f"{method}-{context_view}" not in CONTEXT_METHODS:
            raise ValueError(f"Unsupported context view {context_view!r} for {method}")
        if context_view == "native" and not isinstance(retriever, NativeRetriever):
            raise ValueError("Native context export requires a native retriever")
        messages_sha = provenance.get("messages_sha256")
        if not isinstance(messages_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", messages_sha):
            raise ValueError("Context export requires the public source pack SHA-256")
        paired = (
            PairedMemoryRetriever(retriever, sources, compare_metadata=False)
            if context_view == "raw-budget"
            else None
        )
        names = (f"{method}-{context_view}",)
    questions = public_questions(questions, domain)
    output = Path(output)
    output.mkdir(parents=True)
    path = output / "manifest.json"
    keys = [
        {"domain": row["domain"], "category": row["category"], "question_id": row["id"]} for row in questions
    ]
    manifest = {
        **provenance,
        "schema_version": 1,
        "status": "incomplete",
        "domain": domain,
        "methods": list(names),
        "files": {name: f"{name}.jsonl" for name in names},
        "expected_queries": keys,
        "completed_queries": 0,
        "candidate_depth": CANDIDATE_DEPTH,
        "top_k": TOP_K,
    }
    if context_view is not None:
        manifest.update(top_k=None, context_budget=CONTEXT_BUDGET, context_view=context_view)
    with record_manifest(path, manifest):
        try:
            with ExitStack() as stack:
                handles = [
                    stack.enter_context((output / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n"))
                    for name in names
                ]
                for question, key in zip(questions, keys, strict=True):
                    query, asker = question["question"], question.get("asking_user_id")
                    if context_view == "native":
                        pairs = (_native_candidates(retriever, sources, domain, query, asker),)
                    elif context_view == "raw-budget":
                        raw, trace = paired.raw_candidates(query, asker)
                        units = [
                            {
                                "unit_id": source,
                                "text": content_text(paired.sources[source]),
                                "score": hit["score"],
                                "source_ids": [source],
                            }
                            for source, hit in raw.items()
                        ]
                        pairs = ((units, trace),)
                    else:
                        pairs = paired.rank(query, asker)
                    payloads = [
                        json.dumps(
                            {
                                **key,
                                "question": question["question"],
                                "asking_user_id": question.get("asking_user_id"),
                                "method": name,
                                "retrieval": hits,
                                "query_trace": trace,
                            },
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n"
                        for name, (hits, trace) in zip(names, pairs, strict=True)
                    ]
                    for handle, payload in zip(handles, payloads, strict=True):
                        handle.write(payload)
                        handle.flush()
                        os.fsync(handle.fileno())
                    manifest["completed_queries"] += 1
            manifest["status"] = "complete"
        except Exception as exc:
            manifest["error"] = str(exc)
            if isinstance(getattr(exc, "trace", None), dict):
                manifest["error_trace"] = exc.trace
            raise
    return manifest
