"""Run content-only retrieval baselines with the GroupMemBench QA protocol."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from sgmem.core.constants import E5_MODEL
from sgmem.core.data import CATEGORIES, load_messages, load_questions, messages_file, question_file
from sgmem.core.io import (
    dir_lock,
    file_sha256,
    git_info,
    read_checkpoint,
    read_matching_manifest,
    write_json_atomic,
    write_jsonl_atomic,
)
from sgmem.core.llm import LocalClient
from sgmem.eval.qa import JudgeFailure, evaluate_question, summarize
from sgmem.memory.context import select_units
from sgmem.methods import build_retriever


@dataclass(kw_only=True)
class RunConfig:
    benchmark: str
    project_root: str
    output: str
    domains: list[str]
    categories: list[str]
    method: str
    base_url: str
    answer_model: str
    judge_model: str | None = None
    embedding_model: str = E5_MODEL
    embedding_revision: str | None = None
    device: str | None = None
    batch_size: int = 32
    top_k: int = 10
    timeout: float = 120
    limit: int | None = None
    split: str | None = None
    partition: str | None = None
    resume: bool = False
    precomputed: list[str] | None = None
    generation_config: dict | None = None
    model_provenance: dict | None = None


def make_split(benchmark: Path, domains: list[str], seed: int, dev_fraction: float) -> dict:
    """Deterministic question-level stratification; does not claim dialogue independence."""
    if not 0 < dev_fraction < 1:
        raise ValueError("dev fraction must be between 0 and 1")
    # 两部分共享历史对话；这是题目级留出，不能解释为独立对话间泛化。
    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"dev": [], "test": []}
    for domain in domains:
        for category in CATEGORIES:
            questions = load_questions(question_file(benchmark, domain, category), domain, category)
            if len(questions) < 2:
                raise ValueError(f"Need at least two questions for {domain}/{category}")
            ids = sorted(question["id"] for question in questions)
            rng.shuffle(ids)
            ndev = max(1, min(len(ids) - 1, round(len(ids) * dev_fraction)))
            for partition, selected in (("dev", ids[:ndev]), ("test", ids[ndev:])):
                splits[partition].extend(
                    {"domain": domain, "category": category, "id": qid} for qid in selected
                )
    return {"seed": seed, "dev_fraction": dev_fraction, "unit": "question", **splits}


def split_keys(path: Path, partition: str) -> set[tuple[str, str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    sets = {}
    for name in ("dev", "test"):
        rows = data[name]
        keys = [(row["domain"], row["category"], row["id"]) for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate question in split {name}")
        sets[name] = set(keys)
    if sets["dev"] & sets["test"]:
        raise ValueError("Development and test splits overlap")
    return sets["dev"] | sets["test"] if partition == "all" else sets[partition]


def _select_questions(args, benchmark):
    if bool(args.split) != bool(args.partition):
        raise ValueError("split and partition must be provided together")
    selected = split_keys(Path(args.split), args.partition) if args.split else None
    if len(set(args.domains)) != len(args.domains) or len(set(args.categories)) != len(args.categories):
        raise ValueError("Domains and categories must not be repeated")
    if args.top_k <= 0 or args.batch_size <= 0 or (args.limit is not None and args.limit <= 0):
        raise ValueError("top-k, batch-size and limit must be positive")
    if selected is not None:
        allowed = {(domain, category) for domain in args.domains for category in args.categories}
        selected = {key for key in selected if key[:2] in allowed}
        if not selected:
            raise ValueError("No split questions match the selected domains and categories")
    questions_by_cell = {
        (domain, category): load_questions(question_file(benchmark, domain, category), domain, category)
        for domain in args.domains
        for category in args.categories
    }
    if selected is not None:
        available = {
            (domain, category, question["id"])
            for (domain, category), questions in questions_by_cell.items()
            for question in questions
        }
        missing = selected - available
        if missing:
            raise ValueError(f"Split contains {len(missing)} question IDs absent from benchmark")

    for (domain, category), questions in questions_by_cell.items():
        if selected is not None:
            questions = [q for q in questions if (domain, category, q["id"]) in selected]
        questions_by_cell[domain, category] = questions[: args.limit] if args.limit is not None else questions
    expected = {(d, c, q["id"]): q for (d, c), qs in questions_by_cell.items() for q in qs}
    if not expected:
        raise ValueError("No questions selected")
    partition_by_id = {}
    if args.split:
        for partition in ("dev", "test"):
            partition_by_id.update({key: partition for key in split_keys(Path(args.split), partition)})
    return questions_by_cell, expected, partition_by_id


def _build_manifest(args, benchmark, questions_by_cell, expected, *, direct):
    agent_path = benchmark / "prompts/hipporag_agent_system.txt"
    judge_path = benchmark / "prompts/hipporag_judge_system.txt"
    agent_system = agent_path.read_text(encoding="utf-8").strip()
    judge_system = judge_path.read_text(encoding="utf-8").strip()
    inputs = [agent_path, judge_path]
    inputs += [messages_file(benchmark, domain) for domain in args.domains]
    inputs += [question_file(benchmark, d, c) for d, c in questions_by_cell]
    fingerprints = {str(p.relative_to(benchmark)): file_sha256(p) for p in inputs}
    if args.split:
        fingerprints["split"] = file_sha256(args.split)
    config = asdict(args)
    del config["resume"]
    for key in ("precomputed", "generation_config", "model_provenance"):
        if config[key] is None:
            del config[key]
    config["benchmark"] = str(benchmark)
    manifest = {
        "schema_version": 2,
        "config": config,
        "project_git": git_info(Path(args.project_root).resolve()),
        "benchmark_git": git_info(benchmark),
        "input_sha256": fingerprints,
        "evaluation": "GroupMemBench prompt and typed-summary protocol with local models",
    }
    replay = None
    context = None
    context_sources = {}
    if args.precomputed:
        from sgmem.memory.precomputed import context_protocol, load_rankings

        context = context_protocol(args.method)
        if context is not None:
            if not direct or args.base_url != "in-process":
                raise ValueError("Native context requires the in-process QA client")
            config["top_k"] = None
            manifest["context_protocol"] = context
        replay, provenance, context_sources = load_rankings(
            args.precomputed, args.method, benchmark, expected, args.top_k
        )
        # context_sources[domain] 保存权威原消息，用于稍后的 token 预算和来源核对。
        manifest["precomputed"] = provenance
        manifest["retrieval_timing"] = "Precomputed ranking lookup, excluding upstream retrieval"
    return manifest, (agent_system, judge_system), replay, context, context_sources


def _load_resume_state(output, manifest, expected, method, resume):
    index_times = {}
    records_by_id = {}
    if resume:
        previous = read_matching_manifest(
            output / "manifest.json",
            manifest,
            error="Resume rejected: configuration, source, or input fingerprint changed",
        )
        index_times = previous.get("index_seconds_by_domain", {})
        for record in read_checkpoint(output / "attempts.jsonl"):
            qid = (record["domain"], record["category"], record["question_id"])
            if qid not in expected or record["method"] != method:
                raise ValueError("Checkpoint contains a question outside this run")
            prior = records_by_id.get(qid)
            if prior and prior["status"] == "ok":
                raise ValueError("Checkpoint repeats a completed question")
            records_by_id[qid] = record
        manifest = previous
    else:
        output.mkdir(parents=True, exist_ok=False)
        manifest["started_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest.update(status="running", expected_questions=len(expected))
    write_json_atomic(output / "manifest.json", manifest)
    return manifest, records_by_id, index_times


def _score_attempt(q, record, retrieved, clients, prompts, context, sources):
    answer_client, judge_client = clients
    agent_system, judge_system = prompts
    documents = None
    if context is None:
        record["retrieval"] = retrieved
    else:
        documents, trace = select_units(
            q,
            retrieved,
            answer_client.tokenizer,
            agent_system,
            context["budget_tokens"],
            sources=sources,
            raw=context["view"] == "raw-budget",
        )
        record["context_trace"] = {**trace, "view": context["view"]}
        record["retrieval"] = retrieved[: len(documents)]
    audit_context = {key: record[key] for key in ("domain", "category", "question_id", "method", "attempt")}
    result = evaluate_question(
        q,
        retrieved,
        answer_client,
        judge_client,
        agent_system,
        judge_system,
        documents=documents,
        context=audit_context,
    )
    record.update(result)
    record["prediction"] = result["answer"]
    if context is not None:
        usage = result.get("answer_usage")
        if not isinstance(usage, dict) or usage.get("prompt_tokens") != trace["prompt_tokens"]:
            raise ValueError("Rendered context token count differs from actual answer prompt usage")


def _evaluate_domain(
    domain,
    args,
    benchmark,
    output,
    handle,
    questions_by_cell,
    expected,
    partition_by_id,
    records_by_id,
    index_times,
    clients,
    prompts,
    replay,
    context,
    context_sources,
):
    pending = {
        qid for qid in expected if qid[0] == domain and records_by_id.get(qid, {}).get("status") != "ok"
    }
    if not pending:
        return
    if replay is None:
        messages = load_messages(messages_file(benchmark, domain))
        index_started = time.perf_counter()
        retriever = build_retriever(
            args.method, messages, args.embedding_model, args.device, args.batch_size, args.embedding_revision
        )
        index_times[domain] = index_times.get(domain, 0) + time.perf_counter() - index_started
    for category in args.categories:
        questions = questions_by_cell[(domain, category)]
        for q in questions:
            qid = (domain, category, q["id"])
            if qid not in pending:
                continue
            record = {
                "domain": domain,
                "category": category,
                "question_id": q["id"],
                "method": args.method,
                "question": q["question"],
                "asking_user_id": q.get("asking_user_id"),
                "reference_answer": q["answer"],
            }
            if partition_by_id:
                record["partition"] = partition_by_id[qid]
            record["attempt"] = records_by_id.get(qid, {}).get("attempt", 0) + 1
            try:
                asker = q.get("asking_user_id") or ""
                retrieval_started = time.perf_counter()
                if replay is None:
                    retrieved = retriever.retrieve(q["question"], args.top_k, asking_user_id=asker)
                else:
                    retrieved, record["query_trace"] = replay[qid]
                record["retrieval_seconds"] = time.perf_counter() - retrieval_started
                _score_attempt(q, record, retrieved, clients, prompts, context, context_sources.get(domain))
                record["status"] = "ok"
            except JudgeFailure as exc:
                record.update(exc.partial)
                record["prediction"] = exc.partial["answer"]
                record["status"] = "error"
                record["error"] = str(exc)
            except (RuntimeError, ValueError, OSError, TimeoutError) as exc:
                record["status"] = "error"
                record["error"] = str(exc)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            records_by_id[qid] = record
            write_json_atomic(
                output / "progress.json",
                {
                    "expected": len(expected),
                    "recorded": len(records_by_id),
                    "completed": sum(r["status"] == "ok" for r in records_by_id.values()),
                    "last_question": list(qid),
                    "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            print(
                f"{domain}/{category}/{q['id']}: {record['status']} {record.get('judge_answer', '')}",
                flush=True,
            )
            if record["status"] == "error":
                raise RuntimeError(f"Model call failed for {qid}; fix the cause, then resume")


def _finalize_run(output, manifest, expected, records_by_id, index_times, started):
    records = [records_by_id[qid] for qid in expected if qid in records_by_id]
    manifest["status"] = (
        "complete"
        if len(records) == len(expected) and all(r["status"] == "ok" for r in records)
        else "incomplete"
    )
    manifest["index_seconds_by_domain"] = index_times
    manifest["wall_seconds"] = manifest.get("wall_seconds", 0) + time.perf_counter() - started
    manifest["question_ids"] = [
        {"domain": r["domain"], "category": r["category"], "id": r["question_id"]} for r in records
    ]
    write_jsonl_atomic(output / "predictions.jsonl", records)
    metrics = summarize(records)
    metrics["expected_questions"] = len(expected)
    metrics["complete"] = manifest["status"] == "complete"
    write_json_atomic(output / "metrics.json", metrics)
    write_json_atomic(output / "manifest.json", manifest)


def run(args: RunConfig, client_factory=None, *, stage_clients=None) -> Path:
    """Run one method over the selected questions and persist every attempt."""
    benchmark, output = Path(args.benchmark).resolve(), Path(args.output).resolve()
    resume = args.resume
    questions, expected, partitions = _select_questions(args, benchmark)
    manifest, prompts, replay, context, context_sources = _build_manifest(
        args,
        benchmark,
        questions,
        expected,
        direct=client_factory is not None or stage_clients is not None,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with dir_lock(output.with_name(output.name + ".lock")):
        manifest, records, index_times = _load_resume_state(output, manifest, expected, args.method, resume)
        started = time.perf_counter()
        try:
            if stage_clients is None:
                factory = client_factory or LocalClient
                key = os.environ.get("GROUPMEM_API_KEY") or os.environ.get("SGMEM_API_KEY")
                clients = (
                    factory(args.base_url, args.answer_model, timeout=args.timeout, api_key=key),
                    factory(
                        args.base_url,
                        args.judge_model or args.answer_model,
                        timeout=args.timeout,
                        api_key=key,
                    ),
                )
            else:
                clients = stage_clients
            if context is not None and not callable(getattr(clients[0], "tokenizer", None)):
                raise ValueError("Native context requires the in-process answer client tokenizer")
            with (output / "attempts.jsonl").open("a" if resume else "x", encoding="utf-8") as handle:
                for domain in args.domains:
                    _evaluate_domain(
                        domain,
                        args,
                        benchmark,
                        output,
                        handle,
                        questions,
                        expected,
                        partitions,
                        records,
                        index_times,
                        clients,
                        prompts,
                        replay,
                        context,
                        context_sources,
                    )
        finally:
            _finalize_run(output, manifest, expected, records, index_times, started)
    return output
