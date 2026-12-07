"""GroupMemBench QA and judge protocol using a local OpenAI-compatible server."""

from __future__ import annotations

import re
from collections import defaultdict
from time import perf_counter

from sgmem.core import ChatClient
from sgmem.core.prompts import build_answer_prompt, format_message


class JudgeFailure(RuntimeError):
    """A judge call failed after an answer was produced."""

    def __init__(self, message: str, partial: dict):
        super().__init__(message)
        self.partial = partial


def extract_final(text: str) -> str:
    """Use the official baseline's final-line extraction."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.lower().startswith(("final:", "final answer:")):
            return line.split(":", 1)[1].strip()
    return lines[-1] if lines else text.strip()


def parse_judgment(text: str) -> bool | None:
    """Interpret the baseline judge's Correct/Incorrect judgment."""
    final = extract_final(text).lower()
    if "incorrect" in final or "wrong" in final or "not correct" in final:
        return False
    if "correct" in final:
        return True
    return None


def official_correct(judge_answer: str) -> bool:
    """Match the benchmark's category summary script, including strict matching."""
    return re.sub(r"[^a-zA-Z]+", "", judge_answer or "").lower() == "correct"


def evaluate_question(
    question: dict,
    retrieved: list[dict],
    answer_client: ChatClient,
    judge_client: ChatClient,
    agent_system: str,
    judge_system: str,
    *,
    documents: list[str] | None = None,
    context: dict | None = None,
) -> dict:
    """Apply the official prompt layout and judge to one already-retrieved question."""
    if documents is None:
        docs = [format_message(item["message"]) for item in retrieved]
    elif not isinstance(documents, list) or not all(isinstance(document, str) for document in documents):
        raise ValueError("documents must be a list of already rendered strings")
    else:
        docs = list(documents)
    answer_prompt = build_answer_prompt(question, docs)
    start = perf_counter()
    completion = answer_client.complete(agent_system, answer_prompt, max_tokens=512, context=context)
    answer_seconds = perf_counter() - start
    answer = extract_final(completion.text)
    judge_prompt = (
        f"Question:\n{question['question']}\n\n"
        f"Gold Answer:\n{question['answer']}\n\n"
        f"Agent Answer:\n{answer}\n"
    )
    start = perf_counter()
    try:
        judgment = judge_client.complete(judge_system, judge_prompt, max_tokens=256, context=context)
    except (RuntimeError, ValueError, OSError, TimeoutError) as exc:
        raise JudgeFailure(
            str(exc),
            {
                "answer": answer,
                "agent_output": completion.text,
                "retrieved_docs": docs,
                "answer_seconds": answer_seconds,
                "answer_usage": completion.usage,
                "answer_finish_reason": completion.finish_reason,
            },
        ) from exc
    judge_seconds = perf_counter() - start
    judge_answer = extract_final(judgment.text)
    return {
        "answer": answer,
        "agent_output": completion.text,
        "judge_output": judgment.text,
        "judge_answer": judge_answer,
        "correct": parse_judgment(judge_answer),
        "official_correct": official_correct(judge_answer),
        "retrieved_docs": docs,
        "answer_seconds": answer_seconds,
        "judge_seconds": judge_seconds,
        "answer_usage": completion.usage,
        "judge_usage": judgment.usage,
        "answer_finish_reason": completion.finish_reason,
        "judge_finish_reason": judgment.finish_reason,
    }


def summarize(records: list[dict]) -> dict:
    """Count unclear judgments as misses, as in the official typed summary.

    API failures are reported separately; accuracy is unavailable until they are
    resolved so missing model calls cannot silently become wrong answers.
    """

    def aggregate(items: list[dict]) -> dict:
        failed = sum(item.get("status") == "error" for item in items)
        completed = [item for item in items if item.get("status") != "error"]
        unclear = sum(parse_judgment(item.get("judge_answer", "")) is None for item in completed)
        correct = sum(official_correct(item.get("judge_answer", "")) for item in completed)
        total = len(items)
        return {
            "total": total,
            "completed": len(completed),
            "errors": failed,
            "unclear": unclear,
            "correct": correct,
            "truncated_answers": sum(item.get("answer_finish_reason") == "length" for item in items),
            "truncated_judgments": sum(item.get("judge_finish_reason") == "length" for item in items),
            "accuracy": correct / total if total and not failed else None,
        }

    # 同一批记录分别按题型、领域、dev/test 归属统计，避免混用不同分母。
    groups = defaultdict(list)
    domains = defaultdict(list)
    partitions = defaultdict(list)
    for record in records:
        groups[record["category"]].append(record)
        if "domain" in record:
            domains[record["domain"]].append(record)
        if record.get("partition"):
            partitions[record["partition"]].append(record)
    return {
        "overall": aggregate(records),
        "by_category": {name: aggregate(items) for name, items in groups.items()},
        "by_domain": {name: aggregate(items) for name, items in domains.items()},
        "by_partition": {
            name: {
                "overall": aggregate(items),
                "by_category": {
                    category: aggregate([r for r in items if r["category"] == category])
                    for category in sorted({r["category"] for r in items})
                },
            }
            for name, items in partitions.items()
        },
        "by_domain_and_category": {
            domain: {
                category: aggregate([r for r in items if r["category"] == category])
                for category in sorted({r["category"] for r in items})
            }
            for domain, items in domains.items()
        },
    }
