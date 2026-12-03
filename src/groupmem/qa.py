"""GroupMemBench QA and judge protocol using a local OpenAI-compatible server."""

# Part 1 / Part 3 共用的问答与评分协议，也是 Part 2 定位错误的边界。
# 检索命中 -> 格式化上下文 -> QA 回答 -> judge 对照参考答案 -> 分组统计。
# 回答模型的提示由 build_answer_prompt 构造，参考答案仅在 judge_prompt 中加入。

from __future__ import annotations

import html
import json
import re
from collections import defaultdict
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class JudgeFailure(RuntimeError):
    """A judge call failed after an answer was produced."""

    def __init__(self, message: str, partial: dict):
        super().__init__(message)
        # judge 出错时保存已经生成的回答和用量，供 runner 写入失败尝试记录。
        self.partial = partial


class LocalClient:
    """Minimal client for a locally hosted chat-completions endpoint."""

    def __init__(self, base_url: str, model: str, timeout: float = 120,
                 temperature: float = 0.2, api_key: str | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.api_key = api_key
        self.last_usage = None
        self.last_finish_reason = None

    def complete(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.url, data=json.dumps(payload).encode("utf-8"),
                          headers=headers, method="POST")
        # 每次清空状态，保证这次网络失败时不会误用上一次调用的 token/结束原因。
        self.last_usage = None
        self.last_finish_reason = None
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"Chat completion failed with HTTP status {exc.code}") from exc
        except URLError as exc:
            raise RuntimeError(f"Chat completion connection failed: {exc.reason}") from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Chat completion response has no message content") from exc
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Chat completion response has empty message content")
        self.last_usage = data.get("usage")
        self.last_finish_reason = data["choices"][0].get("finish_reason")
        return content


def format_message(message: dict) -> str:
    """Match the baseline's passage header for the project message schema."""
    # 基线检索正文后也会把这些元数据交给 QA。Part 3 的区别在于
    # 检索/排序阶段就利用结构，而非仅在这里给最终上下文加标签。
    tags = [f"user={message.get('speaker') or '?'}"]
    for key, label in (("role", "speaker_role"), ("group", "channel"),
                       ("phase_name", "phase_name"), ("topic", "topic"),
                       ("timestamp", "timestamp"), ("reply_to", "reply_to"),
                       ("id", "msg_node")):
        value = message.get(key)
        if value not in (None, ""):
            tags.append(f"{label}={value}")
    body = message.get("content", "")
    body = html.unescape(body).strip() if isinstance(body, str) else ""
    return f"[{' / '.join(tags)}]\n{body}".strip()


def extract_final(text: str) -> str:
    """Use the official baseline's final-line extraction."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # 从后向前找最终答案，避免把前面的推理过程当成答案。
    # 找不到标记时沿用官方最后一个非空行的回退规则。
    for line in reversed(lines):
        if line.lower().startswith(("final:", "final answer:")):
            return line.split(":", 1)[1].strip()
    return lines[-1] if lines else text.strip()


def parse_judgment(text: str) -> bool | None:
    """Interpret the baseline judge's Correct/Incorrect judgment."""
    final = extract_final(text).lower()
    # 必须先检查否定词，因为 incorrect 本身也含有 correct 子串。
    if "incorrect" in final or "wrong" in final or "not correct" in final:
        return False
    if "correct" in final:
        return True
    return None


def official_correct(judge_answer: str) -> bool:
    """Match the benchmark's category summary script, including strict matching."""
    # 正式准确率使用严格匹配。parse_judgment 用于解释输出及统计 unclear；
    # 如 "Correct because ..." 能被宽松解析为真，却不满足此处官方计分规则。
    return re.sub(r"[^a-zA-Z]+", "", judge_answer or "").lower() == "correct"


def build_answer_prompt(question: dict, documents: list[str]) -> str:
    """Render the benchmark answer prompt from already formatted documents."""
    # 上下文编号跟随检索顺序，因此同样的消息集合换顺序也可能改变回答。
    # asking_user_id 是公开问题信息，能帮助解释 "I/my"；这里不会读 question["answer"]。
    passages = "\n\n".join(f"[{i}] {doc}" for i, doc in enumerate(documents, start=1))
    asker = question.get("asking_user_id") or ""
    asker_line = f"Asking user: {asker}\n\n" if asker else ""
    return (
        f"{asker_line}Question:\n{question['question']}\n\n"
        f"Retrieved passages:\n{passages}\n\n"
        "Answer the question using the retrieved passages."
    )


def evaluate_question(question: dict, retrieved: list[dict], answer_client: LocalClient,
                      judge_client: LocalClient, agent_system: str, judge_system: str,
                      *, documents: list[str] | None = None) -> dict:
    """Apply the official prompt layout and judge to one already-retrieved question."""
    # 十条原消息由 format_message 渲染；原生记忆消融可传入已按 token 预算
    # 选好的 documents。两种条件共用下面的问答与 judge 提示。
    if documents is None:
        docs = [format_message(item["message"]) for item in retrieved]
    elif not isinstance(documents, list) or not all(isinstance(document, str) for document in documents):
        raise ValueError("documents must be a list of already rendered strings")
    else:
        docs = list(documents)
    answer_prompt = build_answer_prompt(question, docs)
    start = perf_counter()
    # 512 是回答输出上限，256 是判分输出上限。返回的 length 会保存为截断标记。
    agent_output = answer_client.complete(agent_system, answer_prompt, max_tokens=512)
    answer_seconds = perf_counter() - start
    answer_usage = answer_client.last_usage
    answer_finish_reason = getattr(answer_client, "last_finish_reason", None)
    answer = extract_final(agent_output)
    # 参考答案从这里开始可见。judge 比较问题、参考答案与预测，
    # 未直接读取检索上下文，因此模型判分本身也需要 Part 2 的案例核查。
    judge_prompt = (
        f"Question:\n{question['question']}\n\n"
        f"Gold Answer:\n{question['answer']}\n\n"
        f"Agent Answer:\n{answer}\n"
    )
    start = perf_counter()
    try:
        judge_output = judge_client.complete(judge_system, judge_prompt, max_tokens=256)
    except (RuntimeError, ValueError, OSError, TimeoutError) as exc:
        raise JudgeFailure(str(exc), {"answer": answer, "agent_output": agent_output,
                                     "retrieved_docs": docs, "answer_seconds": answer_seconds,
                                     "answer_usage": answer_usage, "answer_finish_reason": answer_finish_reason}) from exc
    judge_seconds = perf_counter() - start
    judge_answer = extract_final(judge_output)
    return {
        "answer": answer,
        "agent_output": agent_output,
        "judge_output": judge_output,
        "judge_answer": judge_answer,
        "correct": parse_judgment(judge_answer),
        "official_correct": official_correct(judge_answer),
        "retrieved_docs": docs,
        "answer_seconds": answer_seconds,
        "judge_seconds": judge_seconds,
        "answer_usage": answer_usage,
        "judge_usage": judge_client.last_usage,
        "answer_finish_reason": answer_finish_reason,
        "judge_finish_reason": getattr(judge_client, "last_finish_reason", None),
    }


def summarize(records: list[dict]) -> dict:
    """Count unclear judgments as misses, as in the official typed summary.

    API failures are reported separately; accuracy is unavailable until they are
    resolved so missing model calls cannot silently become wrong answers.
    """
    def aggregate(items: list[dict]) -> dict:
        # API 失败会让 accuracy 暂不可用；正常调用但无法解析的判分仍在分母中。
        # 这两个状态影响实验完整性和模型表现的解释，应分别回答面试追问。
        failed = sum(item.get("status") == "error" for item in items)
        completed = [item for item in items if item.get("status") != "error"]
        unclear = sum(parse_judgment(item.get("judge_answer", "")) is None
                      for item in completed)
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
        if record.get('partition'):
            partitions[record['partition']].append(record)
    return {"overall": aggregate(records),
            "by_category": {name: aggregate(items) for name, items in groups.items()},
            "by_domain": {name: aggregate(items) for name, items in domains.items()},
            'by_partition': {name: {'overall': aggregate(items),
                                   'by_category': {category: aggregate([r for r in items if r['category'] == category])
                                                   for category in sorted({r['category'] for r in items})}}
                             for name, items in partitions.items()},
            "by_domain_and_category": {
                domain: {category: aggregate([r for r in items if r["category"] == category])
                         for category in sorted({r["category"] for r in items})}
                for domain, items in domains.items()
            }}
