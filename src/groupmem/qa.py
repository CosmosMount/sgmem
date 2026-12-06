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
        # 调用链：evaluate_question -> complete -> HTTP 服务；返回纯文本，
        # 用量与结束原因另存在 last_*，由 evaluate_question 在下一次调用前读取。
        # system 是固定任务说明，user 是本题问题/证据或判分材料；两者不拼成一个角色。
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
            # 只取第一条候选，当前评测每题每阶段只消费一个回答；异常结构不能算成空答案。
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Chat completion response has no message content") from exc
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Chat completion response has empty message content")
        self.last_usage = data.get("usage")
        # stop 通常表示正常结束，length 表示达到生成上限。保留服务原值供截断统计，
        # 此处不因 length 丢弃文本；下游按实际返回的回答判分。
        self.last_finish_reason = data["choices"][0].get("finish_reason")
        return content


def format_message(message: dict) -> str:
    """Match the baseline's passage header for the project message schema."""
    # evaluate_question 对每个检索 hit 的 message 调用本函数；输出一个“标签头 + 正文”字符串。
    # memory.context 的 raw-budget 分支也调用它，使同一原消息在两种入口下有相同渲染格式。
    # 基线检索正文后也会把这些元数据交给 QA。Part 3 的区别在于
    # 检索/排序阶段就利用结构，而非仅在这里给最终上下文加标签。
    tags = [f"user={message.get('speaker') or '?'}"]
    for key, label in (("role", "speaker_role"), ("group", "channel"),
                       ("phase_name", "phase_name"), ("topic", "topic"),
                       ("timestamp", "timestamp"), ("reply_to", "reply_to"),
                       ("id", "msg_node")):
        value = message.get(key)
        # 缺字段就省略该标签，不能把 None 格式化成人物名或日期；speaker 的 ? 表示未知。
        if value not in (None, ""):
            tags.append(f"{label}={value}")
    body = message.get("content", "")
    body = html.unescape(body).strip() if isinstance(body, str) else ""
    return f"[{' / '.join(tags)}]\n{body}".strip()


def extract_final(text: str) -> str:
    """Use the official baseline's final-line extraction."""
    # 同时服务于 QA 和 judge：完整生成保存在 agent_output/judge_output，
    # 提取结果则用于后续判分或分类，因此解释失败时应同时查看这两层文本。
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # 从后向前找最终答案，避免把前面的推理过程当成答案。
    # 找不到标记时沿用官方最后一个非空行的回退规则。
    for line in reversed(lines):
        if line.lower().startswith(("final:", "final answer:")):
            # 只按第一个冒号切分，避免答案本身包含冒号时被截成更短的一段。
            return line.split(":", 1)[1].strip()
    return lines[-1] if lines else text.strip()


def parse_judgment(text: str) -> bool | None:
    """Interpret the baseline judge's Correct/Incorrect judgment."""
    # 三态诊断：True/False 是可解析结论，None 是不明确。analysis._failed_records
    # 需要同时看这个状态和 official_correct，以免把服务故障/未判定当成已复核失败。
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
    # 先删掉标点和空白，再比较整个单词："Correct." -> True，
    # "Incorrect" -> False，"Correct because ..." -> False。这里没有阈值或置信度。
    return re.sub(r"[^a-zA-Z]+", "", judge_answer or "").lower() == "correct"


def build_answer_prompt(question: dict, documents: list[str]) -> str:
    """Render the benchmark answer prompt from already formatted documents."""
    # 上下文编号跟随检索顺序，因此同样的消息集合换顺序也可能改变回答。
    # asking_user_id 是公开问题信息，能帮助解释 "I/my"；这里不会读 question["answer"]。
    # documents 已经是完整渲染的证据；本函数只增加编号和题目包装，不再改排序或截断。
    # context.select_units 也复用本函数测 token，避免预算计算与实际 QA 提示模板分离。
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
    # 调用方是 runner.run。普通输入 retrieved=[{"message": 原消息, "score": 分数, ...}]；
    # 此处消费 message，不把检索分数解释为模型置信度。返回 dict 会合并进逐题 record，
    # 同时供 Part 2 归因和 summarize 统计。
    # 十条原消息由 format_message 渲染；原生记忆消融可传入已按 token 预算
    # 选好的 documents。两种条件共用下面的问答与 judge 提示。
    if documents is None:
        docs = [format_message(item["message"]) for item in retrieved]
    elif not isinstance(documents, list) or not all(isinstance(document, str) for document in documents):
        raise ValueError("documents must be a list of already rendered strings")
    else:
        # documents=[] 是调用方明确给出的空证据，与 None（请从 retrieved 渲染）含义不同。
        docs = list(documents)
    answer_prompt = build_answer_prompt(question, docs)
    start = perf_counter()
    # 512 是回答输出上限，256 是判分输出上限。返回的 length 会保存为截断标记。
    agent_output = answer_client.complete(agent_system, answer_prompt, max_tokens=512)
    answer_seconds = perf_counter() - start
    # 立即保存 answer 阶段状态，随后 judge.complete 会产生另一组 last_usage/finish_reason。
    # perf_counter 测调用耗时；两次调用之外的检索和建库时间由其他层记录。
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
        # 已有答案但判分失败时，把答案作为 partial 携带给 runner 的专门 except 分支。
        # 普通返回路径没有执行，因此不会伪造 official_correct=False 来充当有效判错。
        raise JudgeFailure(str(exc), {"answer": answer, "agent_output": agent_output,
                                     "retrieved_docs": docs, "answer_seconds": answer_seconds,
                                     "answer_usage": answer_usage, "answer_finish_reason": answer_finish_reason}) from exc
    judge_seconds = perf_counter() - start
    judge_answer = extract_final(judge_output)
    # 保存完整输出、抽出的最后答案和两种判决口径，便于区分生成、格式和判分错误。
    # runner 另外把 answer 复制到 prediction，供 analysis 的通用标注字段使用。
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
    # runner 在同一方法下每题保留一条最终记录后调用；这里不负责去重或判断缺题。
    # 覆盖率由 runner/merge_runs 在外层检查。下方所有分组复用 aggregate，计分口径一致。
    def aggregate(items: list[dict]) -> dict:
        # API 失败会让 accuracy 暂不可用；正常调用但无法解析的判分仍在分母中。
        # 这两个状态影响实验完整性和模型表现的解释，应分别回答面试追问。
        failed = sum(item.get("status") == "error" for item in items)
        # completed 指调用状态，不指“答对”。一次正常但答错的调用仍属于 completed。
        completed = [item for item in items if item.get("status") != "error"]
        unclear = sum(parse_judgment(item.get("judge_answer", "")) is None
                      for item in completed)
        correct = sum(official_correct(item.get("judge_answer", "")) for item in completed)
        # 用保存的 judge 文本重算分子，而不是相信另一个脚本写入的布尔字段。
        # 例如 10 条记录中 6 正确、3 错误、1 unclear，accuracy 是 6/10；
        # 若其中有调用 error，下面输出 None，待补跑完成后再报告完整准确率。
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
        # 同一条记录可以进入“题型”“领域”“分区”三张表；这些是不同观察切面，不能相加。
        groups[record["category"]].append(record)
        if "domain" in record:
            domains[record["domain"]].append(record)
        if record.get('partition'):
            partitions[record['partition']].append(record)
    # by_partition 再按题型细分；by_domain_and_category 的 items 先限定领域，
    # 再筛该领域中的题型，分母因此是交集的题数而不是全量题数。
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
