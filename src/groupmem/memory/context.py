"""Select a ranked prefix under the evidence budget of the actual QA prompt."""
# Part 3 预算对照。将排序后的原生单元或原消息渲染成 QA 证据，按实际提示开销保留前缀。

from math import isfinite
from numbers import Real

from groupmem.qa import build_answer_prompt, format_message


def _native_document(text, originals):
    # select_units 的 native 分支调用。originals 是该记忆单元的全部来源，不只取锚点作者。
    # 摘要或整合记忆可能有多条来源。只有来源一致时才标注说话者或群组。
    tags = ["Native memory"]
    for field, label in (("speaker", "source_user"), ("group", "source_channel")):
        value = originals[0].get(field)
        if isinstance(value, str) and value.strip() and all(source.get(field) == value for source in originals):
            tags.append(f"{label}={value}")
    return f"[{' / '.join(tags)}]\n{text}"


def select_units(question, units, tokenizer, agent_system, budget=3500, *, sources, raw=False):
    """Return formatted docs and trace for a prefix of ranked units with original-source lineage.

    The source pack is the mapping from public_sources, keyed by (domain, message ID).
    Every unit supplies unit_id, text, score and an ordered source_ids list.
    """
    # runner.run 在读取预计算单元之后、evaluate_question 之前调用。
    # 输入 units 已排序，本函数不重新检索；返回 (渲染后的证据前缀, token/来源轨迹)。
    # 两个返回值分别进入 evaluate_question(documents=...) 与逐题记录 context_trace。
    if type(budget) is not int or budget < 0:
        raise ValueError("Evidence budget must be a nonnegative integer")
    domains = {domain for domain, _ in sources}
    if len(domains) != 1:
        raise ValueError("Native context requires one domain in its public source pack")
    domain = next(iter(domains))
    if question.get("domain", domain) != domain:
        raise ValueError("Question domain differs from the public source pack")

    # 先验证全部候选的 ID、分数和领域内来源，即使末尾单元随后会因预算被丢弃。
    seen, documents, lineage = set(), [], []
    for unit in units:
        if not isinstance(unit, dict):
            raise ValueError("Expected a ranked memory unit object")
        identifier, text = unit.get("unit_id"), unit.get("text")
        score, source_ids = unit.get("score"), unit.get("source_ids")
        if not ((isinstance(identifier, str) and identifier.strip()) or (type(identifier) is int and identifier >= 0)):
            raise ValueError("Invalid memory unit ID")
        if identifier in seen:
            raise ValueError(f"Duplicate memory unit ID {identifier!r}")
        if not isinstance(text, str) or not text.strip() or isinstance(score, bool) or not isinstance(score, Real) or not isfinite(score):
            raise ValueError(f"Invalid text or score for memory unit {identifier!r}")
        if (not isinstance(source_ids, list) or not source_ids
                or any(not isinstance(value, str) or not value.strip() for value in source_ids)
                or len(set(source_ids)) != len(source_ids) or (raw and len(source_ids) != 1)):
            raise ValueError(f"Invalid source lineage for memory unit {identifier!r}")
        originals = []
        for source_id in source_ids:
            source = sources.get((domain, source_id))
            if not isinstance(source, dict) or (source.get("domain"), source.get("id")) != (domain, source_id):
                raise ValueError(f"Unknown or wrong-domain source {source_id!r} for memory unit {identifier!r}")
            originals.append(source)
        seen.add(identifier)
        lineage.append({"unit_id": identifier, "source_ids": list(source_ids), "score": float(score)})
        # raw 条件重新读取权威原消息来渲染；native 条件展示生成的事实/摘要及一致来源标签。
        # documents 与 lineage 位置一一对应，后面可用同一个 kept 切片追溯实际证据。
        documents.append(format_message(originals[0]) if raw else _native_document(text, originals))

    # 重建 QA 的完整 chat 模板。分隔符、证据标签和特殊 token 都计入增量。
    def prompt_tokens(docs):
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": agent_system}, {"role": "user", "content": build_answer_prompt(question, docs)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        # 单条提示编码成 [1,T] 张量，shape[1] 才是输入 token 数；不是字符数或证据条数。
        # 这里与 DirectClient 同为非 thinking 模板并保留生成起始标记。
        return int(tokenizer(prompt, return_tensors="pt").input_ids.shape[1])

    # 证据成本是带文档提示相对于空文档提示的增量。遇到第一条超预算的单元即停止，
    # 避免跳过高排名单元来容纳低排名单元。保留两段来源轨迹与首个被拒提示的大小。
    empty = total = prompt_tokens([])
    # empty 含固定 system、问题和聊天包装；total 起始也等于它，因此零条入选时增量为0。
    # 3500 限制的是输入证据增量，不包含预留的回答输出；模型上下文总长另由 DirectClient 检查。
    kept, rejected = 0, None
    for count in range(1, len(documents) + 1):
        candidate = prompt_tokens(documents[:count])
        # 每个前缀重新分词，因为拼接边界、证据编号和标签会影响 tokens，
        # 不能用“各正文独立 token 数相加”替代实际提示长度。
        if candidate - empty > budget:
            rejected = candidate
            break
        kept, total = count, candidate
    # 不跳过超限的高排名单元去塞低排名短单元；返回前缀才保留方法原本的排名决策。
    # runner 还将这里的 prompt_tokens 对照模型实际用量，防止预算测量与生成模板不一致。
    return documents[:kept], {"kept": lineage[:kept], "dropped": lineage[kept:], "budget_tokens": budget,
                              "empty_prompt_tokens": empty, "prompt_tokens": total, "evidence_tokens": total - empty,
                              "first_rejected_prompt_tokens": rejected}
