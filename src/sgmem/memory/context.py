"""Select a ranked prefix under the evidence budget of the actual QA prompt."""

from sgmem.core.constants import CONTEXT_BUDGET
from sgmem.core.prompts import build_answer_prompt, format_message
from sgmem.memory.schema import validate_native_units


def _native_document(text, originals):
    tags = ["Native memory"]
    for field, label in (("speaker", "source_user"), ("group", "source_channel")):
        value = originals[0].get(field)
        if (
            isinstance(value, str)
            and value.strip()
            and all(source.get(field) == value for source in originals)
        ):
            tags.append(f"{label}={value}")
    return f"[{' / '.join(tags)}]\n{text}"


def select_units(question, units, tokenizer, agent_system, budget=CONTEXT_BUDGET, *, sources, raw=False):
    """Return formatted docs and trace for a prefix of ranked units with original-source lineage.

    The source pack is the mapping from public_sources, keyed by (domain, message ID).
    Every unit supplies unit_id, text, score and an ordered source_ids list.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("Evidence budget must be a nonnegative integer")
    domains = {domain for domain, _ in sources}
    if len(domains) != 1:
        raise ValueError("Native context requires one domain in its public source pack")
    domain = next(iter(domains))
    if question.get("domain", domain) != domain:
        raise ValueError("Question domain differs from the public source pack")

    originals = {
        source_id: source
        for (_, source_id), source in sources.items()
        if isinstance(source, dict) and (source.get("domain"), source.get("id")) == (domain, source_id)
    }
    units = list(units)
    validate_native_units(units, originals, raw=raw)
    documents, lineage = [], []
    for unit in units:
        source_ids = unit["source_ids"]
        origin = [originals[source_id] for source_id in source_ids]
        lineage.append(
            {"unit_id": unit["unit_id"], "source_ids": list(source_ids), "score": float(unit["score"])}
        )
        documents.append(format_message(origin[0]) if raw else _native_document(unit["text"], origin))

    def prompt_tokens(docs):
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": agent_system},
                {"role": "user", "content": build_answer_prompt(question, docs)},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return int(tokenizer(prompt, return_tensors="pt").input_ids.shape[1])

    # 避免跳过高排名单元来容纳低排名单元。保留两段来源轨迹与首个被拒提示的大小。
    empty = total = prompt_tokens([])
    kept, rejected = 0, None
    # Template rendering and subword merges can make prompt lengths nonmonotonic.
    # Preserve the first over-budget prefix and its audit count.
    for count in range(1, len(documents) + 1):
        candidate = prompt_tokens(documents[:count])
        if candidate - empty > budget:
            rejected = candidate
            break
        kept, total = count, candidate
    return documents[:kept], {
        "kept": lineage[:kept],
        "dropped": lineage[kept:],
        "budget_tokens": budget,
        "empty_prompt_tokens": empty,
        "prompt_tokens": total,
        "evidence_tokens": total - empty,
        "first_rejected_prompt_tokens": rejected,
    }
