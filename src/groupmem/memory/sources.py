"""Validate public message and query packs before indexing or retrieval."""
# Part 3 输入边界。原消息和公开问题各有字段白名单，答案与标注证据留在评测侧。
import hashlib
from groupmem.text import _content

SOURCE_FIELDS = {"domain", "id", "content", "speaker", "group", "role", "timestamp", "reply_to", "phase_name", "topic"}
QUERY_FIELDS = {"domain", "category", "id", "question"}


def source_messages(messages):
    """Index a source pack by domain and ID, which can repeat across domains."""
    # 被各记忆适配器及 public_sources 调用；返回字典，既能 O(1) 回查来源，
    # 也保留输入次序供相似度同分时排序。两个领域都有 Msg_1 并不构成重复。
    # 文本重复可以来自不同消息。按领域和 ID 检查唯一性，并保留原语料顺序供稳定排序。
    sources = {}
    for message in messages:
        if not isinstance(message, dict) or not all(
            isinstance(message.get(field), str) and message[field].strip()
            for field in ("domain", "id", "content")
        ) or not _content(message):
            raise ValueError("Each source needs a domain, message ID, and nonempty content")
        key = message["domain"], message["id"]
        if key in sources:
            raise ValueError(f"Duplicate source message: {key}")
        sources[key] = message
    if not sources:
        raise ValueError("The source pack is empty")
    return sources



def source_digest(message):
    # 用与索引相同的正文规范化方式计算单条内容指纹。整包元数据和排列由输入文件指纹绑定。
    return hashlib.sha256(_content(message).encode("utf-8")).hexdigest()



def public_sources(messages):
    # prepare/retrieve 导出的边界校验：set(message)-SOURCE_FIELDS 是“多出的字段”。
    # 直接拒绝额外字段，防止答案标签被意外带入建库；不会默默删除后继续使用。
    # 一个检索任务只载入一个领域。未知元数据允许为空，额外字段会被拒绝。
    sources = source_messages(messages)
    if len({domain for domain, _ in sources}) != 1:
        raise ValueError("The message pack must belong to one domain")
    for message in sources.values():
        if (set(message) - SOURCE_FIELDS or not isinstance(message.get("group"), str)
                or any(value is not None and not isinstance(value, str) for value in message.values())):
            raise ValueError("Expected normalized public messages without additional or label fields")
    return sources



def public_questions(questions, domain):
    # retrieve_memories/export_rankings 的问题入口；先验证所有行，再按领域筛选。
    # 返回顺序与源包一致；asking_user_id 是允许的公开字段，answer/support 标签不在白名单中。
    # 分类和 ID 用于覆盖校验。显式允许询问者 ID，但没有目标人物或答案标签字段。
    seen, selected = set(), []
    for question in questions:
        if (not isinstance(question, dict) or set(question) - (QUERY_FIELDS | {"asking_user_id"})
                or not all(isinstance(question.get(field), str) and question[field].strip() for field in QUERY_FIELDS)
                or (question.get("asking_user_id") is not None and not isinstance(question["asking_user_id"], str))):
            raise ValueError("Expected public question fields only, without answers or support labels")
        key = question["domain"], question["category"], question["id"]
        if key in seen:
            raise ValueError(f"Duplicate public question identity: {key}")
        seen.add(key)
        if key[0] == domain:
            selected.append(question)
    if not selected:
        raise ValueError(f"No public questions for source domain {domain}")
    return selected

