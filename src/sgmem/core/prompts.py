"""Render the shared GroupMemBench answer prompt and passages."""

import html


def format_message(message: dict) -> str:
    """Match the baseline's passage header for the project message schema."""
    tags = [f"user={message.get('speaker') or '?'}"]
    for key, label in (
        ("role", "speaker_role"),
        ("group", "channel"),
        ("phase_name", "phase_name"),
        ("topic", "topic"),
        ("timestamp", "timestamp"),
        ("reply_to", "reply_to"),
        ("id", "msg_node"),
    ):
        value = message.get(key)
        if value not in (None, ""):
            tags.append(f"{label}={value}")
    body = message.get("content", "")
    body = html.unescape(body).strip() if isinstance(body, str) else ""
    return f"[{' / '.join(tags)}]\n{body}".strip()


def build_answer_prompt(question: dict, documents: list[str]) -> str:
    """Render the benchmark answer prompt from already formatted documents."""
    passages = "\n\n".join(f"[{i}] {doc}" for i, doc in enumerate(documents, start=1))
    asker = question.get("asking_user_id") or ""
    asker_line = f"Asking user: {asker}\n\n" if asker else ""
    return (
        f"{asker_line}Question:\n{question['question']}\n\n"
        f"Retrieved passages:\n{passages}\n\n"
        "Answer the question using the retrieved passages."
    )
