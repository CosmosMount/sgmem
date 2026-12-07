"""Validate the public sources, questions, and native memory units."""

import hashlib
from collections.abc import Iterable, Mapping
from math import isfinite
from numbers import Real

from sgmem.core.text import content_text

SOURCE_FIELDS = {
    "domain",
    "id",
    "content",
    "speaker",
    "group",
    "role",
    "timestamp",
    "reply_to",
    "phase_name",
    "topic",
}
QUERY_FIELDS = {"domain", "category", "id", "question"}


def source_messages(messages: Iterable[dict]) -> dict[tuple[str, str], dict]:
    """Index a source pack by domain and ID, which can repeat across domains."""
    # 也保留输入次序供相似度同分时排序。两个领域都有 Msg_1 并不构成重复。
    sources = {}
    for message in messages:
        if (
            not isinstance(message, dict)
            or not all(
                isinstance(message.get(field), str) and message[field].strip()
                for field in ("domain", "id", "content")
            )
            or not content_text(message)
        ):
            raise ValueError("Each source needs a domain, message ID, and nonempty content")
        key = message["domain"], message["id"]
        if key in sources:
            raise ValueError(f"Duplicate source message: {key}")
        sources[key] = message
    if not sources:
        raise ValueError("The source pack is empty")
    return sources


def source_digest(message: dict) -> str:
    return hashlib.sha256(content_text(message).encode("utf-8")).hexdigest()


def public_sources(messages: Iterable[dict]) -> dict[tuple[str, str], dict]:
    sources = source_messages(messages)
    if len({domain for domain, _ in sources}) != 1:
        raise ValueError("The message pack must belong to one domain")
    for message in sources.values():
        if (
            set(message) - SOURCE_FIELDS
            or not isinstance(message.get("group"), str)
            or any(value is not None and not isinstance(value, str) for value in message.values())
        ):
            raise ValueError("Expected normalized public messages without additional or label fields")
    return sources


def public_questions(questions: Iterable[dict], domain: str) -> list[dict]:
    seen, selected = set(), []
    for question in questions:
        if (
            not isinstance(question, dict)
            or set(question) - (QUERY_FIELDS | {"asking_user_id"})
            or not all(
                isinstance(question.get(field), str) and question[field].strip() for field in QUERY_FIELDS
            )
            or (
                question.get("asking_user_id") is not None and not isinstance(question["asking_user_id"], str)
            )
        ):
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


UNIT_FIELDS = {"unit_id", "text", "score", "source_ids"}


def validate_native_units(
    units: Iterable[dict],
    originals: Mapping[str, dict],
    *,
    raw: bool = False,
    ordered: bool = False,
    strict_fields: bool = False,
):
    seen = set()
    previous_score = float("inf")
    for unit in units:
        if not isinstance(unit, dict) or (strict_fields and set(unit) != UNIT_FIELDS):
            raise ValueError("Invalid memory unit fields")
        identifier, text = unit.get("unit_id"), unit.get("text")
        score, source_ids = unit.get("score"), unit.get("source_ids")
        if not (
            (isinstance(identifier, str) and identifier.strip())
            or (type(identifier) is int and identifier >= 0)
        ):
            raise ValueError("Invalid memory unit ID")
        if identifier in seen:
            raise ValueError(f"Duplicate memory unit ID {identifier!r}")
        if (
            not isinstance(text, str)
            or not text.strip()
            or isinstance(score, bool)
            or not isinstance(score, Real)
            or not isfinite(score)
            or (ordered and score > previous_score)
        ):
            raise ValueError(f"Invalid text, score or ranking order for memory unit {identifier!r}")
        if (
            not isinstance(source_ids, list)
            or not source_ids
            or any(not isinstance(value, str) or not value.strip() for value in source_ids)
            or len(set(source_ids)) != len(source_ids)
        ):
            raise ValueError(f"Invalid source lineage for memory unit {identifier!r}")
        if any(source not in originals for source in source_ids):
            raise ValueError(f"Unknown source lineage for memory unit {identifier!r}")
        if raw and (source_ids != [identifier] or text != content_text(originals[identifier])):
            raise ValueError(f"Raw budget unit differs from its original source: {identifier!r}")
        seen.add(identifier)
        previous_score = score
