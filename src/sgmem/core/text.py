"""Shared message normalization and lexical tokenization."""

import html
import re
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def content_text(message: dict[str, Any]) -> str:
    return html.unescape(message["content"]).strip()


def format_query(query, asking_user_id=None):
    return f"{asking_user_id} {query}" if asking_user_id else query
