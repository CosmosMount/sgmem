"""Shared message normalization and lexical tokenization."""
import html
import re
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def _content(message: dict[str, Any]) -> str:
    return html.unescape(message["content"]).strip()

