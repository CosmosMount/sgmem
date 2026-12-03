"""Shared message normalization and lexical tokenization."""
import html
import re
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

def _tokenize(text: str) -> list[str]:
    # BM25 的文档和查询共用这一分词规则。保留下划线和重复词，统一小写；
    # 标点与非 ASCII 字符分隔词段，只有这些字符的查询不会产生 token。
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def _content(message: dict[str, Any]) -> str:
    # 读取必填的字符串正文，解码 HTML 实体并去掉首尾空白，保留原消息对象供返回。
    return html.unescape(message["content"]).strip()

