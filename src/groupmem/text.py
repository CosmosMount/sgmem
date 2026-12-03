"""Shared message normalization and lexical tokenization."""
import html
import re
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

def _tokenize(text: str) -> list[str]:
    # BM25Okapi 建库接收每条消息的 token 列表，rank_content 和范围支路评分时
    # 也调用这里生成查询词。findall 匹配连续的 ASCII 字母、数字和下划线，顺序及重复次数保留。
    # 例如 "User_A: Plan, plan" 得到 ["user_a", "plan", "plan"]。纯标点查询返回 []。
    # 两侧小写化让英文大小写共用同一词条。结构化名称匹配在 query.normalize 另有分词规则。
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def _content(message: dict[str, Any]) -> str:
    # BM25 和 Dense 在建库时从消息字典提取字符串正文，回复 E5 则在逐题评分时提取。
    # html.unescape 把 &amp; 等实体还原为字符，strip 去掉两端空白。返回新字符串，
    # 调用方仍可从原消息字典取其 ID、元数据和原文来构造命中与 QA 输入。
    return html.unescape(message["content"]).strip()

