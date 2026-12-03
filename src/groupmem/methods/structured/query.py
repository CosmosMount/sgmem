"""Match public conversation names without using answers or reviewer labels."""

import re


def normalize(text):
    # 目录名称和结构解析统一取小写 ASCII 字母数字词，再用空格连接。下划线在这里也分词，
    # 因此同一个公开 ID 在结构化匹配中的写法可与 BM25 词法索引不同。
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def build_catalog(messages):
    # 目录仅从可见消息收集群组、阶段和主题名，记录每个名称出现在哪些群组。
    # 用字段和原始名称区分条目，跳过空值和规范化后无词的名称，排序后得到稳定目录。
    names = {}
    for message in messages:
        for field in ("group", "phase_name", "topic"):
            name = message.get(field)
            if name and normalize(name):
                names.setdefault((field, name), set()).add(message["group"])
    return [{"field": field, "name": name, "groups": sorted(groups)}
            for (field, name), groups in sorted(names.items())]


def query_hints(question, catalog, *, prefer_longest=False):
    # 补齐首尾空格后按完整词序列匹配。在结构化主路径上启用最长名称规则，仅淘汰
    # 完全包含于更长名称跨度内的匹配；同名另有独立出现时仍可保留该条目。
    query = " " + normalize(question) + " "
    matches = [entry for entry in catalog if " " + normalize(entry["name"]) + " " in query]
    if prefer_longest:
        spans = [(match.start(), match.end(), entry)
                 for entry in matches
                 for match in re.finditer(r"\b" + re.escape(normalize(entry["name"])) + r"\b", query)]
        keep = {(entry["field"], entry["name"]) for start, end, entry in spans
                if not any(a <= start and end <= b and b - a > end - start for a, b, _ in spans)}
        matches = [entry for entry in matches if (entry["field"], entry["name"]) in keep]
    # 群组唯一性按所有命中条目关联群组的并集判定。group_hint、status 和第一人称标记
    # 用于线索分析；实际结构化检索从 matched_names 和另一组主语规则构建排序支路。
    groups = sorted({group for entry in matches for group in entry["groups"]})
    return {
        "matched_names": matches,
        "group_hint": groups[0] if len(groups) == 1 else None,
        "status": "none" if not matches else ("unique" if len(groups) == 1 else "ambiguous"),
        "first_person_mention": bool(re.search(r"\b(i|my|mine)\b", question, re.I)),
    }
