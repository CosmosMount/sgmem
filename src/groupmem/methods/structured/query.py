"""Match public conversation names without using answers or reviewer labels."""

import re


def normalize(text):
    # build_catalog 用它判断公开名称有无可用词，query_hints/query_plan 用它统一匹配形式。
    # 返回空格连接的小写 ASCII 字母数字词，例如 "Launch_Review!" 得到 "launch review"。
    # BM25 的 _tokenize 保留下划线，因此规范化后的名称供规则匹配，字段数组仍保留原始值。
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def build_catalog(messages):
    # StructuredRetriever 构造时从可见消息建立目录，并交由 query_hints 逐题复用。
    # 每个目录条目保存 field、原始 name 和它出现过的 groups，三个命名来源都来自公开元数据。
    names = {}
    for message in messages:
        for field in ("group", "phase_name", "topic"):
            name = message.get(field)
            # 只记录非空、规范化后有词的原名称。同名主题出现在两个群时，在同一 key 下收集两群。
            # 同一文字分别作群组名和主题名时保留两个字段条目，之后可据 field 选择掩码列。
            if name and normalize(name):
                names.setdefault((field, name), set()).add(message["group"])
    # 目录条目和每条的群组列表分别排序，输入出现先后不影响名称扫描与导出的诊断顺序。
    return [{"field": field, "name": name, "groups": sorted(groups)}
            for (field, name), groups in sorted(names.items())]


def query_hints(question, catalog, *, prefer_longest=False):
    # query_plan 传原问题和构造期目录，并打开 prefer_longest。独立诊断脚本也可直接调用，
    # 默认保留所有完整名称匹配。返回命中的原目录条目，再附群组和第一人称诊断字段。
    # 首尾都补空格后，名称可以出现在问题开头或结尾，也避免 "review" 命中 "reviewer"。
    query = " " + normalize(question) + " "
    matches = [entry for entry in catalog if " " + normalize(entry["name"]) + " " in query]
    if prefer_longest:
        # spans 的元素是规范化问题中的 (起始字符, 结束字符, 目录条目)。
        # 记录每次出现的位置，才能区分同一名称被包含在长名称中和在别处独立出现。
        spans = [(match.start(), match.end(), entry)
                 for entry in matches
                 for match in re.finditer(r"\b" + re.escape(normalize(entry["name"])) + r"\b", query)]
        # 完整包含且严格更长才压掉短跨度。"launch review" 出现时，其中的 "launch" 可舍弃。
        # 若另一处又单独提到 "launch"，它仍有一段未被覆盖的跨度，因此整个名称条目被保留。
        # 同起止位置的两个字段条目都保持。部分重叠而相互不包含的跨度也能同时留下。
        keep = {(entry["field"], entry["name"]) for start, end, entry in spans
                if not any(a <= start and end <= b and b - a > end - start for a, b, _ in spans)}
        matches = [entry for entry in matches if (entry["field"], entry["name"]) in keep]
    # group_hint 仅在所有命中条目的关联群组并集恰为一群时有值。两个名称同属一群也算 unique。
    # 一个主题跨两群则算 ambiguous。分析脚本消费这组字段，query_plan 取 matched_names
    # 继续解析实际名称范围，并自行根据更严格的主语规则判断目标人物。
    groups = sorted({group for entry in matches for group in entry["groups"]})
    return {
        "matched_names": matches,
        "group_hint": groups[0] if len(groups) == 1 else None,
        "status": "none" if not matches else ("unique" if len(groups) == 1 else "ambiguous"),
        "first_person_mention": bool(re.search(r"\b(i|my|mine)\b", question, re.I)),
    }
