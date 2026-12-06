"""Public query metadata and reciprocal rank fusion."""

import re


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def build_catalog(messages):
    names = {}
    for message in messages:
        for field in ("group", "phase_name", "topic"):
            name = message.get(field)
            if name and normalize(name):
                names.setdefault((field, name), set()).add(message["group"])
    return [
        {"field": field, "name": name, "groups": sorted(groups)}
        for (field, name), groups in sorted(names.items())
    ]


def query_hints(question, catalog, *, prefer_longest=False):
    query = " " + normalize(question) + " "
    matches = [entry for entry in catalog if " " + normalize(entry["name"]) + " " in query]
    if prefer_longest:
        spans = [
            (match.start(), match.end(), entry)
            for entry in matches
            for match in re.finditer(r"\b" + re.escape(normalize(entry["name"])) + r"\b", query)
        ]
        keep = {
            (entry["field"], entry["name"])
            for start, end, entry in spans
            if not any(a <= start and end <= b and b - a > end - start for a, b, _ in spans)
        }
        matches = [entry for entry in matches if (entry["field"], entry["name"]) in keep]
    groups = sorted({group for entry in matches for group in entry["groups"]})
    return {
        "matched_names": matches,
        "group_hint": groups[0] if len(groups) == 1 else None,
        "status": "none" if not matches else ("unique" if len(groups) == 1 else "ambiguous"),
        "first_person_mention": bool(re.search(r"\b(i|my|mine)\b", question, re.I)),
    }


PERSON_CUE = re.compile(
    r"\b(?:(?:i (?:am )?|am i )(?:still )?(?:need|monitor|monitoring|watch|watching|prefer|proposed|suggested)"
    r"|my (?:(?:current|latest|open) )?(?:open item|item|risk|concern|preference|proposal|suggestion))\b"
)
CURRENT_CUE = re.compile(r"\b(?:current|updated|latest|most recent|still need)\b")


def build_query_plan(question, catalog, speakers, roles, asking_user_id=None):
    hints = query_hints(question, catalog, prefer_longest=True)
    # 先把 I'm 等收缩形式改为 I am，再规范化。subject_text 只截取首个列出的连接词之前的
    text = normalize(re.sub(r"\bi['’]m\b", "I am", question, flags=re.I))
    subject_text = re.split(r"\b(?:after|before|while|if|because|although)\b", text, maxsplit=1)[0]

    def is_subject(name):
        name = re.escape(normalize(name))
        return re.search(r"\b(?:does|did|has|had|is|was|should) (?:the )?" + name + r"\b", subject_text)

    personal = asking_user_id in speakers and PERSON_CUE.search(subject_text)
    speakers = [s for s in speakers if is_subject(s)]
    if not speakers and personal:
        speakers = [asking_user_id]
    roles = [role for role in roles if is_subject(role)]
    content_query = text
    for entry in hints["matched_names"]:
        content_query = re.sub(r"\b" + re.escape(normalize(entry["name"])) + r"\b", " ", content_query)
    return {
        "matched_names": hints["matched_names"],
        "speakers": speakers,
        "roles": roles,
        "content_query": " ".join(content_query.split()),
        "current": bool(CURRENT_CUE.search(text)),
    }


def reciprocal_rank_fusion(orders):
    scores = {}
    for order in orders.values():
        for rank, index in enumerate(order, 1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (60 + rank)
    # 升序比较 (-融合分, 输入行号)，即高分优先，同分取更早的输入消息。
    return sorted(scores, key=lambda index: (-scores[index], index)), scores
