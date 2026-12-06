"""Source grounding and response validation for the HippoRAG protocol."""

import ast
import json
import re

FILTER_FIELD = re.compile(r"^\[\[ ## (\w+) ## \]\]\s*$")
OPENIE_SCOPE = (
    "Extract only from the final passage. The examples illustrate the output format only. "
    "Do not copy their entities or facts. Preserve negations, conditions and uncertainty. "
    "Do not turn questions or requests into facts or guess who an unresolved pronoun refers to. "
    "Return distinct items only. Do not repeat a relation, and do not use a bare conjunction as a relation."
)


class RecognitionError(RuntimeError):
    def __init__(self, trace):
        super().__init__(trace["error"])
        self.trace = trace


class OpenIEError(RuntimeError):
    def __init__(self, trace):
        super().__init__(trace["error"])
        self.trace = trace


def _parse_filter(response):
    """Validate the official filter output field before candidate matching."""
    sections = {}
    current = None
    for line in response.splitlines():
        match = FILTER_FIELD.fullmatch(line.strip())
        if match:
            current = match[1]
            if current in sections:
                raise ValueError(f"Duplicate recognition response field: {current}")
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    if "fact_after_filter" not in sections:
        raise ValueError("Recognition response has no fact_after_filter field")
    payload = "\n".join(sections["fact_after_filter"]).strip()
    try:
        value = json.loads(payload)
    except json.JSONDecodeError:
        value = ast.literal_eval(payload)
    triples = value.get("fact") if isinstance(value, dict) else None
    if not isinstance(triples, list) or not all(
        isinstance(triple, list)
        and len(triple) == 3
        and all(isinstance(field, str) and field.strip() for field in triple)
        for triple in triples
    ):
        raise ValueError("Recognition response must contain a fact list of three-string triples")
    return triples


def _openie_profile():
    # NER 和关系抽取使用独立 schema 与数量上限。固定提示限制模型只从当前消息抽取。
    profile = {}
    for stage, field in (("ner", "named_entities"), ("triple_extraction", "triples")):
        limit = 64 if stage == "ner" else 32
        items = {"type": "string", "minLength": 1}
        structure = f'Return only a JSON object with "{field}" as an array of nonempty strings.'
        if stage == "triple_extraction":
            items = {"type": "array", "minItems": 3, "maxItems": 3, "items": items}
            structure = (
                'Return only a JSON object with "triples" as an array. Each triple has exactly '
                "three nonempty strings in subject, predicate, object order."
            )
        profile[stage] = {
            "instruction": f"{OPENIE_SCOPE} {structure} Return at most {limit} items, then stop.",
            "frequency_penalty": 0.15,
            "entity_grounding": "normalized_word_spans_in_current_passage" if stage == "ner" else None,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": f"hipporag_{stage}",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "required": [field],
                        "additionalProperties": False,
                        "properties": {field: {"type": "array", "items": items, "maxItems": limit}},
                    },
                },
            },
        }
    return profile


def _validate_openie_json(stage, response):
    payload = json.loads(response)
    field = "named_entities" if stage == "ner" else "triples"
    if not isinstance(payload, dict) or set(payload) != {field}:
        raise ValueError(f"expected an OpenIE object with only {field}")
    values = payload[field]
    limit = 64 if stage == "ner" else 32
    if isinstance(values, list) and len(values) > limit:
        raise ValueError(f"OpenIE {field} exceeds its {limit}-item limit")
    if stage == "ner":
        if not isinstance(values, list) or not all(isinstance(item, str) and item.strip() for item in values):
            raise ValueError("expected named_entities as a list of nonempty strings")
        return values, 0
    if not isinstance(values, list) or not all(
        isinstance(triple, list) and len(triple) == 3 and all(isinstance(item, str) for item in triple)
        for triple in values
    ):
        raise ValueError("expected triples as a list of three-string arrays")
    usable = [triple for triple in values if all(item.strip() for item in triple)]
    return usable, len(values) - len(usable)


def _entity_mentioned(entity, passage):
    def normalize(value):
        return " ".join(re.findall(r"\w+", value.casefold()))

    name = normalize(entity)
    return bool(name) and f" {name} " in f" {normalize(passage)} "
