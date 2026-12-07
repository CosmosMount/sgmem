import json
from types import SimpleNamespace

import pytest

from sgmem.core.data import load_messages, load_questions
from sgmem.core.llm import CompletionResult
from sgmem.eval.qa import (
    JudgeFailure,
    evaluate_question,
    official_correct,
    parse_judgment,
)
from sgmem.eval.shards import partition_map, shard_split
from sgmem.memory.context import select_units
from sgmem.memory.precomputed import _resolve_hits
from sgmem.memory.ranking import PairedMemoryRetriever
from sgmem.memory.schema import public_questions, public_sources
from sgmem.methods import build_retriever


def test_adapters_reject_duplicate_and_private_fields(tmp_path):
    path = tmp_path / "messages.json"
    row = {"msg_node": "m", "content": "release"}
    path.write_text(json.dumps({"room": [row]}))
    [message] = load_messages(path)
    assert message["speaker"] is None
    with pytest.raises(ValueError, match="label fields"):
        public_sources([{**message, "domain": "D", "answer": "hidden"}])
    path.write_text(json.dumps({"room": [row], "another": [row]}))
    with pytest.raises(ValueError, match="Duplicate message ID"):
        load_messages(path)

    question = {"id": "q", "question": "When?", "answer": "hidden"}
    path = tmp_path / "questions.jsonl"
    path.write_text(json.dumps(question) + "\n")
    with pytest.raises(ValueError, match="without answers"):
        public_questions(load_questions(path, "D", "temporal"), "D")
    path.write_text((json.dumps(question) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate question ID"):
        load_questions(path, "D", "temporal")


def test_shards_preserve_disjoint_membership():
    rows = [{"domain": "D", "category": "temporal", "id": str(i)} for i in range(7)]
    split = {"dev": rows[:2], "test": rows[2:]}
    parts = [partition_map(shard_split(split, i, 3)) for i in range(3)]
    assert sum(map(len, parts)) == len(rows)
    assert {key: value for part in parts for key, value in part.items()} == partition_map(split)
    with pytest.raises(ValueError, match="overlapping"):
        partition_map({"dev": rows, "test": rows[:1]})


@pytest.mark.parametrize("method", ["bm25", "bm25-reply", "bm25-scope"])
def test_online_top_k_preserves_source_order_on_ties(method):
    messages = [
        {"id": str(i), "content": text, "group": "room"}
        for i, text in enumerate(["red blue", "green yellow", "pink gray"])
    ]
    retriever = build_retriever(method, messages)
    assert [hit["message"]["id"] for hit in retriever.retrieve("unknown", 2)] == ["0", "1"]


def test_original_projection_checks_coverage_and_content():
    message = {"domain": "D", "id": "m", "content": "original", "group": "room"}
    sources = public_sources([message])

    class Retriever:
        def retrieve(self, query, top_k, **kwargs):
            return [{"message": {**message, "content": "generated"}, "score": 1.0}]

    with pytest.raises(ValueError, match="modified original"):
        PairedMemoryRetriever(Retriever(), sources).raw_candidates("What?")
    with pytest.raises(ValueError, match="wrong number"):
        _resolve_hits([], {"m": message}, 1)


def test_budget_preserves_prefix_and_validates_dropped_sources():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"]

        def __call__(self, prompt, **kwargs):
            return SimpleNamespace(input_ids=SimpleNamespace(shape=(1, len(prompt))))

    message = {"domain": "D", "id": "m", "content": "original", "group": "room"}
    sources = public_sources([message])
    units = [
        {"unit_id": i, "text": text, "score": 1.0, "source_ids": ["m"]}
        for i, text in enumerate(["short", "x" * 100, "short"])
    ]
    documents, trace = select_units({"question": "What?"}, units, Tokenizer(), "system", 60, sources=sources)
    assert len(documents) == 1
    assert [row["unit_id"] for row in trace["dropped"]] == [1, 2]
    units[-1]["source_ids"] = ["unavailable"]
    with pytest.raises(ValueError, match="Unknown"):
        select_units({"question": "What?"}, units, Tokenizer(), "system", 60, sources=sources)


def test_qa_hides_answer_and_retains_partial_failure():
    class Answer:
        def complete(self, system, prompt, max_tokens, *, context=None):
            assert "secret answer" not in prompt
            return CompletionResult("Notes\nFinal: visible prediction", {"prompt_tokens": 12})

    class Judge:
        def complete(self, system, prompt, max_tokens, *, context=None):
            assert "secret answer" in prompt and "visible prediction" in prompt
            raise RuntimeError("service unavailable")

    with pytest.raises(JudgeFailure, match="service unavailable") as exc:
        evaluate_question({"question": "What?", "answer": "secret answer"}, [], Answer(), Judge(), "", "")
    assert exc.value.partial["answer"] == "visible prediction"
    assert parse_judgment("Final: Incorrect") is False
    assert parse_judgment("Correct because it matches") is True
    assert official_correct("Correct.") and not official_correct("Correct because it matches")


def test_context_stops_at_first_over_budget_even_if_next_prefix_is_shorter():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"]

        def __call__(self, prompt, **kwargs):
            count = prompt.count("[Native memory")
            return SimpleNamespace(input_ids=SimpleNamespace(shape=(1, [10, 70, 30][count])))

    sources = public_sources([{"domain": "D", "id": "m", "content": "source", "group": "room"}])
    units = [{"unit_id": index, "text": "fact", "score": 1.0, "source_ids": ["m"]} for index in range(2)]
    documents, trace = select_units({"question": "What?"}, units, Tokenizer(), "system", 40, sources=sources)
    assert documents == []
    assert trace["first_rejected_prompt_tokens"] == 70


def test_annotation_cli_publishes_without_overwriting(tmp_path, monkeypatch):
    from sgmem.cli import main

    records = tmp_path / "predictions.jsonl"
    records.write_text(
        json.dumps(
            {
                "domain": "D",
                "category": "temporal",
                "question_id": "q",
                "method": "bm25",
                "status": "ok",
                "correct": False,
                "official_correct": False,
            }
        )
        + "\n"
    )
    output = tmp_path / "annotations" / "template.jsonl"
    monkeypatch.setattr("sys.argv", ["sgmem", "annotate", "--records", str(records), "--output", str(output)])
    main()
    original = output.read_bytes()
    assert json.loads(original)["question_id"] == "q"
    with pytest.raises(FileExistsError):
        main()
    assert output.read_bytes() == original
