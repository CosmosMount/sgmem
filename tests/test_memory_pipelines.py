import json
from pathlib import Path

import pytest

from sgmem.core.constants import E5_MODEL
from sgmem.core.io import read_jsonl, write_json_atomic
from sgmem.core.llm import CompletionResult
from sgmem.eval.runner import RunConfig, run
from sgmem.eval.shards import merge_runs
from sgmem.memory.precomputed import load_rankings
from sgmem.memory.ranking import export_rankings
from sgmem.memory.schema import public_sources
from sgmem.methods.densex.retriever import PropositionRetriever, sentence_records
from sgmem.methods.raptor import tree as raptor
from sgmem.methods.raptor.retriever import RaptorRetriever
from sgmem.methods.raptor.tree import RaptorTree


class Encoder:
    def encode(self, texts, **kwargs):
        return [[1.0, 0.0] if "release" in text else [0.0, 1.0] for text in texts]


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return list(text)

    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(idx, idx + 1) for idx in range(len(text))]}


def benchmark_fixture(tmp_path):
    domain, category = "Technology", "temporal"
    messages = [
        {"msg_node": "m1", "content": "The release passed."},
        {"msg_node": "m2", "content": "Tests finished."},
    ]
    pack = tmp_path / "data/final" / domain / f"synthetic_domain_channels_rolevariants_{domain}.json"
    pack.parent.mkdir(parents=True)
    pack.write_text(json.dumps({"room": messages}))
    question = {
        "id": "q",
        "question": "What happened to the release?",
        "answer": "It passed",
        "asking_user_id": "u",
    }
    path = tmp_path / "questions" / domain / f"{category}.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(question) + "\n")
    (tmp_path / "prompts").mkdir()
    for name in ("agent", "judge"):
        (tmp_path / f"prompts/hipporag_{name}_system.txt").write_text(name)
    return domain, category, pack, question


def test_densex_roundtrip_uses_one_public_question_set(tmp_path):
    import hashlib

    from sgmem.core.data import load_messages
    from sgmem.core.io import file_sha256

    domain, category, pack, question = benchmark_fixture(tmp_path)
    messages = [dict(row, domain=domain) for row in load_messages(pack)]
    sources = public_sources(messages)
    retriever = PropositionRetriever(messages, sentence_records(messages), Encoder())
    assert retriever.retrieve_native("release", 1)[0]["source_ids"] == ["m1"]
    query = {key: value for key, value in question.items() if key != "answer"}
    query.update(domain=domain, category=category)
    digest = hashlib.sha256(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in messages).encode()
    ).hexdigest()
    output = tmp_path / "ranking"
    export_rankings(
        retriever,
        sources,
        [query],
        "densex",
        output,
        {"messages_sha256": digest, "questions_sha256": file_sha256(pack)},
    )
    expected = {(domain, category, "q"): {**question, "domain": domain, "category": category}}
    for method in ("densex", "densex-meta"):
        records, _, _ = load_rankings([output], method, tmp_path, expected, 10)
        assert records.keys() == expected.keys()
        assert [item["message"]["id"] for item in records[domain, category, "q"][0]] == ["m1", "m2"]


def test_raptor_parallel_tree_and_exception(monkeypatch, tmp_path):
    monkeypatch.setattr(
        raptor, "_cluster_labels", lambda vectors, *args: [[i // 2] for i in range(len(vectors))]
    )
    messages = [{"id": str(i), "domain": "D", "content": f"release {i}"} for i in range(4)]
    config = raptor.RaptorConfig(reduction_dimension=2, summary_workers=2)
    tokenizer = CharacterTokenizer()
    tree = raptor.build_raptor(
        messages, Encoder(), tokenizer, lambda context, limit: context[:9], config=config
    )
    assert [row.children for row in tree.nodes[4:]] == [(0, 1), (2, 3)]
    path = tmp_path / "tree.npz"
    tree.save(path)
    retriever = RaptorRetriever(messages, RaptorTree.load(path), Encoder())
    native = retriever.retrieve_native("release", 5)
    assert {row["unit_id"]: row["source_ids"] for row in native}[4] == ["0", "1"]

    def failed(*args):
        raise RuntimeError("summary failed")

    with pytest.raises(RuntimeError, match="summary failed"):
        raptor.build_raptor(messages, Encoder(), tokenizer, failed, config=config)


def test_run_records_failed_judge_and_resumes(tmp_path):
    domain, category, _, question = benchmark_fixture(tmp_path)
    args = RunConfig(
        benchmark=str(tmp_path),
        project_root=str(Path(__file__).resolve().parents[1]),
        output=str(tmp_path / "run"),
        split=None,
        partition=None,
        domains=[domain],
        categories=[category],
        method="bm25",
        top_k=1,
        batch_size=1,
        limit=None,
        embedding_model=E5_MODEL,
        embedding_revision=None,
        device="cpu",
        base_url="in-process",
        answer_model="model",
        judge_model=None,
        timeout=1,
        resume=False,
    )

    class Answer:
        def complete(self, system, prompt, max_tokens, *, context=None):
            assert question["answer"] not in prompt
            assert context["question_id"] == question["id"]
            return CompletionResult("Final: release passed")

    class Judge:
        def __init__(self, fail):
            self.fail = fail

        def complete(self, system, prompt, max_tokens, *, context=None):
            if self.fail:
                assert context["attempt"] == 1
                raise RuntimeError("judge unavailable")
            assert context["attempt"] == 2
            return CompletionResult("Final: Correct")

    with pytest.raises(RuntimeError, match="Model call failed"):
        run(args, stage_clients=(Answer(), Judge(True)))
    output = Path(args.output)
    assert json.loads((output / "manifest.json").read_text())["status"] == "incomplete"
    args.resume = True
    run(args, stage_clients=(Answer(), Judge(False)))
    assert [(r["attempt"], r["status"]) for r in read_jsonl(output / "attempts.jsonl")] == [
        (1, "error"),
        (2, "ok"),
    ]
    assert read_jsonl(output / "predictions.jsonl")[0]["official_correct"] is True


def test_memory_shards_require_same_ranking_identity(tmp_path, monkeypatch):
    monkeypatch.setattr("sgmem.eval.shards.implementation_signature", lambda *args: {"source": "same"})
    names = ("manifest_sha256", "ranking_sha256", "source_pack_sha256")
    rows = [{"domain": "D", "category": "temporal", "id": str(i)} for i in range(2)]
    split = tmp_path / "split.json"
    write_json_atomic(split, {"dev": rows, "test": []})
    method = "lightmem"
    parts = []
    for index, row in enumerate(rows):
        directory = tmp_path / str(index)
        part = directory / method
        part.mkdir(parents=True)
        parts.append(part)
        write_json_atomic(directory / "split.json", {"dev": [row], "test": []})
        write_json_atomic(
            directory / "run-config.json",
            dict.fromkeys(
                (
                    "packages",
                    "model_files",
                    "enable_thinking",
                    "temperature",
                    "top_p",
                    "top_k",
                    "answer_max_tokens",
                    "judge_max_tokens",
                    "seed_per_call",
                )
            ),
        )
        write_json_atomic(
            part / "manifest.json",
            {
                "config": {
                    "method": method,
                    "partition": "dev",
                    "limit": None,
                    "precomputed": [str(directory)],
                },
                "status": "complete",
                "expected_questions": 1,
                "input_sha256": {},
                "project_git": {"status": "", "commit": "project"},
                "benchmark_git": {"status": "", "commit": "bench"},
                "precomputed": {"D": dict.fromkeys(names, "same")},
            },
        )
        prediction = {
            **row,
            "partition": "dev",
            "method": method,
            "status": "ok",
            "correct": True,
            "official_correct": True,
        }
        (part / "predictions.jsonl").write_text(json.dumps(prediction) + "\n")
        write_json_atomic(part / "metrics.json", {})
    result = merge_runs(parts, split, tmp_path / "aggregate", tmp_path, methods=(method,), partition="dev")
    assert result[method]["overall"]["total"] == 2
    with pytest.raises(ValueError, match="Duplicate result across shards"):
        merge_runs(
            [parts[0], *parts], split, tmp_path / "duplicate", tmp_path, methods=(method,), partition="dev"
        )

    run_config = parts[-1].parent / "run-config.json"
    runtime = json.loads(run_config.read_text())
    write_json_atomic(run_config, {**runtime, "seed_per_call": 99})
    with pytest.raises(ValueError, match="differ in protocol"):
        merge_runs(parts, split, tmp_path / "protocol", tmp_path, methods=(method,), partition="dev")
    write_json_atomic(run_config, runtime)

    manifest = parts[-1] / "manifest.json"
    payload = json.loads(manifest.read_text())
    payload["precomputed"]["D"]["ranking_sha256"] = "different"
    write_json_atomic(manifest, payload)
    with pytest.raises(ValueError, match="different completed rankings"):
        merge_runs(parts, split, tmp_path / "mismatch", tmp_path, methods=(method,), partition="dev")


def test_loopback_client_uses_configured_host_and_port(monkeypatch):
    import io

    from sgmem.core.llm import LocalClient
    from sgmem.methods.densex.extraction import HttpPropositionizer

    calls = []

    class Connection:
        def __init__(self, host, port, **kwargs):
            calls.append((host, port))

        def request(self, method, path, payload=None, headers=None):
            calls.append((method, path, headers))

        def getresponse(self):
            data = b'{"version":"test","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}'
            response = io.BytesIO(data)
            response.status = 200
            return response

        def close(self):
            pass

    monkeypatch.setattr("sgmem.core.llm.HTTPConnection", Connection)
    client = LocalClient("http://localhost:19800/v1", "test", api_key="local")
    assert client.complete("system", "question", 11) == CompletionResult("ok", finish_reason="stop")
    assert calls == [
        ("localhost", 19800),
        (
            "POST",
            "/v1/chat/completions",
            {"Content-Type": "application/json", "Authorization": "Bearer local"},
        ),
    ]
    with pytest.raises(ValueError, match="loopback"):
        HttpPropositionizer("unused", "http://example.org:19800/v1")


def test_http_completion_metadata_and_malformed_response(monkeypatch):
    from sgmem.core.llm import LocalClient

    client = LocalClient("http://localhost:19800/v1", "test")
    answers = iter(
        [
            {
                "choices": [{"message": {"content": "partial"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 12},
            },
            {"choices": [{"message": {"content": "second"}}]},
            {"choices": [{"message": {"content": "third"}}], "usage": []},
            {"choices": []},
        ]
    )
    monkeypatch.setattr(client.loopback, "chat", lambda *args, **kwargs: next(answers))
    first = client.complete("system", "question", 20)
    assert client.complete("system", "question", 20) == CompletionResult("second")
    assert first == CompletionResult("partial", {"prompt_tokens": 12}, "length")
    with pytest.raises(ValueError, match="invalid usage"):
        client.complete("system", "question", 20)
    with pytest.raises(ValueError, match="no message content"):
        client.complete("system", "question", 20)


@pytest.mark.parametrize("legacy", [False, True])
def test_hipporag_reopens_completed_index_without_rekeying(tmp_path, monkeypatch, legacy):
    import hashlib
    from types import SimpleNamespace

    from sgmem.methods.hipporag import build
    from sgmem.methods.hipporag.retriever import HippoRAGMemory

    model = tmp_path / "e5"
    cache = tmp_path / "cache"
    model.mkdir()
    cache.mkdir()
    (model / "config.json").write_text("{}")
    messages = [{"id": "m", "domain": "D", "content": "one source"}]
    memory = HippoRAGMemory(messages, cache, embedding_path=model, embedding_revision="e5", llm_revision="qa")
    prior = build._LEGACY_ADAPTER if legacy else build._PREVIOUS_ADAPTER
    previous = {**memory.identity, "adapter_sha256": prior}
    manifest = build.index_manifest_path(cache)
    write_json_atomic(manifest, {"status": "complete", "identity": previous})
    raw = manifest.read_bytes()
    calls = []
    engine = SimpleNamespace(
        passage_node_keys=["p"],
        chunk_embedding_store=SimpleNamespace(get_row=lambda key: {"content": "one source"}),
        chunk_metadata={"p": {"domain": "D", "message_ids": ["m"]}},
        prepare_retrieval_objects=lambda: None,
        close=lambda: None,
    )

    def open_engine(settings, directory, identity, *, rebuild, legacy):
        calls.append((identity, rebuild, legacy))
        return engine, None

    monkeypatch.setattr(build, "_engine", open_engine)
    build.build_index(memory, require_existing=True)
    assert calls == [
        (hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest(), False, legacy)
    ]
    assert memory.engine is engine
    assert manifest.read_bytes() == raw

    write_json_atomic(manifest, {"status": "complete", "identity": {**previous, "corpus_sha256": "changed"}})
    with pytest.raises(ValueError, match="cache identity changed"):
        build.build_index(memory, require_existing=True)
