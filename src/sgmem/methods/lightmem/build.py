"""Build and audit a LightMem index, including the offline sleep pass."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from sgmem.core.constants import E5_REVISION, E5_WEIGHTS, QWEN_REVISION
from sgmem.core.io import (
    dir_lock,
    file_sha256,
    import_path,
    package_versions,
    read_jsonl,
    read_matching_manifest,
    write_json_atomic,
    write_npz_atomic,
)
from sgmem.core.llm import validate_loopback_v1
from sgmem.methods.lightmem.encoder import E5Encoder
from sgmem.methods.lightmem.sleep import apply_sleep_updates, build_update_queues
from sgmem.methods.lightmem.snapshot import (
    DIMENSIONS,
    E5_LENGTH_POLICY,
    SLEEP_MAX_SOURCES,
    SLEEP_RESPONSE_POLICY,
    SLEEP_TIME_POLICY,
    UPSTREAM_COMMIT,
    check_updates,
    local_model_path,
    normalize_sources,
    point_sources,
    read_group,
    snapshot_json,
    source_instant,
    verify_e5,
)

PATCH = Path(__file__).with_name("upstream.patch")


def _turn(row):
    content = html.unescape(row["content"]).strip()
    if not content:
        raise ValueError(f"Empty source message after normalization: {row['id']}")
    timestamp = source_instant(row["timestamp"]).isoformat()
    timing = {"time_stamp": timestamp, "source_time_stamp": timestamp}
    return [
        {
            "role": "user",
            "content": content,
            "dia_id": row["id"],
            "speaker_id": row["speaker"],
            "speaker_name": row["speaker"],
            **timing,
        },
        {"role": "assistant", "content": "", **timing},
    ]


def _git(upstream, *args):
    result = subprocess.run(
        ["git", "-C", str(upstream), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(f"LightMem source check failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _verify_upstream(upstream, patch=PATCH):
    upstream = Path(upstream).resolve()
    if _git(upstream, "rev-parse", "HEAD") != UPSTREAM_COMMIT:
        raise ValueError(f"Use official LightMem revision {UPSTREAM_COMMIT}")
    patch_bytes = Path(patch).read_bytes()
    changed = set(_git(upstream, "diff", "HEAD", "--name-only").splitlines())
    expected = {"src/lightmem/memory/lightmem.py", "src/lightmem/memory/utils.py"}
    if changed != expected or _git(upstream, "ls-files", "--others", "--exclude-standard", "--", "src"):
        raise ValueError("Use the pinned LightMem checkout with only the current project patch applied")
    _git(upstream, "apply", "--reverse", "--check", "--", str(Path(patch).resolve()))
    return upstream, hashlib.sha256(patch_bytes).hexdigest()


def _endpoint(url):
    validate_loopback_v1(url, require_port=True)
    if os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("Unset OPENROUTER_API_KEY for the local LightMem worker")
    return url.rstrip("/")


def _config(collection, *, endpoint, model, embedding_model, compressor_model, device, seed):
    return {
        "pre_compress": True,
        "pre_compressor": {
            "model_name": "llmlingua-2",
            "configs": {
                "llmlingua_config": {
                    "model_name": str(compressor_model),
                    "device_map": device,
                    "use_llmlingua2": True,
                },
                "compress_config": {"instruction": "", "rate": 0.6, "target_token": -1},
            },
        },
        "topic_segment": True,
        "precomp_topic_shared": True,
        "topic_segmenter": {"model_name": "llmlingua-2", "configs": {}},
        "messages_use": "user_only",
        "metadata_generate": True,
        "text_summary": True,
        "extraction_mode": "flat",
        "memory_manager": {
            "model_name": "openai",
            "configs": {
                "model": model,
                "api_key": os.getenv("GROUPMEM_API_KEY") or os.getenv("SGMEM_API_KEY") or "EMPTY",
                "openai_base_url": endpoint,
                "seed": seed,
                "max_tokens": 4096,
                "temperature": 0.2,
                "top_p": 1.0,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            },
        },
        "index_strategy": "embedding",
        "retrieve_strategy": "embedding",
        "text_embedder": {
            "model_name": "huggingface",
            "configs": {
                "model": str(embedding_model),
                "embedding_dims": DIMENSIONS,
                "model_kwargs": {"device": device, "local_files_only": True},
            },
        },
        "embedding_retriever": {
            "model_name": "qdrant",
            "configs": {
                "collection_name": collection,
                "path": ":memory:",
                "embedding_model_dims": DIMENSIONS,
                "on_disk": True,
            },
        },
        "update": "offline",
    }


class _NativeWorker:
    """Reuse models while giving each channel an independent store and audit."""

    def __init__(self, upstream, options):
        source = upstream / "src"
        with import_path(source):
            from lightmem.memory import lightmem as implementation

            if Path(implementation.__file__).resolve() != source / "lightmem/memory/lightmem.py":
                raise ValueError("The imported LightMem module is outside the pinned checkout")
            from lightmem.configs.retriever.embeddingretriever.qdrant import (
                QdrantConfig,
            )

            from sgmem.methods.lightmem.components import (
                AuditedLightMemory,
                RangeQdrant,
            )

        self.memory_class = AuditedLightMemory
        self.qdrant = RangeQdrant
        self.qdrant_config = QdrantConfig
        self.memory = None
        self.options = options

    def new_group(self, name):
        if self.memory is None:
            self.memory = self.memory_class.from_config(_config(name, **self.options))
            self.memory.text_embedder = E5Encoder(self.memory.text_embedder.model)
        else:
            self.memory.embedding_retriever.client.close()
            self.memory.embedding_retriever = self.qdrant(
                self.qdrant_config(
                    collection_name=name,
                    path=":memory:",
                    embedding_model_dims=DIMENSIONS,
                    on_disk=True,
                )
            )
            self.memory._memory_insert_index = 0
            self.memory._extraction_topic_index = 0
        self.memory.compressor.counts.clear()
        self.memory.segmenter.counts.clear()
        self.memory.senmem_buffer_manager.counts.clear()
        self.memory.manager.extracted_ids.clear()
        self.memory.manager.events.clear()
        return self.memory

    def close(self):
        if self.memory is not None:
            self.memory.embedding_retriever.client.close()
            self.memory.manager.client.close()


def _stem(domain, group):
    return hashlib.sha256(snapshot_json([domain, group]).encode()).hexdigest()[:24]


def _snapshot(memory, channel):
    points = sorted(memory.embedding_retriever.get_all(), key=lambda entry: entry["id"])
    entries = []
    vectors = []
    for point in points:
        sources = point_sources(point, channel)
        payload = point["payload"]
        anchor = channel[sources[0]]
        entries.append(
            {
                "id": point["id"],
                "text": payload["memory"],
                "source_ids": sources,
                "anchor_dia_id": sources[0],
                "time_stamp": anchor["timestamp"],
                "speaker_id": anchor["speaker"],
                "group": anchor["group"],
                "domain": anchor["domain"],
                "topic_id": payload.get("topic_id"),
                "entry_type": payload.get("entry_type"),
            }
        )
        vectors.append(point["vector"])
    matrix = np.asarray(vectors, dtype=np.float32).reshape(-1, DIMENSIONS)
    if len(entries) != len(matrix) or not np.isfinite(matrix).all():
        raise ValueError("Invalid LightMem vector snapshot")
    if len(matrix) and not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-3):
        raise ValueError("Expected normalized LightMem entry vectors")
    return entries, matrix


def _ingest_group(memory, rows):
    channel = {row["id"]: row for row in rows}
    counters = Counter()
    embedding_start = memory.text_embedder.calls.copy()
    length_start = memory.text_embedder.length_stats.copy()
    token_start = memory.get_token_statistics()["llm"]
    started = perf_counter()
    for row in rows:
        counts = memory.add_memory(_turn(row))
        counters["extraction_calls"] += counts["api_call_nums"]
    counts = memory.add_memory([], force_segment=True, force_extract=True)
    counters["extraction_calls"] += counts["api_call_nums"]
    compression = {
        **memory.compressor.counts,
        **memory.segmenter.counts,
        **memory.senmem_buffer_manager.counts,
    }
    extracted_ids = memory.manager.extracted_ids
    insertions = memory.embedding_retriever.insertions
    add_seconds = perf_counter() - started

    if (
        compression.get("input_turns", 0) != len(rows)
        or memory.senmem_buffer_manager.buffer
        or memory.senmem_buffer_manager.big_buffer
        or memory.shortmem_buffer_manager.buffer
    ):
        raise RuntimeError("LightMem did not finish ingesting its complete channel")
    if extracted_ids != list(channel):
        raise RuntimeError("LightMem extraction did not receive every source turn in channel order")
    token_end = memory.get_token_statistics()["llm"]["add_memory"]
    metrics = {
        **dict(counters),
        **dict(compression),
        "rows": len(rows),
        "extraction_source_turns": len(extracted_ids),
        "add_seconds": add_seconds,
        "embedding_calls": dict(memory.text_embedder.calls - embedding_start),
        "embedding_length": {
            key: memory.text_embedder.length_stats[key] - length_start[key]
            for key in ("long_passages", "long_passage_chunks")
        },
        "llm": {
            "add_memory": {key: value - token_start["add_memory"][key] for key, value in token_end.items()}
        },
    }
    return metrics, insertions


def _ingestion_checkpoint(path, memory, rows, ingestion=None):
    """Save or restore the exact pre-sleep store; never persist a partial update pass."""
    identity = hashlib.sha256(snapshot_json(rows).encode()).hexdigest()
    channel = {row["id"]: row for row in rows}
    if ingestion is not None:
        metrics, insertions = ingestion
        _snapshot(memory, channel)
        by_id = {point["id"]: point for point in memory.embedding_retriever.get_all()}
        ids = [identity for identity, _ in insertions]
        if len(ids) != len(set(ids)) or set(ids) != by_id.keys():
            raise ValueError("LightMem insertion record does not match its pre-sleep store")
        points = [by_id[identity] for identity in ids]
        metadata = {
            "sources_sha256": identity,
            "metrics": metrics,
            "points": [{"id": point["id"], "payload": point["payload"]} for point in points],
        }
        # 两个矩阵都是 M×384。vectors 用于原样重放插入，stored 是 Qdrant 归一化后的校验基准。
        vectors = np.asarray([vector for _, vector in insertions], dtype=np.float32).reshape(-1, DIMENSIONS)
        stored = np.asarray([point["vector"] for point in points], dtype=np.float32).reshape(-1, DIMENSIONS)
        write_npz_atomic(path, vectors=vectors, stored_vectors=stored, metadata=snapshot_json(metadata))
        return metrics
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        vectors = saved["vectors"]
        stored = saved["stored_vectors"]
    points = metadata["points"]
    ids = [point["id"] for point in points]
    if (
        metadata["sources_sha256"] != identity
        or len(ids) != len(set(ids))
        or vectors.shape != (len(points), DIMENSIONS)
        or stored.shape != vectors.shape
        or not np.isfinite(vectors).all()
        or not np.isfinite(stored).all()
    ):
        raise ValueError("LightMem pre-sleep checkpoint identity or vectors changed")
    if memory.embedding_retriever.get_all():
        raise ValueError("Restore a LightMem pre-sleep checkpoint only into an empty store")
    if points:
        # 按相同顺序从原向量重建空库，避免同分近邻的入库顺序改变 sleep 队列。
        memory.embedding_retriever.insert(
            vectors=vectors.tolist(),
            payloads=[point["payload"] for point in points],
            ids=ids,
        )
    actual = {point["id"]: point for point in memory.embedding_retriever.get_all()}
    restored = np.asarray([actual[identity]["vector"] for identity in ids], dtype=np.float32).reshape(
        -1, DIMENSIONS
    )
    # 按原 ID 序列提取回放结果。精确相等才证明同一批点使用了相同存储分数基础。
    if not np.array_equal(stored, restored):
        raise ValueError("LightMem restored vectors differ from the pre-sleep store")
    _snapshot(memory, channel)
    return metadata["metrics"]


def _build_group(memory, rows, score_threshold, checkpoint):
    channel = {row["id"]: row for row in rows}
    reused = checkpoint.is_file()
    if reused:
        metrics = _ingestion_checkpoint(checkpoint, memory, rows)
    else:
        ingestion = _ingest_group(memory, rows)
        metrics = _ingestion_checkpoint(checkpoint, memory, rows, ingestion)
    pre = _snapshot(memory, channel)
    embedding_start = memory.text_embedder.calls.copy()
    length_start = memory.text_embedder.length_stats.copy()
    token_start = memory.get_token_statistics()["llm"]["update"]
    memory.manager.channel = channel
    events = memory.manager.events

    started = perf_counter()
    # 对每条较新事实，用严格早于其时间的过滤条件查同群近邻，最多查 20、留 10 条旧目标。
    build_update_queues(memory.embedding_retriever)
    queue_seconds = perf_counter() - started

    started = perf_counter()
    apply_sleep_updates(memory, score_threshold)
    sleep_seconds = perf_counter() - started
    post = _snapshot(memory, channel)
    check_updates(pre[0], post[0], events)
    token_end = memory.get_token_statistics()["llm"]["update"]
    metrics = {
        **metrics,
        "reused_ingestion": reused,
        "pre_entries": len(pre[0]),
        "post_entries": len(post[0]),
        "source_coverage": {
            stage: {
                "anchors": len({entry["anchor_dia_id"] for entry in entries}),
                "lineage": len({source for entry in entries for source in entry["source_ids"]}),
            }
            for stage, entries in (("pre", pre[0]), ("post", post[0]))
        },
        "embedding_calls": dict(
            Counter(metrics["embedding_calls"]) + memory.text_embedder.calls - embedding_start
        ),
        "embedding_length": {
            key: metrics["embedding_length"][key] + memory.text_embedder.length_stats[key] - length_start[key]
            for key in ("long_passages", "long_passage_chunks")
        },
        "llm": {
            **metrics["llm"],
            "update": {key: value - token_start[key] for key, value in token_end.items()},
        },
        "queue_seconds": queue_seconds,
        "sleep_seconds": sleep_seconds,
        "update_actions": dict(Counter(event["action"] for event in events)),
        "rejected_revisions": dict(
            Counter(event["revision_rejected"] for event in events if "revision_rejected" in event)
        ),
    }
    return pre, post, sorted(events, key=lambda event: event["target"]), metrics


def _write_group(path, result, domain, group):
    pre, post, events, metrics = result
    write_npz_atomic(
        path,
        pre_vectors=pre[1],
        post_vectors=post[1],
        metadata=snapshot_json(
            {
                "domain": domain,
                "group": group,
                "pre": pre[0],
                "post": post[0],
                "updates": events,
                "metrics": metrics,
            }
        ),
    )


def _build_index(messages, output, protocol, new_group, *, resume=False, score_threshold=0.9):
    rows = normalize_sources(messages)
    source_bytes = "".join(snapshot_json(row) + "\n" for row in rows).encode()
    groups = defaultdict(list)
    for row in rows:
        groups[row["domain"], row["group"]].append(row)
    output = Path(output)
    manifest_path = output / "manifest.json"
    source_path = output / "sources.jsonl"
    expected = {
        "protocol": {
            **protocol,
            "e5_length_policy": E5_LENGTH_POLICY,
            "sleep_time_policy": SLEEP_TIME_POLICY,
        },
        "sources_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "rows": len(rows),
        "groups": [
            {"domain": domain, "group": group, "file": _stem(domain, group) + ".npz"}
            for domain, group in groups
        ],
    }
    if resume:
        read_matching_manifest(
            manifest_path, expected, error="LightMem resume inputs or configuration changed"
        )
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != expected["sources_sha256"]:
            raise ValueError("LightMem source sidecar changed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        with source_path.open("xb") as handle:
            handle.write(source_bytes)
        write_json_atomic(
            manifest_path,
            {**expected, "status": "building", "metrics": []},
            indent=None,
            sort_keys=True,
            allow_nan=False,
        )
    metrics = []
    for item in expected["groups"]:
        domain, group = item["domain"], item["group"]
        path = output / item["file"]
        if path.exists():
            saved, _ = read_group(path, domain, group)
            path.with_suffix(".pre.npz").unlink(missing_ok=True)
            metrics.append(saved["metrics"])
            continue
        started = perf_counter()
        status = "failed"
        try:
            checkpoint = path.with_suffix(".pre.npz")
            result = _build_group(new_group(path.stem), groups[domain, group], score_threshold, checkpoint)
            _write_group(path, result, domain, group)
            checkpoint.unlink()
            metrics.append(result[3])
            status = "complete"
        finally:
            with (output / "attempts.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(
                    snapshot_json(
                        {
                            "domain": domain,
                            "group": group,
                            "status": status,
                            "seconds": perf_counter() - started,
                        }
                    )
                    + "\n"
                )
    complete = {**expected, "status": "complete", "metrics": metrics}
    write_json_atomic(manifest_path, complete, indent=None, sort_keys=True, allow_nan=False)
    return complete


def build_lightmem(
    messages,
    output,
    *,
    upstream,
    endpoint,
    model,
    embedding_model,
    compressor_model,
    compressor_revision,
    device="cuda",
    seed=42,
    score_threshold=0.9,
    resume=False,
):
    """Build the full native LightMem memory twice, before and after its sleep pass."""
    if not isinstance(model, str) or not model.strip() or not compressor_revision.strip():
        raise ValueError("Record the served Qwen model and LLMLingua-2 revision")
    if not 0 <= score_threshold <= 1:
        raise ValueError("LightMem sleep cosine threshold must lie in [0, 1]")
    upstream, patch_hash = _verify_upstream(upstream)
    embedding_model, compressor_model = verify_e5(embedding_model), local_model_path(compressor_model)
    compressor_weights = compressor_model / "model.safetensors"
    if not compressor_weights.is_file():
        raise ValueError("Use the pinned LLMLingua-2 safetensors checkpoint")
    options = {
        "endpoint": _endpoint(endpoint),
        "model": model,
        "embedding_model": str(embedding_model),
        "compressor_model": str(compressor_model),
        "device": device,
        "seed": seed,
    }
    protocol = {
        "adapter_sha256": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("build.py", "components.py", "snapshot.py", "encoder.py", "sleep.py")
        },
        **options,
        "upstream_commit": UPSTREAM_COMMIT,
        "patch_sha256": patch_hash,
        "embedding_revision": E5_REVISION,
        "qa_revision": QWEN_REVISION,
        "embedding_weights_sha256": E5_WEIGHTS,
        "compressor_revision": compressor_revision,
        "compressor_config_sha256": file_sha256(compressor_model / "config.json"),
        "compressor_weights_sha256": file_sha256(compressor_weights),
        "packages": package_versions(
            (
                "numpy",
                "torch",
                "transformers",
                "sentence-transformers",
                "llmlingua",
                "openai",
                "qdrant-client",
                "pydantic",
                "tiktoken",
                "httpx",
                "pyyaml",
            )
        ),
        "score_threshold": score_threshold,
        "rate": 0.6,
        "stm_tokens": 512,
        "generation_policy": "4096_tokens_retry_length_once_at_8192",
        "sleep_response_policy": SLEEP_RESPONSE_POLICY,
        "sleep_max_candidate_sources": SLEEP_MAX_SOURCES,
        "checkpoint_policy": "atomic_pre_sleep_store_resume_with_matching_protocol",
        "update_top_k": 20,
        "update_keep_n": 10,
    }
    worker = _NativeWorker(upstream, options)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dir_lock(output.with_name(output.name + ".lock")):
            return _build_index(
                messages, output, protocol, worker.new_group, resume=resume, score_threshold=score_threshold
            )
    finally:
        worker.close()


def configure_parser(parser):
    parser.add_argument("messages", type=Path, help="Prepared sources JSONL, including domain")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--upstream", type=Path, required=True, help="Pinned, patched official LightMem checkout"
    )
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True, help="Qwen3-8B name served by the local endpoint")
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument("--compressor-model", type=Path, required=True)
    parser.add_argument("--compressor-revision", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--score-threshold", type=float, default=0.9)
    parser.add_argument("--resume", action="store_true")


def run_command(parser, args):
    options = vars(args).copy()
    messages, output = options.pop("messages"), options.pop("output")
    result = build_lightmem(read_jsonl(messages), output, **options)
    print(snapshot_json({"output": str(output), "rows": result["rows"], "groups": len(result["groups"])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    run_command(parser, parser.parse_args())


if __name__ == "__main__":
    main()
