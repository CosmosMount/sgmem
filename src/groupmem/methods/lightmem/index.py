"""GroupMemBench adapter for the pinned, patched official LightMem pipeline."""
# Part 3 LightMem。分群构建压缩、短期抽取和长期记忆，保存 sleep 前后快照供同域检索。

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import html
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np


UPSTREAM_COMMIT = "80211869f55e9c2276a7e7f564356d6cb03b7d8c"
E5_REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
E5_WEIGHTS = "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1"
QWEN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DIMENSIONS = 384
E5_MAX_TOKENS = 512
E5_LENGTH_POLICY = "lossless_passage_chunks_token_weighted_mean_512"
SLEEP_TIME_POLICY = "strictly_later_source_instant_utc"
SLEEP_RESPONSE_POLICY = "single_evidence_revision_retain_target_at_1024_chars"
SLEEP_MAX_SOURCES = 10
PATCH = Path(__file__).with_name("upstream.patch")
PATCHED_SOURCE = {
    "src/lightmem/factory/memory_buffer/sensory_memory.py":
        "afda81858408c2de117ec472b09174c1a96b8628c633e21d42ae9ce26fe18a39",
    "src/lightmem/factory/memory_manager/openai.py":
        "6fb731a02f6601b41351f20ff7c56790782575723132401ed8d929117ad4fa9a",
    "src/lightmem/factory/pre_compressor/llmlingua_2.py":
        "82dff55fd1a62db2920e7e4497710cdd9c288ad1e90975b2ddf310b8e69abb88",
    "src/lightmem/factory/retriever/embeddingretriever/qdrant.py":
        "8e255fd66f9fced6378c5b4460a64dbacbde1061d21e0fae7410e7d87ed00eb7",
    "src/lightmem/memory/lightmem.py":
        "7c1c0e1467bb11da6d2090250a8f2bbb26b6a35afd1a207ffa8149d87bbf9dae",
    "src/lightmem/memory/prompts.py":
        "a94869296ba6e8f4752cac169309224c825b17fa0b01aaed16be6b9a2c3f2399",
    "src/lightmem/memory/utils.py":
        "f112351acc31618a1031f3b98732e0a5f3f52fb8754d8f5d9ffc89afae0c370a",
}
SOURCE_FIELDS = {
    "domain", "group", "id", "content", "speaker", "timestamp", "role",
    "reply_to", "phase_name", "topic",
}
STAGES = ("pre", "post")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _read_rows(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _instant(timestamp):
    # 比较的是 UTC 时间点。无时区的基准时间按 UTC 解读，相同时刻不建立更新关系。
    if timestamp.endswith("Z"):
        timestamp = timestamp[:-1] + "+00:00"
    instant = datetime.fromisoformat(timestamp)
    return instant.replace(tzinfo=timezone.utc) if instant.tzinfo is None else instant.astimezone(timezone.utc)


def _normalize(messages):
    # 保留消息身份与元数据，按领域、群组、UTC 时间和 ID 确定入库顺序。
    rows = []
    seen = set()
    for row in messages:
        if not isinstance(row, dict) or set(row) != SOURCE_FIELDS:
            raise ValueError("LightMem input must be a normalized, label-free message pack")
        for key in ("domain", "group", "id", "content", "timestamp"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"Missing LightMem message field: {key}")
        try:
            _instant(row["timestamp"])
        except ValueError as exc:
            raise ValueError(f"Invalid source timestamp for {row['id']}") from exc
        if any(value is not None and not isinstance(value, str) for key, value in row.items()
               if key in {"speaker", "role", "reply_to", "phase_name", "topic"}):
            raise ValueError(f"Invalid source metadata for {row['id']}")
        key = row["domain"], row["id"]
        if key in seen:
            raise ValueError(f"Duplicate source ID: {key}")
        seen.add(key)
        rows.append(dict(row))
    if not rows:
        raise ValueError("LightMem requires source messages")
    return sorted(rows, key=lambda row: (row["domain"], row["group"], _instant(row["timestamp"]), row["id"]))


def _turn(row):
    # 满足上游双角色轮次接口。真实消息始终作为 user 输入，附加空 assistant，不引入新的对话事实。
    content = html.unescape(row["content"]).strip()
    if not content:
        raise ValueError(f"Empty source message after normalization: {row['id']}")
    timestamp = _instant(row["timestamp"]).isoformat()
    timing = {"time_stamp": timestamp, "source_time_stamp": timestamp}
    return [
        {
            "role": "user", "content": content, "dia_id": row["id"],
            "speaker_id": row["speaker"], "speaker_name": row["speaker"],
            **timing,
        },
        {"role": "assistant", "content": "", **timing},
    ]


def _git(upstream, *args):
    result = subprocess.run(
        ["git", "-C", str(upstream), *args], capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise ValueError(f"LightMem source check failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _verify_upstream(upstream, patch=PATCH):
    # 固定提交之外只接受项目声明的补丁，逐文件校验后才允许从该工作区导入。
    upstream = Path(upstream).resolve()
    if _git(upstream, "rev-parse", "HEAD") != UPSTREAM_COMMIT:
        raise ValueError(f"Use official LightMem revision {UPSTREAM_COMMIT}")
    patch_bytes = Path(patch).read_bytes()
    changed = set(_git(upstream, "diff", "HEAD", "--name-only").splitlines())
    if changed != PATCHED_SOURCE.keys():
        raise ValueError("LightMem worktree must contain the required tracked patch")
    if _git(upstream, "ls-files", "--others", "--exclude-standard", "--", "src"):
        raise ValueError("LightMem checkout has unexpected untracked source files")
    _git(upstream, "apply", "--reverse", "--check", "--", str(Path(patch).resolve()))
    for relative_path, digest in PATCHED_SOURCE.items():
        source = (upstream / relative_path).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"LightMem patched source differs: {relative_path}")
    return upstream, hashlib.sha256(patch_bytes).hexdigest()


def _model_path(path):
    path = Path(path).resolve()
    if not (path / "config.json").is_file():
        raise ValueError(f"Expected a local model directory: {path}")
    return path


def _file_digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _verify_e5(path):
    path = _model_path(path)
    if _file_digest(path / "model.safetensors") != E5_WEIGHTS:
        raise ValueError("LightMem E5 weights differ from the frozen E5-small-v2 comparator")
    return path


def _endpoint(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.port is None or parsed.path.rstrip("/") != "/v1"
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Use a loopback OpenAI-compatible http://host:port/v1 endpoint")
    if os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("Unset OPENROUTER_API_KEY for the local LightMem worker")
    return url.rstrip("/")


class E5Encoder:
    """Encode LightMem passages, symmetric turn pairs, and retrieval queries."""

    def __init__(self, model):
        self.model = model
        self.calls = Counter()
        self.length_stats = Counter()
        if model.get_sentence_embedding_dimension() != DIMENSIONS:
            raise ValueError(f"LightMem requires the {DIMENSIONS}-dimensional E5-small-v2")
        self.tokenizer = model.tokenizer
        if model.max_seq_length != E5_MAX_TOKENS or not self.tokenizer.is_fast:
            raise ValueError(f"LightMem requires the fast E5 tokenizer with a {E5_MAX_TOKENS}-token limit")
        self._lock = Lock()

    def _token_count(self, text, *, special=True):
        return len(self.tokenizer.encode(text, add_special_tokens=special, truncation=False))

    def _split_passage(self, prefix, text):
        # _encode 只为过长事实调用。偏移来自 prefix+正文，减前缀字符数后才是正文的切点。
        chunks = []
        while self._token_count(prefix + text) > E5_MAX_TOKENS:
            offsets = self.tokenizer(prefix + text, add_special_tokens=True, truncation=False,
                                     return_offsets_mapping=True)["offset_mapping"]
            for _, end in reversed(offsets[:E5_MAX_TOKENS]):
                cut = end - len(prefix)
                # 单独重测切片时仍计入前缀和特殊 token。按原文字符切，保证所有切片拼回完整事实。
                if 0 < cut < len(text) and self._token_count(prefix + text[:cut]) <= E5_MAX_TOKENS:
                    break
            else:
                raise ValueError("E5 could not split an oversized LightMem passage")
            chunks.append(text[:cut])
            text = text[cut:]
        return [*chunks, text]

    def _encode(self, prefix, text, use):
        # 轮次比较、事实向量和检索查询都走这里，输出同一 E5 空间的 384 维向量。
        # 锁保护并发 sleep 改写中的共享编码器及统计计数。
        with self._lock:
            prefixed = prefix + text
            length = self._token_count(prefixed)
            chunks = None
            if length > E5_MAX_TOKENS:
                # 长事实无损分块，每片都计入 E5 前缀。查询与轮次向量超长时直接失败。
                if use != "passage":
                    raise ValueError(f"E5 LightMem {use} has {length} tokens and exceeds {E5_MAX_TOKENS}")
                chunks = self._split_passage(prefix, text)
                prefixed = [prefix + chunk for chunk in chunks]
            self.calls[use] += 1
            vectors = self.model.encode(prefixed, normalize_embeddings=True, convert_to_numpy=True)
            array = np.asarray(vectors, dtype=np.float32)
            if chunks is not None:
                if array.shape != (len(chunks), DIMENSIONS) or not np.isfinite(array).all():
                    raise ValueError("Invalid E5 LightMem passage chunk embeddings")
                # C 个片段得到 C×384 矩阵。weights 的第 i 项是对应切片的正文 token 数，
                # 排除前缀和特殊 token。沿切片轴计算 sum(w_i*v_i)/sum(w_i)，使长切片贡献更多。
                weights = [self._token_count(chunk, special=False) for chunk in chunks]
                average = np.average(array, axis=0, weights=weights)
                norm = np.linalg.norm(average)
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError("Invalid E5 LightMem pooled passage embedding")
                # 单位片段的加权平均通常不是单位向量，除以 L2 范数才可在 _rank 用点积比较余弦。
                array = (average / norm).astype(np.float32)
                self.length_stats["long_passages"] += 1
                self.length_stats["long_passage_chunks"] += len(chunks)
        if array.shape != (DIMENSIONS,) or not np.isfinite(array).all():
            raise ValueError(f"Invalid E5 {use} embedding")
        return array

    def embed(self, text):
        return self._encode("passage: ", text, "passage").tolist()

    def embed_turn(self, text):
        # 上游分段比较两条轮次时都走 query 前缀，保持轮次之间的比较对称。
        return self._encode("query: ", text, "turn").tolist()

    def query(self, text):
        return self._encode("query: ", text, "query")

    def get_stats(self):
        return {"total_calls": sum(self.calls.values()), "total_tokens": 0}


def _config(collection, *, endpoint, model, embedding_model, compressor_model, device, seed):
    # 上游压缩和分段可共享 LLMLingua-2，flat 抽取由本地 Qwen 生成，长期库用临时 Qdrant。
    return {
        "pre_compress": True,
        "pre_compressor": {
            "model_name": "llmlingua-2",
            "configs": {
                "llmlingua_config": {
                    "model_name": str(compressor_model), "device_map": device, "use_llmlingua2": True,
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
                "model": model, "api_key": os.getenv("SGMEM_API_KEY") or "EMPTY",
                "openai_base_url": endpoint, "seed": seed, "max_tokens": 4096,
                "temperature": 0.2, "top_p": 1.0,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            },
        },
        "index_strategy": "embedding",
        "retrieve_strategy": "embedding",
        "text_embedder": {
            "model_name": "huggingface",
            "configs": {
                "model": str(embedding_model), "embedding_dims": DIMENSIONS,
                "model_kwargs": {"device": device, "local_files_only": True},
            },
        },
        "embedding_retriever": {
            "model_name": "qdrant",
            "configs": {"collection_name": collection, "path": ":memory:",
                        "embedding_model_dims": DIMENSIONS, "on_disk": True},
        },
        "update": "offline",
    }


def _complete_response(create, params):
    """Retry a truncated response once; count both attempts in token usage."""
    # 首次达到长度上限才允许扩大输出一次。保留两次实际用量，后续由调用方验证结构。
    totals = Counter()
    for attempt in range(2):
        response = create(**dict(params, max_tokens=params["max_tokens"] * (attempt + 1)))
        if not response.choices or response.usage is None:
            raise ValueError("LightMem response has no choice or token usage, "
                             f"request_messages={_json(params.get('messages'))}")
        choice = response.choices[0]
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            totals[key] += getattr(response.usage, key)
        if choice.finish_reason == "stop":
            for key, value in totals.items():
                setattr(response.usage, key, value)
            return response
        if choice.finish_reason != "length" or attempt:
            raise ValueError(
                f"Incomplete LightMem generation: finish_reason={choice.finish_reason}, "
                f"attempts={attempt + 1}, usage={dict(totals)}, "
                f"response_tail={(choice.message.content or '')[-300:]!r}, "
                f"request_messages={_json(params.get('messages'))}"
            )


class _NativeWorker:
    """Reuse loaded models while giving each channel its own memory buffers and store."""

    def __init__(self, upstream, options):
        source = str(upstream / "src")
        sys.path.insert(0, source)
        from lightmem.factory.retriever.embeddingretriever.qdrant import Qdrant, QdrantConfig
        from lightmem.memory import lightmem as implementation

        if Path(implementation.__file__).resolve() != Path(source) / "lightmem/memory/lightmem.py":
            raise ValueError("The imported LightMem module is outside the pinned checkout")
        self.implementation = implementation
        self.qdrant = Qdrant
        self.qdrant_config = QdrantConfig
        self.memory = None
        self.options = options

    def new_group(self, name):
        if self.memory is None:
            self.memory = self.implementation.LightMemory.from_config(_config(name, **self.options))
            completions = self.memory.manager.client.chat.completions
            create = completions.create
            completions.create = lambda **params: _complete_response(create, params)
            compressor = self.memory.compressor._compressor
            if compressor.model.config.model_type != "bert":
                raise ValueError("This LightMem profile requires the pinned LLMLingua-2 BERT compressor")
            # LLMLingua 0.2.2 selects WordPiece rules by name, even for a local snapshot.
            compressor.model_name = "bert-base-multilingual-cased"
            self.memory.text_embedder = E5Encoder(self.memory.text_embedder.model)
        else:
            # 完成上一群组入库并清空缓冲后，重用模型，换用独立向量库并重置局部编号。
            self.memory.embedding_retriever.client.close()
            self.memory.embedding_retriever = self.qdrant(self.qdrant_config(
                collection_name=name, path=":memory:", embedding_model_dims=DIMENSIONS, on_disk=True,
            ))
            self.memory._sgmem_insert_index = 0
            self.memory._sgmem_topic_index = 0
        return self.memory


def _stem(domain, group):
    return hashlib.sha256(_json([domain, group]).encode()).hexdigest()[:24]


def _point_sources(point, channel):
    # 每条记忆必须保留一个首位锚点。所有来源都要能在当前群组原消息中复核。
    identity, payload = point.get("id"), point.get("payload", {})
    anchor = payload.get("anchor_dia_id")
    sources = payload.get("source_ids")
    if (not isinstance(identity, str) or not identity or not isinstance(anchor, str)
            or not isinstance(sources, list) or not sources or sources[0] != anchor
            or any(not isinstance(source, str) or source not in channel for source in sources)
            or len(sources) != len(set(sources))):
        raise ValueError(f"Invalid LightMem source lineage for entry {identity}")
    memory = payload.get("memory")
    if not isinstance(memory, str) or not memory.strip():
        raise ValueError(f"Missing factual content in LightMem entry {identity}")
    return sources


def _snapshot(memory, channel):
    # 快照保存事实文本和单位向量，元数据从锚点原消息回查，避免用生成的身份替代原字段。
    # 快照按记忆 ID 排列，每个点同时写入一条 entry 及一行向量。Qdrant 插入顺序另由检查点记录。
    points = sorted(memory.embedding_retriever.get_all(), key=lambda entry: entry["id"])
    entries = []
    vectors = []
    for point in points:
        sources = _point_sources(point, channel)
        payload = point["payload"]
        anchor = channel[sources[0]]
        entries.append({
            "id": point["id"], "text": payload["memory"], "source_ids": sources,
            "anchor_dia_id": sources[0], "time_stamp": anchor["timestamp"],
            "speaker_id": anchor["speaker"], "group": anchor["group"], "domain": anchor["domain"],
            "topic_id": payload.get("topic_id"), "entry_type": payload.get("entry_type"),
        })
        vectors.append(point["vector"])
    matrix = np.asarray(vectors, dtype=np.float32).reshape(-1, DIMENSIONS)
    if len(entries) != len(matrix) or not np.isfinite(matrix).all():
        raise ValueError("Invalid LightMem vector snapshot")
    if len(matrix) and not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-3):
        raise ValueError("Expected normalized LightMem entry vectors")
    return entries, matrix


def _ingest_group(memory, rows):
    # _build_group 给出一个群组的时间序列，调用补丁版 add_memory 做压缩、分段及事实写入。
    # 返回抽取指标和插入收据供 pre 检查点重放，Qdrant 中保留对应该批事实。
    channel = {row["id"]: row for row in rows}
    compression = Counter()
    source_compress = memory.compressor.compress
    source_propose_cut = memory.segmenter.propose_cut
    source_cut_buffer = memory.senmem_buffer_manager.cut_with_segmenter
    source_extract = memory.manager.meta_text_extract
    source_insert = memory.embedding_retriever.insert
    extracted_ids = []
    insertions = []

    def counted_compress(messages, tokenizer):
        before = [message["content"] for message in messages if message["role"] == "user"]
        compression["input_turns"] += len(before)
        compression["input_tokens"] += sum(len(tokenizer.encode(text)) for text in before)
        compact = source_compress(messages, tokenizer)
        after = [message for message in compact if message["role"] == "user"]
        compression["compressed_tokens"] += sum(len(tokenizer.encode(row["content"])) for row in after)
        compression["changed_turns"] += sum(old != current["content"] for old, current in zip(before, after))
        return compact

    def counted_propose_cut(texts):
        compression["segmentation_calls"] += 1
        cuts = source_propose_cut(texts)
        compression["coarse_boundaries"] += len(cuts)
        return cuts

    def counted_cut_buffer(*args, **kwargs):
        segments = source_cut_buffer(*args, **kwargs)
        compression["released_segments"] += len(segments)
        return segments

    def counted_extract(*, extract_list, **kwargs):
        # 上游给出批、分段、轮次的三层结构。这条轨迹核对传给抽取器的实际完整源顺序。
        extracted_ids.extend(message["dia_id"] for batch in extract_list for segment in batch
                             for message in segment if message["role"] == "user")
        return source_extract(extract_list=extract_list, **kwargs)

    def counted_insert(vectors, payloads=None, ids=None):
        # Qdrant normalizes on insertion and resolves tied neighbours by insertion order.
        original = [(identity, list(vector)) for identity, vector in zip(ids, vectors, strict=True)]
        result = source_insert(vectors=vectors, payloads=payloads, ids=ids)
        insertions.extend(original)
        return result

    counters = Counter()
    embedding_start = memory.text_embedder.calls.copy()
    length_start = memory.text_embedder.length_stats.copy()
    token_start = memory.get_token_statistics()["llm"]
    memory.compressor.compress = counted_compress
    memory.segmenter.propose_cut = counted_propose_cut
    memory.senmem_buffer_manager.cut_with_segmenter = counted_cut_buffer
    memory.manager.meta_text_extract = counted_extract
    memory.embedding_retriever.insert = counted_insert
    started = perf_counter()
    try:
        for row in rows:
            counts = memory.add_memory(_turn(row))
            counters["extraction_calls"] += counts["api_call_nums"]
        # 存量不足阈值时也需处理末尾缓冲，否则会漏掉最后几个真实轮次。
        counts = memory.add_memory([], force_segment=True, force_extract=True)
        counters["extraction_calls"] += counts["api_call_nums"]
    finally:
        memory.compressor.compress = source_compress
        memory.segmenter.propose_cut = source_propose_cut
        memory.senmem_buffer_manager.cut_with_segmenter = source_cut_buffer
        memory.manager.meta_text_extract = source_extract
        memory.embedding_retriever.insert = source_insert
    add_seconds = perf_counter() - started

    if (compression["input_turns"] != len(rows) or memory.senmem_buffer_manager.buffer
            or memory.senmem_buffer_manager.big_buffer or memory.shortmem_buffer_manager.buffer):
        raise RuntimeError("LightMem did not finish ingesting its complete channel")
    # 此检查验证抽取器收到完整历史。事实文本是否保留每个来源的细节仍由抽取质量决定。
    if extracted_ids != list(channel):
        raise RuntimeError("LightMem extraction did not receive every source turn in channel order")
    token_end = memory.get_token_statistics()["llm"]["add_memory"]
    metrics = {
        **dict(counters), **dict(compression), "rows": len(rows),
        "extraction_source_turns": len(extracted_ids), "add_seconds": add_seconds,
        "embedding_calls": dict(memory.text_embedder.calls - embedding_start),
        "embedding_length": {key: memory.text_embedder.length_stats[key] - length_start[key]
                             for key in ("long_passages", "long_passage_chunks")},
        "llm": {"add_memory": {key: value - token_start["add_memory"][key]
                               for key, value in token_end.items()}},
    }
    return metrics, insertions


def _ingestion_checkpoint(path, memory, rows, ingestion=None):
    """Save or restore the exact pre-sleep store; never persist a partial update pass."""
    # _build_group 在抽取完成后传 ingestion 保存，重试时省略 ingestion 进入加载。两条路径都返回抽取指标。
    identity = hashlib.sha256(_json(rows).encode()).hexdigest()
    channel = {row["id"]: row for row in rows}
    if ingestion is not None:
        metrics, insertions = ingestion
        _snapshot(memory, channel)
        by_id = {point["id"]: point for point in memory.embedding_retriever.get_all()}
        # Qdrant 的枚举顺序不代表插入顺序。用插入收据中的 ID 序列对齐库内 payload 和存储向量。
        ids = [identity for identity, _ in insertions]
        if len(ids) != len(set(ids)) or set(ids) != by_id.keys():
            raise ValueError("LightMem insertion record does not match its pre-sleep store")
        points = [by_id[identity] for identity in ids]
        metadata = {
            "sources_sha256": identity, "metrics": metrics,
            "points": [{"id": point["id"], "payload": point["payload"]} for point in points],
        }
        # 两个矩阵都是 M×384。vectors 用于原样重放插入，stored 是 Qdrant 归一化后的校验基准。
        vectors = np.asarray([vector for _, vector in insertions], dtype=np.float32).reshape(-1, DIMENSIONS)
        stored = np.asarray([point["vector"] for point in points], dtype=np.float32).reshape(-1, DIMENSIONS)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as output:
            np.savez(output, vectors=vectors, stored_vectors=stored, metadata=_json(metadata))
        temporary.replace(path)
        return metrics
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        vectors = saved["vectors"]
        stored = saved["stored_vectors"]
    points = metadata["points"]
    ids = [point["id"] for point in points]
    if (metadata["sources_sha256"] != identity or len(ids) != len(set(ids))
            or vectors.shape != (len(points), DIMENSIONS) or stored.shape != vectors.shape
            or not np.isfinite(vectors).all() or not np.isfinite(stored).all()):
        raise ValueError("LightMem pre-sleep checkpoint identity or vectors changed")
    if memory.embedding_retriever.get_all():
        raise ValueError("Restore a LightMem pre-sleep checkpoint only into an empty store")
    if points:
        # 按相同顺序从原向量重建空库，避免同分近邻的入库顺序改变 sleep 队列。
        memory.embedding_retriever.insert(
            vectors=vectors.tolist(), payloads=[point["payload"] for point in points], ids=ids,
        )
    actual = {point["id"]: point for point in memory.embedding_retriever.get_all()}
    restored = np.asarray([actual[identity]["vector"] for identity in ids], dtype=np.float32).reshape(-1, DIMENSIONS)
    # 按原 ID 序列提取回放结果。精确相等才证明同一批点使用了相同存储分数基础。
    if not np.array_equal(stored, restored):
        raise ValueError("LightMem restored vectors differ from the pre-sleep store")
    _snapshot(memory, channel)
    return metadata["metrics"]


def _build_group(memory, rows, score_threshold, checkpoint):
    # _build_index 为每个群组调用这里。返回 pre、post 两份事实和向量、更新事件及指标，供 _write_group 提交。
    # 单群组先持久化抽取再执行 sleep，更新中断时从 pre 重新跑整轮。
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
    events = []
    event_lock = Lock()
    update = memory.manager._call_update_llm

    # 固定补丁先选一条较晚证据。矛盾删除目标，补充时重写并重新编码，等价或无关时保留。
    # 改写恰到 1024 字符时保留原目标并记录长度拒绝，结构错误或超过该值会失败。
    def audited_update(prompt, target, candidates):
        target_sources = _point_sources(target, channel)
        candidate_sources = [_point_sources(point, channel) for point in candidates]
        result = update(prompt, target, candidates)
        event = {
            "target": target["id"], "source_ids": target_sources,
            "candidates": [point["id"] for point in candidates],
            "candidate_source_ids": candidate_sources, "action": result["action"],
            "usage": result["usage"],
            **{key: result[key] for key in ("relation", "unchanged_revision", "revision_rejected") if key in result},
        }
        if "selected_candidate_index" in result:
            # 模型给的是此次候选列表中的局部下标。落盘前转成稳定记忆 ID，便于事后追溯。
            event["selected_candidate"] = candidates[result["selected_candidate_index"]]["id"]
        with event_lock:
            events.append(event)
        return result

    started = perf_counter()
    # 对每条较新事实，用严格早于其时间的过滤条件查同群近邻，最多查 20、留 10 条旧目标。
    memory.construct_update_queue_all_entries(top_k=20, keep_top_n=10)
    queue_seconds = perf_counter() - started

    memory.manager._call_update_llm = audited_update
    started = perf_counter()
    try:
        # 补丁反转队列得到每个旧目标的较新证据，先筛相似度阈值，再按高分、较新时间、记忆 ID 排序取至多 10 条。
        # 这 10 条约束的是进入模型的来源数，和前一步每条较新事实保留的旧目标数是两个方向。
        memory.offline_update_all_entries(score_threshold=score_threshold, max_candidate_sources=SLEEP_MAX_SOURCES)
    finally:
        memory.manager._call_update_llm = update
    sleep_seconds = perf_counter() - started
    post = _snapshot(memory, channel)
    _check_updates(pre[0], post[0], events)
    token_end = memory.get_token_statistics()["llm"]["update"]
    metrics = {
        **metrics, "reused_ingestion": reused,
        "pre_entries": len(pre[0]), "post_entries": len(post[0]),
        "source_coverage": {
            stage: {
                "anchors": len({entry["anchor_dia_id"] for entry in entries}),
                "lineage": len({source for entry in entries for source in entry["source_ids"]}),
            }
            for stage, entries in (("pre", pre[0]), ("post", post[0]))
        },
        "embedding_calls": dict(Counter(metrics["embedding_calls"]) + memory.text_embedder.calls - embedding_start),
        "embedding_length": {key: metrics["embedding_length"][key]
                                  + memory.text_embedder.length_stats[key] - length_start[key]
                             for key in ("long_passages", "long_passage_chunks")},
        "llm": {**metrics["llm"], "update": {key: value - token_start[key] for key, value in token_end.items()}},
        "queue_seconds": queue_seconds, "sleep_seconds": sleep_seconds,
        "update_actions": dict(Counter(event["action"] for event in events)),
        "rejected_revisions": dict(Counter(event["revision_rejected"] for event in events
                                           if "revision_rejected" in event)),
    }
    return pre, post, sorted(events, key=lambda event: event["target"]), metrics


def _check_updates(pre, post, events):
    # 作业完成与 _read_group 加载时都调用。pre、post 和事件都按记忆 ID 对齐，并检查一目标最多一事件。
    source = {row["id"]: row for row in pre}
    surviving = {row["id"]: row for row in post}
    by_target = {event["target"]: event for event in events}
    if (len(source) != len(pre) or len(surviving) != len(post) or len(by_target) != len(events)
            or not surviving.keys() <= source.keys() or not by_target.keys() <= source.keys()):
        raise RuntimeError("Inconsistent LightMem update IDs")
    for identity, event in by_target.items():
        candidates = event["candidates"]
        if (event["action"] not in ("update", "delete", "ignore")
                or event["source_ids"] != source[identity]["source_ids"]
                or not candidates or identity in candidates or len(candidates) != len(set(candidates))
                or any(candidate not in source for candidate in candidates)
                or event["candidate_source_ids"] != [source[candidate]["source_ids"] for candidate in candidates]):
            raise RuntimeError(f"Invalid LightMem update inputs for {identity}")
        if "selected_candidate" in event and event["selected_candidate"] not in candidates:
            raise RuntimeError(f"LightMem selected evidence is outside the candidates for {identity}")
        if "revision_rejected" in event and (
                event["revision_rejected"] != "length_limit" or event["action"] != "ignore"
                or event.get("relation") != "refinement" or event.get("selected_candidate") not in candidates):
            raise RuntimeError(f"Invalid LightMem rejected revision for {identity}")
        target_time = _instant(source[identity]["time_stamp"])
        # 审计所有进入模型的候选时间，防止仅校验最终被选中的一条而放过错误队列。
        if any(_instant(source[candidate]["time_stamp"]) <= target_time for candidate in candidates):
            raise RuntimeError(f"LightMem sleep candidate is not strictly newer than {identity}")
    for identity, row in source.items():
        event = by_target.get(identity)
        actual = surviving.get(identity)
        if event is None or event["action"] == "ignore":
            if actual != row:
                raise RuntimeError(f"Unexpected change to LightMem entry {identity}")
            continue
        if event["action"] == "delete":
            if actual is not None:
                raise RuntimeError(f"LightMem deletion did not remove {identity}")
            continue
        # 更新延续目标来源并合入选中证据的 ID。若事件缺少 selected_candidate，校验器读取候选来源列表。
        evidence = ([source[event["selected_candidate"]]["source_ids"]]
                    if "selected_candidate" in event else event["candidate_source_ids"])
        # 先展开目标再展开证据，按首次出现去重。目标锚点因此仍是第一项，可稳定回查元数据。
        expected = list(dict.fromkeys(item for items in [row["source_ids"], *evidence] for item in items))
        if actual is None or actual["source_ids"] != expected:
            raise RuntimeError(f"LightMem did not record update provenance for {identity}")


def _write_group(path, result, domain, group):
    # 一次替换提交同组的 pre/post、向量和更新事件，完整产物才会被恢复路径直接复用。
    pre, post, events, metrics = result
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as output:
        np.savez(
            output, pre_vectors=pre[1], post_vectors=post[1],
            metadata=_json({"domain": domain, "group": group, "pre": pre[0], "post": post[0],
                            "updates": events, "metrics": metrics}),
        )
    temporary.replace(path)


def _read_group(path, domain, group):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        matrices = {stage: saved[f"{stage}_vectors"] for stage in STAGES}
    if (metadata["domain"], metadata["group"]) != (domain, group):
        raise ValueError(f"Wrong LightMem channel identity in {path}")
    for stage, matrix in matrices.items():
        if (matrix.shape != (len(metadata[stage]), DIMENSIONS)
                or not np.isfinite(matrix).all()):
            raise ValueError(f"Invalid LightMem {stage} array in {path}")
    _check_updates(metadata["pre"], metadata["post"], metadata["updates"])
    return metadata, matrices


def _write_manifest(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(_json(data) + "\n", encoding="utf-8")
    temporary.replace(path)


def _build_index(messages, output, protocol, new_group, *, resume=False, score_threshold=0.9):
    # 语料身份与实际配置必须匹配才能恢复。先复用完整组，再从缺失组的 pre 检查点继续。
    rows = _normalize(messages)
    source_bytes = "".join(_json(row) + "\n" for row in rows).encode()
    groups = defaultdict(list)
    for row in rows:
        groups[row["domain"], row["group"]].append(row)
    output = Path(output)
    manifest_path = output / "manifest.json"
    source_path = output / "sources.jsonl"
    expected = {
        "protocol": {**protocol, "e5_length_policy": E5_LENGTH_POLICY, "sleep_time_policy": SLEEP_TIME_POLICY},
        "sources_sha256": hashlib.sha256(source_bytes).hexdigest(), "rows": len(rows),
        "groups": [{"domain": domain, "group": group, "file": _stem(domain, group) + ".npz"}
                   for domain, group in groups],
    }
    if resume:
        # 协议内含适配器文件指纹，代码被重新格式化或只加注释也会让旧检查点身份不匹配。
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("LightMem resume inputs or configuration changed")
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != expected["sources_sha256"]:
            raise ValueError("LightMem source sidecar changed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        with source_path.open("xb") as handle:
            handle.write(source_bytes)
        _write_manifest(manifest_path, {**expected, "status": "building", "metrics": []})
    metrics = []
    for item in expected["groups"]:
        domain, group = item["domain"], item["group"]
        path = output / item["file"]
        if path.exists():
            # 完整群组先经身份、矩阵及事件验证后复用，只有这时才可丢弃遗留的 pre 检查点。
            saved, _ = _read_group(path, domain, group)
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
                handle.write(_json({"domain": domain, "group": group, "status": status,
                                    "seconds": perf_counter() - started}) + "\n")
    complete = {**expected, "status": "complete", "metrics": metrics}
    _write_manifest(manifest_path, complete)
    return complete


def build_lightmem(messages, output, *, upstream, endpoint, model, embedding_model, compressor_model,
                   compressor_revision, device="cuda", seed=42, score_threshold=0.9, resume=False):
    """Build the full native LightMem memory twice, before and after its sleep pass."""
    # CLI 把标准化语料和本地配置交到这里，核验固定补丁及模型后生成 sources.jsonl、各组快照和 manifest。
    if not isinstance(model, str) or not model.strip() or not compressor_revision.strip():
        raise ValueError("Record the served Qwen model and LLMLingua-2 revision")
    if not 0 <= score_threshold <= 1:
        raise ValueError("LightMem sleep cosine threshold must lie in [0, 1]")
    upstream, patch_hash = _verify_upstream(upstream)
    embedding_model, compressor_model = _verify_e5(embedding_model), _model_path(compressor_model)
    compressor_weights = compressor_model / "model.safetensors"
    if not compressor_weights.is_file():
        raise ValueError("Use the pinned LLMLingua-2 safetensors checkpoint")
    options = {
        "endpoint": _endpoint(endpoint), "model": model, "embedding_model": str(embedding_model),
        "compressor_model": str(compressor_model), "device": device, "seed": seed,
    }
    # 把适配器、补丁、模型文件及行为参数写入身份，区分抽取、编码、睡眠策略和运行环境。
    protocol = {
        "adapter_sha256": _file_digest(Path(__file__)),
        **options, "upstream_commit": UPSTREAM_COMMIT, "patch_sha256": patch_hash,
        "embedding_revision": E5_REVISION, "qa_revision": QWEN_REVISION,
        "embedding_weights_sha256": E5_WEIGHTS,
        "compressor_revision": compressor_revision,
        "compressor_config_sha256": _file_digest(compressor_model / "config.json"),
        "compressor_weights_sha256": _file_digest(compressor_weights),
        "packages": {name: version(name) for name in (
            "numpy", "torch", "transformers", "sentence-transformers", "llmlingua",
            "openai", "qdrant-client", "pydantic", "tiktoken", "httpx", "pyyaml",
        )},
        "score_threshold": score_threshold, "rate": 0.6, "stm_tokens": 512,
        "generation_policy": "4096_tokens_retry_length_once_at_8192",
        "sleep_response_policy": SLEEP_RESPONSE_POLICY,
        "sleep_max_candidate_sources": SLEEP_MAX_SOURCES,
        "checkpoint_policy": "atomic_pre_sleep_store_resume_with_matching_protocol",
        "update_top_k": 20, "update_keep_n": 10,
    }
    worker = _NativeWorker(upstream, options)
    return _build_index(messages, output, protocol, worker.new_group,
                        resume=resume, score_threshold=score_threshold)


class LightMemIndex:
    """Domain-wide cosine ranking over a complete LightMem memory snapshot."""

    def __init__(self, entries, vectors, messages, encoder):
        self.entries, self.vectors, self.messages, self.encoder = entries, vectors, messages, encoder
        if len({entry["id"] for entry in entries}) != len(entries):
            raise ValueError("Duplicate LightMem IDs in the domain snapshot")

    @classmethod
    def load(cls, path, domain, *, stage="post", encoder=None, device="cpu"):
        # retrieve_memories.py 从已完成索引选择 post 或 sleep 前消融 pre，读取公开领域下的全部群组。
        if stage not in STAGES:
            raise ValueError(f"Unknown LightMem snapshot: {stage}")
        path = Path(path)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            raise ValueError("LightMem index is incomplete")
        policy = manifest["protocol"]
        if (policy.get("e5_length_policy") != E5_LENGTH_POLICY
                or policy.get("sleep_time_policy") != SLEEP_TIME_POLICY):
            raise ValueError("Rebuild this LightMem index with the current encoding and sleep time policies")
        source_bytes = (path / "sources.jsonl").read_bytes()
        if hashlib.sha256(source_bytes).hexdigest() != manifest["sources_sha256"]:
            raise ValueError("LightMem source sidecar changed")
        rows = [row for row in map(json.loads, source_bytes.splitlines()) if row["domain"] == domain]
        messages = {row["id"]: row for row in rows}
        entries = []
        vectors = []
        for item in manifest["groups"]:
            if item["domain"] != domain:
                continue
            group = item["group"]
            metadata, matrices = _read_group(path / item["file"], domain, group)
            for entry in metadata[stage]:
                parent = messages.get(entry["anchor_dia_id"])
                if (parent is None or parent["group"] != group or parent["timestamp"] != entry["time_stamp"]
                        or parent["speaker"] != entry["speaker_id"] or entry["domain"] != domain
                        or not entry["source_ids"] or entry["source_ids"][0] != parent["id"]
                        or len(set(entry["source_ids"])) != len(entry["source_ids"])
                        or any(messages.get(source, {}).get("group") != group for source in entry["source_ids"])):
                    raise ValueError(f"Invalid projected LightMem source for {entry['id']}")
            # 列表与向量矩阵按同一群组顺序追加，vstack 后第 i 行仍对应第 i 个 entry。
            entries.extend(metadata[stage])
            vectors.append(matrices[stage])
        if not messages or not vectors:
            raise ValueError(f"LightMem index has no channel for {domain}")
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            model_path = _verify_e5(manifest["protocol"]["embedding_model"])
            encoder = E5Encoder(SentenceTransformer(str(model_path), device=device, local_files_only=True))
        return cls(entries, np.vstack(vectors), messages, encoder)

    def _rank(self, query, asking_user_id):
        # 原消息检索和原生检索共用打分。返回按事实行索引的相似度和排序下标。
        if not isinstance(query, str) or not query.strip():
            raise ValueError("A nonempty LightMem query is required")
        text = f"{asking_user_id} {query}" if asking_user_id else query
        vector = np.asarray(self.encoder.query(text), dtype=np.float32)
        if vector.shape != (DIMENSIONS,) or not np.isfinite(vector).all():
            raise ValueError("Invalid E5 query embedding")
        # M×384 的事实矩阵乘 384 维查询向量得到 M 个余弦分数，使用记忆 ID 打破完全同分。
        scores = self.vectors @ vector
        order = sorted(range(len(scores)), key=lambda pos: (-float(scores[pos]), self.entries[pos]["id"]))
        return scores, order

    def retrieve(self, query, top_k, *, asking_user_id=None):
        """Rank distinct original messages by their best scoring memory entry."""
        # PairedMemoryRetriever 的入口。返回原消息及获胜事实的 unit_id，后续只在候选池内重排元数据。
        if top_k < 1:
            raise ValueError("top_k must be positive")
        scores, order = self._rank(query, asking_user_id)
        hits = []
        seen = set()
        for pos in order:
            entry = self.entries[pos]
            # 从高分事实向下按 source_ids 展开，首次命中已经是该原消息的最高事实分数。
            # 同一事实的多个来源继承相同分数，并按锚点、证据来源的顺序出榜。
            for source in entry["source_ids"]:
                if source in seen:
                    continue
                hits.append({
                    "message": self.messages[source], "score": float(scores[pos]), "unit_id": entry["id"],
                })
                seen.add(source)
                if len(hits) == top_k:
                    return hits
        # sleep 删除或合并后可能缺少足够的唯一来源，显式报错以免主比较误用不完整候选池。
        raise ValueError(f"LightMem found {len(hits)} unique original messages, fewer than top_k={top_k}")

    def retrieve_native(self, query, top_k, *, asking_user_id=None):
        """Return factual entries and their source IDs for the native context track."""
        # 原生预算组保留事实文本和全部来源，避免只按锚点归因。
        if top_k < 1:
            raise ValueError("top_k must be positive")
        scores, order = self._rank(query, asking_user_id)
        return [dict(self.entries[pos], score=float(scores[pos])) for pos in order[:top_k]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", type=Path, help="Prepared sources JSONL, including domain")
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", type=Path, required=True, help="Pinned, patched official LightMem checkout")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True, help="Qwen3-8B name served by the local endpoint")
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument("--compressor-model", type=Path, required=True)
    parser.add_argument("--compressor-revision", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--score-threshold", type=float, default=0.9)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    options = vars(args).copy()
    messages, output = options.pop("messages"), options.pop("output")
    result = build_lightmem(_read_rows(messages), output, **options)
    print(_json({"output": str(output), "rows": result["rows"], "groups": len(result["groups"])}))


if __name__ == "__main__":
    main()
