"""Run the pinned HippoRAG 2 retriever over one GroupMemBench domain."""

import hashlib
import json
import subprocess
from importlib import metadata
from math import isfinite
from pathlib import Path

from sgmem.core.constants import E5_MODEL, QWEN_ENDPOINT, QWEN_MODEL
from sgmem.core.embeddings import PASSAGE_PREFIX, QUERY_PREFIX
from sgmem.core.io import (
    dir_lock,
    file_sha256,
    model_fingerprint,
    read_complete_manifest,
    write_json_atomic,
)
from sgmem.core.llm import validate_loopback_v1
from sgmem.core.text import content_text, format_query
from sgmem.memory.schema import source_messages
from sgmem.methods.hipporag.protocol import OpenIEError, _openie_profile

UPSTREAM_COMMIT = "d5c8329422e0a0b834a15874545cb6a74b4f9b26"
DEFAULT_LLM_BASE_URL = QWEN_ENDPOINT


def _verify_upstream(module):
    try:
        distribution = metadata.distribution("hipporag")
        installed = Path(distribution.locate_file("hipporag/__init__.py")).resolve()
        if installed == Path(module.__file__).resolve():
            origin = json.loads(distribution.read_text("direct_url.json") or "{}")
            if origin.get("vcs_info", {}).get("commit_id") == UPSTREAM_COMMIT:
                return
    except metadata.PackageNotFoundError:
        pass

    checkout = Path(module.__file__).resolve().parents[2]
    command = ["git", "-C", str(checkout)]
    try:
        head = subprocess.check_output(
            [*command, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        clean = (
            subprocess.run(
                [*command, "diff", "--quiet", "HEAD", "--", "src/hipporag"],
                check=False,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
    except (OSError, subprocess.CalledProcessError):
        head, clean = None, False
    if head != UPSTREAM_COMMIT or not clean:
        raise ValueError(f"Use an unmodified HippoRAG checkout at {UPSTREAM_COMMIT}")


def _prune_synonyms(graph, threshold):
    """Raise the cutoff of an in-memory, source-aware HippoRAG graph."""
    if "hipporag_edge_schema" not in graph.attributes() or graph["hipporag_edge_schema"] != 1:
        raise ValueError("Synonym replay requires the pinned source-aware graph")
    removed, mixed = [], 0
    before = graph.ecount()
    for edge in graph.es.select(synonym_score_gt=0.0, synonym_score_lt=threshold):
        facts = edge["fact_source_counts"]
        passage = edge["passage_source"] is not None
        if not facts and not passage:
            removed.append(edge.index)
            continue
        weight = max(sum(facts.values()), float(passage))
        if edge["weight"] != weight:
            raise ValueError("Mixed graph edge has unexpected fact or passage weight")
        edge["synonym_score"] = 0.0
        kinds = ["fact"] if facts else []
        if passage:
            kinds.append("passage")
        edge["edge_kind"] = "+".join(kinds)
        mixed += 1
    graph.delete_edges(removed)
    return {
        "threshold": threshold,
        "edges_before": before,
        "edges_after": graph.ecount(),
        "removed_synonym_only_edges": len(removed),
        "pruned_mixed_edges": mixed,
    }


def _engine(settings, cache_dir, identity, rebuild, *, legacy=False):
    import hipporag
    from hipporag.llm import find_gateway
    from hipporag.utils.config_utils import BaseConfig
    from sentence_transformers import SentenceTransformer

    _verify_upstream(hipporag)
    from sgmem.methods.hipporag.components import (
        CheckedFilter,
        E5Adapter,
        SchemaOpenIE,
        TracedHippoRAG,
    )

    model_name = settings["llm_name"]
    if find_gateway(model_name) is not None or model_name.startswith(
        ("Transformers/", "bedrock/", "bedrock-mantle/")
    ):
        raise ValueError("Use a served Qwen model name compatible with the loopback endpoint")
    encoder = SentenceTransformer(
        settings["embedding_path"], device=settings["embedding_device"], local_files_only=True
    )

    config = BaseConfig(
        save_dir=str(cache_dir),
        openie_mode="online",
        llm_name=settings["llm_name"],
        llm_base_url=settings["llm_base_url"],
        openie_max_workers=settings["workers"],
        embedding_model_name=E5_MODEL,
        embedding_batch_size=settings["batch_size"],
        embedding_max_seq_len=512,
        vector_store_type="parquet",
        temperature=0.0,
        linking_top_k=5,
        damping=0.5,
        passage_node_weight=0.05,
        synonymy_edge_sim_threshold=settings["synonym_threshold"],
        force_index_from_scratch=rebuild,
        save_openie=False,
    )
    embedding_adapter = E5Adapter
    if legacy:
        # The upstream index stores the fully qualified producer class as a string.
        embedding_adapter = type(
            "E5",
            (E5Adapter,),
            {
                "__module__": "groupmem.methods.hipporag.index",
                "__qualname__": "_engine.<locals>.E5",
            },
        )
    engine = TracedHippoRAG(
        global_config=config,
        embedding_model=embedding_adapter(config, PASSAGE_PREFIX, encoder),
        index_identity=identity,
    )
    try:
        engine.entity_embedding_store.embedding_model = embedding_adapter(config, QUERY_PREFIX, encoder)
        engine.rerank_filter = CheckedFilter(engine)
        engine.openie = SchemaOpenIE(engine, cache_dir)
    except Exception:
        engine.close()
        raise
    return engine, hipporag.Chunk


def index_manifest_path(directory):
    current = directory / "groupmem-hipporag.json"
    historical = directory / "sgmem-hipporag.json"
    if current.exists() and historical.exists():
        raise ValueError(f"Ambiguous HippoRAG index manifests in {directory}")
    return historical if historical.exists() else current


class HippoRAGMemory:
    """Build or reopen the official graph and map ranked passages back to raw messages."""

    def __init__(
        self,
        messages,
        cache_dir,
        *,
        embedding_path,
        embedding_revision,
        llm_revision,
        llm_name=QWEN_MODEL,
        llm_base_url=DEFAULT_LLM_BASE_URL,
        embedding_device="cpu",
        batch_size=64,
        workers=8,
        synonym_threshold=0.8,
        dense_only=False,
    ):
        sources = source_messages(messages)
        domains = {key[0] for key in sources}
        if len(domains) != 1:
            raise ValueError("HippoRAG retrieval requires one domain per index")
        if min(batch_size, workers) < 1 or not -1 <= synonym_threshold <= 1:
            raise ValueError("Invalid batch size, worker count or synonym threshold")
        if not llm_revision or not embedding_revision:
            raise ValueError("Provide both pinned model revisions")
        validate_loopback_v1(llm_base_url)

        self.domain = next(iter(domains))
        self.messages = {message_id: dict(message) for (_, message_id), message in sources.items()}
        # source_order 独立保存原消息全局位置，展开多个同分 passage 时用它统一排平局。
        self.source_order = {message_id: index for index, message_id in enumerate(self.messages)}
        self.passages = {}
        for message_id, message in self.messages.items():
            body = content_text(message)
            self.passages.setdefault(body, []).append(message_id)
        self.cache_dir = Path(cache_dir).resolve()
        embedding_path = Path(embedding_path).resolve()
        if not (embedding_path / "config.json").is_file():
            raise ValueError(f"Expected a local E5 model directory: {embedding_path}")
        self.settings = {
            "llm_name": llm_name,
            "llm_base_url": llm_base_url.rstrip("/"),
            "llm_revision": llm_revision,
            "embedding_path": str(embedding_path),
            "embedding_revision": embedding_revision,
            "embedding_device": embedding_device,
            "batch_size": batch_size,
            "workers": workers,
            "synonym_threshold": synonym_threshold,
        }
        # Preserve source order, including the order of same-text source IDs.
        corpus = hashlib.sha256()
        for message in self.messages.values():
            corpus.update((json.dumps(message, sort_keys=True, ensure_ascii=False) + "\n").encode())
        openie_profile = _openie_profile()
        self.identity = {
            "upstream_commit": UPSTREAM_COMMIT,
            "adapter_sha256": {
                path.name: file_sha256(path)
                for path in (
                    Path(__file__),
                    Path(__file__).with_name("components.py"),
                    Path(__file__).with_name("protocol.py"),
                )
            },
            "openie_profile": openie_profile,
            "openie_profile_sha256": hashlib.sha256(
                json.dumps(openie_profile, sort_keys=True).encode()
            ).hexdigest(),
            "domain": self.domain,
            "corpus_sha256": corpus.hexdigest(),
            "settings": self.settings,
            "embedding_files": model_fingerprint(
                embedding_path, {".json", ".txt", ".model", ".safetensors", ".bin"}
            ),
        }
        self.engine = None
        self.dense_only = dense_only

    def build(self, *, require_existing=False):

        self.close()
        if not require_existing:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        elif not self.cache_dir.is_dir():
            raise ValueError(f"A completed HippoRAG index is required: {self.cache_dir}")
        manifest_path = index_manifest_path(self.cache_dir)
        lock_name = (
            ".sgmem-hipporag.lock"
            if manifest_path.name == "sgmem-hipporag.json"
            else ".groupmem-hipporag.lock"
        )
        with dir_lock(self.cache_dir / lock_name, timeout=-1):
            previous = (
                json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
            )
            if require_existing and (previous is None or previous.get("status") != "complete"):
                raise ValueError(f"A completed HippoRAG index is required: {self.cache_dir}")
            if previous is None and any(item.name != lock_name for item in self.cache_dir.iterdir()):
                raise ValueError(f"Use a dedicated empty HippoRAG index directory: {self.cache_dir}")
            previous_identity = previous.get("identity", {}) if previous else {}
            legacy_adapter = "40908ce359b3e0f4c9c66a54d4f5c1c06c2e257da7076ee4bc7f55eb7ff1d945"
            legacy = (
                require_existing
                and previous_identity
                and previous_identity == {**self.identity, "adapter_sha256": legacy_adapter}
            )
            if previous is not None and (
                not (legacy or previous_identity == self.identity)
                or previous.get("status") not in {"building", "complete"}
            ):
                raise ValueError("HippoRAG cache identity changed; use a fresh index directory")
            complete = previous is not None and previous["status"] == "complete"
            if previous is None:
                write_json_atomic(manifest_path, {"identity": self.identity, "status": "building"})
            identity = hashlib.sha256(
                json.dumps(previous_identity if legacy else self.identity, sort_keys=True).encode()
            ).hexdigest()
            engine, chunk = _engine(
                self.settings,
                self.cache_dir,
                identity,
                rebuild=previous is not None and not complete,
                legacy=legacy,
            )
            try:
                if not complete:
                    engine.index(
                        [
                            chunk(content=body, metadata={"domain": self.domain, "message_ids": list(ids)})
                            for body, ids in self.passages.items()
                        ]
                    )
                engine.prepare_retrieval_objects()
                if len(engine.passage_node_keys) != len(self.passages):
                    raise ValueError("HippoRAG index passage count differs from the source corpus")
                for key in engine.passage_node_keys:
                    body = engine.chunk_embedding_store.get_row(key)["content"]
                    self._check_sources(body, engine.chunk_metadata.get(key, {}))
                if not complete:
                    write_json_atomic(
                        manifest_path,
                        {
                            "identity": self.identity,
                            "status": "complete",
                            "messages": len(self.messages),
                            "graph": engine.get_graph_info(),
                        },
                    )
            except BaseException as exc:
                try:
                    if isinstance(exc, OpenIEError):
                        with (self.cache_dir / "openie-errors.jsonl").open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(exc.trace, ensure_ascii=True, allow_nan=False) + "\n")
                finally:
                    engine.close()
                raise
            self.engine = engine
        return self

    def _check_sources(self, body, metadata):
        ids = self.passages.get(body)
        if ids is None or metadata.get("domain") != self.domain or metadata.get("message_ids") != ids:
            raise ValueError("HippoRAG passage provenance differs from the source corpus")
        return ids

    def _search(self, query, top_k, asking_user_id):
        if self.engine is None:
            raise RuntimeError("Build or reopen the HippoRAG index before retrieval")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        search_query = format_query(query, asking_user_id)
        # depth 是唯一正文数，top_k 是原消息数。两者的计量单位不同，共用 index 的 DPR 只跳过图查询。
        depth = len(self.passages)
        retrieve = self.engine.retrieve_dpr if self.dense_only else self.engine.retrieve
        result = retrieve([search_query], num_to_retrieve=depth)[0]
        if not len(result.docs) == len(result.doc_scores) == len(result.doc_metadata) == depth:
            raise ValueError("HippoRAG returned an incomplete passage ranking")
        return result, search_query

    def _ranked_passages(self, result):
        seen = set()
        previous_score = float("inf")
        for rank, (body, score, passage_metadata) in enumerate(
            zip(result.docs, result.doc_scores, result.doc_metadata, strict=True), 1
        ):
            score = float(score)
            if not isfinite(score) or score > previous_score:
                raise ValueError("HippoRAG passage ranking has invalid scores")
            ids = self._check_sources(body, passage_metadata)
            if body in seen:
                raise ValueError("HippoRAG passage ranking repeats a passage")
            seen.add(body)
            previous_score = score
            yield rank, body, score, ids

    def retrieve_with_trace(self, query, top_k, *, asking_user_id=None):
        result, search_query = self._search(query, top_k, asking_user_id)
        trace_rows, expanded = [], []
        for rank, _, score, ids in self._ranked_passages(result):
            if len(expanded) >= top_k and score < trace_rows[-1]["score"]:
                break
            trace_rows.append({"rank": rank, "score": score, "message_ids": list(ids)})
            expanded.extend((message_id, score, rank) for message_id in ids)
        # All originals inherit their passage score. Source order breaks exact score ties.
        # 教学假例：同分 passage A 的来源位置为 [0, 4]，B 的来源位置为 [1]，全局排序得到 0、1、4。
        expanded.sort(key=lambda row: (-row[1], self.source_order[row[0]]))
        hits = [
            {"message": self.messages[message_id], "score": score, "passage_rank": rank}
            for message_id, score, rank in expanded[:top_k]
        ]
        if len(hits) != min(top_k, len(self.messages)):
            raise ValueError("HippoRAG result did not supply enough original messages")
        recognition = (
            {"mode": "dense_control", "candidate_triples": [], "selected_triples": []}
            if self.dense_only
            else (self.engine.recognition)
        )
        return hits, {
            "query": search_query,
            "passages": trace_rows,
            "passages_scored": len(self.passages),
            "expanded_candidates": len(expanded),
            "recognition": recognition,
        }

    def retrieve(self, query, top_k, *, asking_user_id=None):
        return self.retrieve_with_trace(query, top_k, asking_user_id=asking_user_id)[0]

    def retrieve_native(self, query, top_k, *, asking_user_id=None):
        from itertools import islice

        result, _ = self._search(query, top_k, asking_user_id)
        return [
            {"unit_id": ids[0], "text": body, "score": score, "source_ids": list(ids)}
            for _, body, score, ids in islice(self._ranked_passages(result), top_k)
        ]

    def prune_synonyms(self, threshold, *, cache_only=True):
        if (
            self.engine is None
            or self.dense_only
            or not self.settings["synonym_threshold"] < threshold <= 1.0
        ):
            raise ValueError("Use a higher synonym threshold on a completed HippoRAG graph")
        if cache_only:
            import httpx

            def fail_on_cache_miss(request):
                raise RuntimeError("Export the original graph rankings before replaying the synonym cutoff")

            # Keep the upstream provider class and cache keys. A cache hit never enters HTTP.
            provider = self.engine.extraction_llm
            client = provider.openai_client
            blocked = httpx.Client(event_hooks={"request": [fail_on_cache_miss]}, trust_env=False)
            provider.openai_client = client.with_options(http_client=blocked, max_retries=0)
            client.close()
        return _prune_synonyms(self.engine.graph, threshold)

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None


def load_retriever(args, messages, index):
    origin = {"path": str(index)} if index is not None else {}
    state, checksum = read_complete_manifest(index_manifest_path(index))
    settings = dict(state["identity"]["settings"])
    for key in ("embedding_path", "embedding_revision", "llm_revision", "llm_base_url", "llm_name"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = str(value)
    if settings["embedding_device"] != "cpu":
        raise ValueError("Rank export requires a HippoRAG index configured with CPU embeddings")
    dense_only = args.method == "hipporag2-dpr"
    if dense_only:
        settings["dense_only"] = True
    threshold = getattr(args, "synonym_threshold", None)
    if threshold is not None and (dense_only or not settings["synonym_threshold"] < threshold <= 1.0):
        raise ValueError("Use a higher synonym threshold on the completed HippoRAG graph")
    retriever = HippoRAGMemory(messages, index, **settings).build(require_existing=True)
    provenance = {
        **origin,
        "manifest_sha256": checksum,
        "identity": state["identity"],
        "retrieval": "dpr" if dense_only else "graph",
    }
    if threshold is not None:
        try:
            provenance["synonym_replay"] = retriever.prune_synonyms(threshold)
            provenance["recognition_cache_only"] = True
        except Exception:
            retriever.close()
            raise
    return retriever, provenance, {}
