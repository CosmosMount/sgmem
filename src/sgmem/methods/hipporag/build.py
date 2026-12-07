"""Build a HippoRAG graph from public source messages."""

import argparse
import hashlib
import json
import subprocess
from importlib import metadata
from pathlib import Path

from sgmem.core.constants import E5_MODEL, QWEN_ENDPOINT, QWEN_MODEL
from sgmem.core.embeddings import PASSAGE_PREFIX, QUERY_PREFIX
from sgmem.core.io import dir_lock, read_jsonl, write_json_atomic
from sgmem.methods.hipporag.protocol import (
    OpenIEError,
    RecognitionError,
)

UPSTREAM_COMMIT = "d5c8329422e0a0b834a15874545cb6a74b4f9b26"
_LEGACY_ADAPTER = "40908ce359b3e0f4c9c66a54d4f5c1c06c2e257da7076ee4bc7f55eb7ff1d945"
# Completed indexes from the prior layout retain their original upstream cache key.
_PREVIOUS_ADAPTER = {
    "retriever.py": "49c5536f0b8c221b2362572180a843a6e471008c10e80661f442019261bfa9af",
    "components.py": "b12655f95ce87a5403dee04a25915fdb3d4ef2d9886c7002b9a4762986a37e2e",
    "protocol.py": "076c648c267b8b8010de687a18726b548bc5b6a660706221a4de2e3eb9712721",
}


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


def build_index(memory, *, require_existing=False):
    """Build from public passages or reopen a completed index under its cache lock."""
    memory.close()
    if not require_existing:
        memory.cache_dir.mkdir(parents=True, exist_ok=True)
    elif not memory.cache_dir.is_dir():
        raise ValueError(f"A completed HippoRAG index is required: {memory.cache_dir}")
    manifest_path = index_manifest_path(memory.cache_dir)
    lock_name = (
        ".sgmem-hipporag.lock" if manifest_path.name == "sgmem-hipporag.json" else ".groupmem-hipporag.lock"
    )
    with dir_lock(memory.cache_dir / lock_name, timeout=-1):
        previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
        if manifest_path.exists() and not isinstance(previous, dict):
            raise ValueError(f"Invalid HippoRAG manifest: {manifest_path}")
        complete = previous is not None and previous.get("status") == "complete"
        if require_existing and not complete:
            raise ValueError(f"A completed HippoRAG index is required: {memory.cache_dir}")
        if previous is None and any(item.name != lock_name for item in memory.cache_dir.iterdir()):
            raise ValueError(f"Use a dedicated empty HippoRAG index directory: {memory.cache_dir}")
        previous_identity = previous.get("identity", {}) if previous else {}
        accepted = (_PREVIOUS_ADAPTER,) if complete else ()
        if require_existing:
            accepted += (_LEGACY_ADAPTER,)
        applicable = ({**memory.identity, "adapter_sha256": adapter} for adapter in accepted)
        if previous is not None and (
            (previous_identity != memory.identity and previous_identity not in applicable)
            or previous.get("status") not in {"building", "complete"}
        ):
            raise ValueError("HippoRAG cache identity changed; use a fresh index directory")
        if previous is None:
            write_json_atomic(manifest_path, {"identity": memory.identity, "status": "building"})
        engine_identity = previous_identity if complete else memory.identity
        identity = hashlib.sha256(json.dumps(engine_identity, sort_keys=True).encode()).hexdigest()
        engine, chunk = _engine(
            memory.settings,
            memory.cache_dir,
            identity,
            rebuild=previous is not None and not complete,
            legacy=engine_identity["adapter_sha256"] == _LEGACY_ADAPTER,
        )
        try:
            if not complete:
                engine.index(
                    [
                        chunk(content=body, metadata={"domain": memory.domain, "message_ids": list(ids)})
                        for body, ids in memory.passages.items()
                    ]
                )
            engine.prepare_retrieval_objects()
            if len(engine.passage_node_keys) != len(memory.passages):
                raise ValueError("HippoRAG index passage count differs from the source corpus")
            for key in engine.passage_node_keys:
                body = engine.chunk_embedding_store.get_row(key)["content"]
                memory._check_sources(body, engine.chunk_metadata.get(key, {}))
            if not complete:
                write_json_atomic(
                    manifest_path,
                    {
                        "identity": memory.identity,
                        "status": "complete",
                        "messages": len(memory.messages),
                        "graph": engine.get_graph_info(),
                    },
                )
        except BaseException as exc:
            try:
                if isinstance(exc, OpenIEError):
                    with (memory.cache_dir / "openie-errors.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(exc.trace, ensure_ascii=True, allow_nan=False) + "\n")
            finally:
                engine.close()
            raise
        memory.engine = engine
    return memory


def configure_parser(parser):
    parser.add_argument("--messages", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--embedding-path", type=Path, required=True)
    parser.add_argument("--embedding-revision", required=True)
    parser.add_argument("--llm-revision", required=True)
    parser.add_argument("--llm-name", default=QWEN_MODEL)
    parser.add_argument("--llm-base-url", default=QWEN_ENDPOINT)
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--synonym-threshold", type=float, default=0.8)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", type=int, default=50)


def run_command(parser, args):
    from sgmem.methods.hipporag.retriever import HippoRAGMemory

    if bool(args.queries) != bool(args.output) or args.top_k < 1:
        parser.error("Use --queries and --output together, with positive --top-k")
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    memory = HippoRAGMemory(
        read_jsonl(args.messages),
        args.index,
        embedding_path=args.embedding_path,
        embedding_revision=args.embedding_revision,
        llm_revision=args.llm_revision,
        llm_name=args.llm_name,
        llm_base_url=args.llm_base_url,
        embedding_device=args.embedding_device,
        workers=args.workers,
        synonym_threshold=args.synonym_threshold,
    )
    try:
        queries = []
        if args.queries:
            queries = [row for row in read_jsonl(args.queries) if row["domain"] == memory.domain]
            keys = {(row["category"], row["id"]) for row in queries}
            if not queries or len(keys) != len(queries):
                raise ValueError("Query input must contain unique questions for the index domain")
        build_index(memory)
        if queries:
            with args.output.open("x", encoding="utf-8") as handle:
                for question in queries:
                    row = {
                        "domain": memory.domain,
                        "category": question["category"],
                        "question_id": question["id"],
                    }
                    try:
                        hits, trace = memory.retrieve_with_trace(
                            question["question"], args.top_k, asking_user_id=question.get("asking_user_id")
                        )
                    except RecognitionError as exc:
                        row.update(status="error", trace={"recognition": exc.trace})
                        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        raise
                    row.update(status="ok", hits=hits, trace=trace)
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    finally:
        memory.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    run_command(parser, parser.parse_args())


if __name__ == "__main__":
    main()
