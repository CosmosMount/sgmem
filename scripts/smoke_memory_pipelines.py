"""Exercise real indexing and retrieval on a declared public message window, without QA labels."""

import argparse
import hashlib
import json
import sys
import traceback
from collections import Counter
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sgmem.core.constants import E5_REVISION, QWEN_BUILD_CONTEXT, QWEN_ENDPOINT, QWEN_MODEL, QWEN_REVISION
from sgmem.core.io import import_path, write_json_atomic
from sgmem.memory.schema import source_messages


def check_hits(hits, sources):
    ids = [hit["message"]["id"] for hit in hits]
    if len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError("The pilot must return ten distinct original messages")
    for hit in hits:
        message = hit["message"]
        if message != sources[message["domain"], message["id"]]:
            raise ValueError("Retrieval changed an original source message")
    return [{"message_id": hit["message"]["id"], "score": hit["score"]} for hit in hits]


def lightmem_coverage(manifest):
    metrics = manifest["metrics"]
    return {
        "changed_turns": sum(row.get("changed_turns", 0) for row in metrics),
        "segmentation_calls": sum(row.get("segmentation_calls", 0) for row in metrics),
        "turn_embedding_calls": sum(row["embedding_calls"].get("turn", 0) for row in metrics),
        "extraction_calls": sum(row["llm"]["add_memory"]["calls"] for row in metrics),
        "sleep_calls": sum(row["llm"]["update"]["calls"] for row in metrics),
        "sleep_mutations": sum(
            row["update_actions"].get(action, 0) for row in metrics for action in ("update", "delete")
        ),
    }


def run(args):
    raw = args.messages.read_bytes()
    messages = [json.loads(line) for line in raw.splitlines()]
    sources = source_messages(messages)
    if len({row["domain"] for row in messages}) != 1:
        raise ValueError("Use one public domain window")
    args.output.mkdir(parents=True, exist_ok=False)
    queries = [row["content"] for row in messages[:3]]
    summary = {
        "messages_sha256": hashlib.sha256(raw).hexdigest(),
        "source_count": len(messages),
        "qa_scoring": False,
        "queries": queries,
        "methods": {},
    }
    for method in args.methods:
        started = perf_counter()
        try:
            if method == "raptor":
                from sentence_transformers import SentenceTransformer
                from transformers import AutoTokenizer

                from sgmem.methods.raptor.build import (
                    LocalQwenSummarizer,
                )
                from sgmem.methods.raptor.retriever import RaptorRetriever
                from sgmem.methods.raptor.tree import RaptorTree, build_raptor

                encoder = SentenceTransformer(str(args.embedding_model), device="cpu", local_files_only=True)
                tokenizer = AutoTokenizer.from_pretrained(args.qa_model, local_files_only=True)
                summarize = LocalQwenSummarizer(
                    args.endpoint, QWEN_MODEL, tokenizer, context_tokens=QWEN_BUILD_CONTEXT
                )
                tree = build_raptor(
                    messages,
                    encoder,
                    tokenizer,
                    summarize,
                    provenance={"embedding_revision": E5_REVISION, "tokenizer_revision": QWEN_REVISION},
                )
                tree.save(args.output / "raptor.npz")
                tree = RaptorTree.load(args.output / "raptor.npz")
                retriever = RaptorRetriever(messages, tree, encoder)
                result = {
                    "nodes_by_layer": dict(Counter(node.layer for node in tree.nodes)),
                    "hits": [check_hits(retriever.retrieve(q, 10), sources) for q in queries],
                    "native": [retriever.retrieve_native(q, 10) for q in queries],
                }
                coverage = {"summary_nodes": sum(node.layer > 0 for node in tree.nodes)}
            elif method == "lightmem":
                from sgmem.methods.lightmem.build import build_lightmem
                from sgmem.methods.lightmem.retriever import LightMemIndex

                directory = args.output / "lightmem"
                manifest = build_lightmem(
                    messages,
                    directory,
                    upstream=args.vendor / "LightMem",
                    endpoint=args.endpoint,
                    model=QWEN_MODEL,
                    embedding_model=args.embedding_model,
                    compressor_model=args.compressor_model,
                    compressor_revision="5f0c82792b7ea14c6484e015b6a072009496b7f2",
                    device="cpu",
                )
                retriever = LightMemIndex.load(directory, messages[0]["domain"])
                result = {
                    "manifest": manifest,
                    "hits": [check_hits(retriever.retrieve(q, 10), sources) for q in queries],
                    "native": [retriever.retrieve_native(q, 10) for q in queries],
                }
                coverage = lightmem_coverage(manifest)
            else:
                from sgmem.methods.hipporag.build import build_index
                from sgmem.methods.hipporag.retriever import HippoRAGMemory

                retriever = HippoRAGMemory(
                    messages,
                    args.output / "hipporag2",
                    embedding_path=args.embedding_model,
                    embedding_revision=E5_REVISION,
                    llm_revision=QWEN_REVISION,
                    llm_base_url=args.endpoint,
                    embedding_device="cpu",
                )
                try:
                    with import_path(args.vendor / "HippoRAG/src"):
                        build_index(retriever)
                    result = {"graph": retriever.engine.get_graph_info(), "retrievals": []}
                    for query in queries:
                        hits, trace = retriever.retrieve_with_trace(query, 10)
                        result["retrievals"].append({"hits": check_hits(hits, sources), "trace": trace})
                    coverage = {
                        "ppr_retrievals": sum(
                            row["trace"]["recognition"]["mode"] == "ppr" for row in result["retrievals"]
                        )
                    }
                finally:
                    retriever.close()
            # Sleep can run without changing any entries.
            missing = [step for step, count in coverage.items() if step != "sleep_mutations" and not count]
            summary["methods"][method] = {
                "status": "incomplete_coverage" if missing else "complete",
                "seconds": perf_counter() - started,
                "coverage": coverage,
                "missing_coverage": missing,
                "result": result,
            }
        except Exception as exc:
            traceback.print_exc()
            summary["methods"][method] = {
                "status": "failed",
                "seconds": perf_counter() - started,
                "error": str(exc),
            }
        write_json_atomic(args.output / "summary.json", summary)
        print(method, summary["methods"][method]["status"], flush=True)
    return int(any(row["status"] != "complete" for row in summary["methods"].values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--messages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, help="Parent of the LightMem and HippoRAG checkouts")
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument("--qa-model", type=Path)
    parser.add_argument("--compressor-model", type=Path)
    parser.add_argument("--endpoint", default=QWEN_ENDPOINT)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("raptor", "lightmem", "hipporag2"),
        default=["raptor", "lightmem", "hipporag2"],
    )
    args = parser.parse_args()
    if {"lightmem", "hipporag2"}.intersection(args.methods) and args.vendor is None:
        parser.error("LightMem and HippoRAG smoke runs require --vendor")
    if "lightmem" in args.methods and args.compressor_model is None:
        parser.error("LightMem smoke runs require --compressor-model")
    if "raptor" in args.methods and args.qa_model is None:
        parser.error("RAPTOR smoke runs require --qa-model")
    raise SystemExit(run(args))
