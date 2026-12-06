"""Build a HippoRAG graph from public source messages."""

import argparse
import json
from pathlib import Path

from sgmem.core.constants import QWEN_MODEL
from sgmem.core.io import read_jsonl
from sgmem.methods.hipporag.protocol import (
    RecognitionError,
)
from sgmem.methods.hipporag.retriever import DEFAULT_LLM_BASE_URL, HippoRAGMemory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--messages", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--embedding-path", type=Path, required=True)
    parser.add_argument("--embedding-revision", required=True)
    parser.add_argument("--llm-revision", required=True)
    parser.add_argument("--llm-name", default=QWEN_MODEL)
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL)
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--synonym-threshold", type=float, default=0.8)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()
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
        memory.build()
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


if __name__ == "__main__":
    main()
