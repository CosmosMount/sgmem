"""Load a built memory index and export rankings for one GroupMemBench domain."""
# Part 3 检索入口。对完成的索引和公开问题导出逐题排名，供共用 QA/判分流程读取。

import argparse
import json
import sys
from inspect import getfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sgmem.core.io import file_sha256, read_jsonl
from sgmem.memory.ranking import (
    ABLATIONS,
    CONTEXT_BASES,
    CONTEXT_VIEWS,
    METHODS,
    export_rankings,
)
from sgmem.memory.schema import public_questions, public_sources
from sgmem.methods import load_retriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*METHODS, *ABLATIONS), required=True)
    parser.add_argument(
        "--context-view",
        choices=CONTEXT_VIEWS,
        help="Export candidates for the shared native-context QA budget",
    )
    for name in ("messages", "questions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--index", type=Path, help="Completed index, except for the sentence-only control")
    parser.add_argument("--embedding-path", type=Path)
    parser.add_argument("--embedding-revision")
    parser.add_argument("--qa-tokenizer", type=Path)
    parser.add_argument("--tokenizer-revision")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--llm-name")
    parser.add_argument("--llm-revision")
    parser.add_argument(
        "--synonym-threshold",
        type=float,
        help="Raise the HippoRAG cutoff and reuse cached recognition without model calls",
    )
    args = parser.parse_args()
    if args.context_view is not None and args.method not in CONTEXT_BASES:
        parser.error("--context-view is supported for densex, lightmem and raptor")
    if args.synonym_threshold is not None and args.method != "hipporag2":
        parser.error("--synonym-threshold is supported for hipporag2")
    if (args.index is None) != (args.method == "densex-sentences"):
        parser.error("--index is required for all methods except densex-sentences")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    # 全量验证字段后，按消息领域选题。检索只接收公开问题正文和可选的询问者。
    message_rows, messages_sha = read_jsonl(args.messages, with_digest=True)
    question_rows, questions_sha = read_jsonl(args.questions, with_digest=True)
    sources = public_sources(message_rows)
    questions = public_questions(question_rows, next(iter(sources))[0])
    retriever, index, models = load_retriever(args, sources)
    try:
        implementation = [
            Path(__file__).resolve(),
            ROOT / "src/sgmem/memory/ranking.py",
            ROOT / "src/sgmem/methods/__init__.py",
            ROOT / "src/sgmem/core/query.py",
            ROOT / "src/sgmem/core/text.py",
        ]
        implementation.extend(
            (
                Path(getfile(type(retriever))).resolve(),
                ROOT / "src/sgmem/core/embeddings.py",
                ROOT / "src/sgmem/memory/schema.py",
            )
        )
        result = export_rankings(
            retriever,
            sources,
            questions,
            args.method,
            args.output,
            {
                "messages_sha256": messages_sha,
                "questions_sha256": questions_sha,
                "index": index,
                "models": models,
                "implementation_sha256": {
                    str(path.relative_to(ROOT)): file_sha256(path) for path in implementation
                },
            },
            context_view=args.context_view,
        )
    finally:
        close = getattr(retriever, "close", None)
        if close is not None:
            close()
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "domain": result["domain"],
                "questions": result["completed_queries"],
                "methods": result["methods"],
            }
        )
    )


if __name__ == "__main__":
    main()
