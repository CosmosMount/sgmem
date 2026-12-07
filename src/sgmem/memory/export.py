"""Load a built memory index and export rankings for one GroupMemBench domain."""
# Part 3 检索入口。对完成的索引和公开问题导出逐题排名，供共用 QA/判分流程读取。

import argparse
import json
import sys
from inspect import getmodule
from pathlib import Path

from sgmem import methods
from sgmem.core import embeddings, query, text
from sgmem.core.io import PROJECT_ROOT, module_digests, read_jsonl
from sgmem.core.retrieval import ClosableRetriever
from sgmem.memory import public_questions, public_sources, ranking, schema
from sgmem.memory.ranking import (
    ABLATIONS,
    CONTEXT_BASES,
    CONTEXT_VIEWS,
    METHODS,
    export_rankings,
)
from sgmem.methods import load_retriever


def configure_parser(parser):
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


def run_command(parser, args):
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
                "implementation_sha256": module_digests(
                    PROJECT_ROOT,
                    sys.modules[__name__],
                    ranking,
                    methods,
                    query,
                    text,
                    getmodule(type(retriever)),
                    embeddings,
                    schema,
                ),
            },
            context_view=args.context_view,
        )
    finally:
        if isinstance(retriever, ClosableRetriever):
            retriever.close()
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    run_command(parser, parser.parse_args())


if __name__ == "__main__":
    main()
