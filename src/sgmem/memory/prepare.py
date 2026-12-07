"""Export label-free inputs for Dense X, LightMem, RAPTOR and HippoRAG 2."""
# Part 3 数据准备入口。生成可核对的公开消息和问题 JSONL，供索引构建与检索使用。

import argparse
import hashlib
import html
import json
import random
from collections import Counter
from pathlib import Path

from sgmem.core.data import CATEGORIES, DOMAINS, load_messages, load_questions, messages_file, question_file
from sgmem.core.io import PROJECT_ROOT, git_info, write_json_atomic
from sgmem.eval.shards import PUBLISHED_SPLIT, load_frozen_split, row_key


def write_rows(path, rows):
    # 按固定字段排列、UTF-8 和换行计算写出字节的摘要，使下游能按原顺序重建指纹。
    digest = hashlib.sha256()
    with path.open("xb") as handle:
        for row in rows:
            raw = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
            digest.update(raw)
            handle.write(raw)
    return digest.hexdigest()


def prepare(output, benchmark, split_path, partition="dev", audit_per_domain=50):
    """Keep original domain/ID identity; labels never enter exported messages/queries."""
    output, benchmark, split_path = map(Path, (output, benchmark, split_path))
    if partition not in ("dev", "test") or audit_per_domain < 1:
        raise ValueError("Use dev/test and a positive source audit sample size")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    # 冻结划分定义问题集合。dev 与 test 沿用基准提供的完整领域语料，可以共用索引。
    split = load_frozen_split(split_path, benchmark, DOMAINS, CATEGORIES)
    selected = {row_key(row) for row in split[partition]}
    queries = []
    for domain in DOMAINS:
        for category in CATEGORIES:
            questions = load_questions(question_file(benchmark, domain, category), domain, category)
            for q in questions:
                if row_key(q) in selected:
                    # Category and ID identify the record, not features for retrieval.
                    # 显式复制字段，使原始问题对象中的参考答案与标注证据无法进入公开源包。
                    queries.append(
                        {key: q[key] for key in ("domain", "category", "id", "question", "asking_user_id")}
                    )
    if {row_key(row) for row in queries} != selected:
        raise ValueError("Public query export does not cover the frozen selection")
    output.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "purpose": "Label-free memory pipeline inputs; no inference or scored results",
        "status": "incomplete",
        "benchmark_git": git_info(benchmark),
        "project_git": git_info(PROJECT_ROOT),
        "partition": partition,
        "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "question_count": len(queries),
        "source_audit": {
            "seed": 42,
            "per_domain": audit_per_domain,
            "selection": "uniform source messages, independent of questions and answers",
        },
        "identity": "(domain, id); never collapse different source IDs by identical text",
        "visibility": "complete domain corpus, matching the published GroupMemBench baseline",
        "files": {},
        "domains": {},
    }
    write_json_atomic(output / "manifest.json", manifest)
    audit = []
    for domain in DOMAINS:
        path = messages_file(benchmark, domain)
        messages = [{"domain": domain, **row} for row in load_messages(path)]
        if not messages:
            raise ValueError(f"Empty corpus: {domain}")
        filename = f"messages-{domain}.jsonl"
        manifest["files"][filename] = write_rows(output / filename, messages)
        # 相同正文只用于统计重复程度，导出保留每个消息 ID 及其身份信息。
        bodies = [html.unescape(row["content"]).strip() for row in messages]
        counts = Counter(bodies)
        manifest["domains"][domain] = {
            "messages": len(messages),
            "groups": len({row["group"] for row in messages}),
            "distinct_bodies": len(counts),
            "duplicate_body_occurrences": len(messages) - len(counts),
            "largest_identical_body_group": max(counts.values()),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        # Reset per domain so adding another domain does not change an existing sample.
        # 用于抽取质量复核的随机样本只依赖消息与固定种子，避免按题目答案挑样本。
        indices = random.Random(42).sample(range(len(messages)), min(audit_per_domain, len(messages)))
        audit.extend(messages[i] for i in sorted(indices))
    filename = f"queries-{partition}.jsonl"
    manifest["files"][filename] = write_rows(output / filename, queries)
    manifest["files"]["extraction-audit.jsonl"] = write_rows(output / "extraction-audit.jsonl", audit)
    manifest["source_audit"]["total"] = len(audit)
    # 语料、问题、审查样本均写出后，才把状态切换为可交给下一步的完成产物。
    manifest["status"] = "complete"
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def configure_parser(parser):
    parser.add_argument("--output", required=True, help="New input directory; never overwritten")
    parser.add_argument("--benchmark", default=str(PROJECT_ROOT / "external/GroupMemBench"))
    parser.add_argument("--split", default=str(PROJECT_ROOT / PUBLISHED_SPLIT))
    parser.add_argument("--partition", choices=("dev", "test"), default="dev")
    parser.add_argument("--audit-per-domain", type=int, default=50)


def run_command(parser, args):
    result = prepare(args.output, args.benchmark, args.split, args.partition, args.audit_per_domain)
    print(
        json.dumps(
            {
                "output": str(Path(args.output).resolve()),
                "queries": result["question_count"],
                "messages": sum(d["messages"] for d in result["domains"].values()),
                "inference_calls": 0,
            },
            ensure_ascii=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    run_command(parser, parser.parse_args())


if __name__ == "__main__":
    main()
