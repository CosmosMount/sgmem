# Part 3 结构化 dev 矩阵汇总。复用逐次运行审计，将八个方法与四个基线/回复对照对齐。
"""Audit separate full-dev runs and compare every completed Part 3 configuration together."""

import argparse
import json
from pathlib import Path

from analyze_reply_qa import ROOT, check, compare, digest, key, paired, read, read_rows
from groupmem.methods.structured import STRUCTURED_METHODS


# 每个输入运行只含一个方法，便于归属 GPU 时长。逐方法核对检索探针和 QA 记录，并统计截断。
def analyze(runs, probe, bm25_audit, evidence):
    reports = {}
    for run in runs:
        methods = read(run / "run-config.json")["arguments"]["methods"]
        check(len(methods) == 1 and methods[0] in STRUCTURED_METHODS,
              "Use one method per run so that GPU cost is attributable")
        method = methods[0]
        check(method not in reports, f"Duplicate run for {method}")
        report = compare(run, bm25_audit, evidence, method, probe)
        rows = read_rows(run / method / "predictions.jsonl")
        report["truncated"] = {stage: sum(r[stage + "_finish_reason"] == "length" for r in rows)
                               for stage in ("answer", "judge")}
        reports[method] = report
    metrics = {m: reports[next(iter(reports))]["metrics"][m] for m in ("bm25", "dense")}
    questions = {key(r): {m: r[m] for m in ("bm25", "dense")}
                 for r in next(iter(reports.values()))["questions"]}
    # 回复对照沿用已归档的逐题判决，验证同一问题覆盖、划分与基准身份并记录归档哈希。
    control_hashes = {}
    first = next(iter(reports.values()))
    for method, name in (("bm25-reply", "bounded-reply-qa-dev.json"),
                         ("bm25-reply-order", "ordered-reply-qa-dev.json")):
        control = read(evidence.parent / name)
        check(len(control["questions"]) == len(questions) and {key(r) for r in control["questions"]} == set(questions),
              "Reply control coverage changed")
        check(control["source_split_sha256"] == first["source_split_sha256"]
              and control["benchmark_commit"] == first["benchmark_commit"], "Reply control source changed")
        control_hashes[method] = digest(evidence.parent / name)
        metrics[method] = control["metrics"][method]
        for row in control["questions"]:
            questions[key(row)][method] = row[method]
    for method, report in reports.items():
        metrics[method] = report["metrics"][method]
        for row in report["questions"]:
            questions[key(row)][method] = row[method]
    # 输出全 dev 方法间的配对增减与各自成本。QA GPU 时长不含检索探针和先导验证。
    return {
        "purpose": "Development selection only; test remains frozen",
        "probe": str(probe), "complete_matrix": set(reports) == set(STRUCTURED_METHODS),
        "metrics": metrics,
        "pairwise": {m: {control: paired(list(questions.values()), m, control) for control in metrics if control != m}
                     for m in reports},
        "total_qa_gpu_hours": sum(report["cost"]["gpu_hours"] for report in reports.values()),
        "cost_scope": "Formal QA runs only; CUDA retrieval probes and preflights must be added separately",
        "reply_control_sha256": control_hashes,
        "runs": reports,
    }


# --runs 为多个已完成运行，--probe 为共同检索证据，--bm25-audit 为基线调用日志。
# --evidence 指定已发布证据目录，stdout 输出 dev 汇总供后续冻结使用。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--bm25-audit", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=ROOT / "docs/evidence/part12-full-20261105")
    args = parser.parse_args()
    print(json.dumps(analyze(args.runs, args.probe, args.bm25_audit, args.evidence), ensure_ascii=False, indent=2))
