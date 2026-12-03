# Part 3 dev QA 对照审计。把回复/结构化运行的检索、调用、判决连回 Part 1 固定对照。
# 历史复核边界：本脚本下方固定读取 src/groupmem 路径，不能直接审计 src/sgmem 布局的旧提交。
# 旧原始运行应使用其原始审计版本；当前归档计数可用 verify_part12_evidence.py 离线核验。
"""Compare a full retrieval dev run to archived controls and its matching retrieval probe."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

from analyze_full_baselines import ROOT, key, read_rows
from groupmem.qa import official_correct, summarize
from groupmem.methods.structured import STRUCTURED_METHODS
from groupmem.shards import implementation_signature, partition_map


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


# compare 两次调用本函数。返回 {(题目键, 阶段): 调用记录}，供最终预测和两侧提示对齐。
def audit_calls(path, method, dev, *, allow_other_partitions=False, attempts=None):
    """Match each saved prediction to its successful attempt, retaining the full audit on disk."""
    calls = {}
    for row in read_rows(path):
        q = row["question"]
        qid = key(q)
        # 归档 BM25 日志包含全部划分，只有这一侧允许略过非 dev。新运行中的越界题触发校验。
        if allow_other_partitions and qid not in dev:
            continue
        call = qid, row["stage"]
        check(q["method"] == method and qid in dev and row["stage"] in ("answer", "judge"),
              f"Unexpected or duplicate call: {call}")
        # 新方法的最终尝试号来自 predictions。旧归档没有重试映射时按第 1 次处理。
        expected_attempt = attempts[qid] if attempts is not None else 1
        attempt = q.get("attempt", 1)
        check(isinstance(attempt, int) and 1 <= attempt <= expected_attempt, f"Unexpected attempt: {call}")
        # 早先调用仍在磁盘日志中，compare 后续单独计成本。这里保留最终尝试的每个阶段。
        if attempt < expected_attempt:
            continue
        check(call not in calls, f"Unexpected or duplicate call: {call}")
        calls[call] = row
    # 题目与两个阶段的笛卡尔积给出全部必需键。例如 179 道 dev 题应有 358 条最终调用。
    check(set(calls) == {(qid, stage) for qid in dev for stage in ("answer", "judge")}, "Incomplete call audit")
    return calls


# compare、dev 矩阵与冻结 test 都复用此配对函数。每行已对齐同一道题的两种官方判分。
def paired(rows, method, control):
    # 仅实验方法正确算 gain，仅对照正确算 loss。两边同对错都留在题数分母，净增是 gain − loss。
    gains = sum(r[method] and not r[control] for r in rows)
    losses = sum(r[control] and not r[method] for r in rows)
    return {"questions": len(rows), "gained": gains, "lost": losses, "net": gains - losses}


# compare 按字段将同一表切为 changed 与 unchanged，每组的 questions 仅计本组题数。
# 例如上下文变化组有 12 题，gain 3、loss 1，则净增 2 题，准确率差为 2/12。
def paired_by_context(rows, method, control, field):
    return {"all": paired(rows, method, control),
            "changed": paired([r for r in rows if r[field]], method, control),
            "unchanged": paired([r for r in rows if not r[field]], method, control)}


# 以历史 Git 提交的 runner AST 核对唯一允许的调度差异，即题干与公开提问者分开传参。
def check_query_dispatch(root, commit, baseline_commit):
    """Only the reviewed separation of question text and asker may differ in the runner."""
    def source(revision):
        return subprocess.check_output(["git", "-C", str(root), "show", f"{revision}:src/groupmem/runner.py"], text=True)
    expected = source(baseline_commit).replace(
        '                            query = f"{asker} {q[\'question\']}" if asker else q["question"]\n', "")
    expected = expected.replace('retriever.retrieve(query, args.top_k)',
                                'retriever.retrieve(q["question"], args.top_k, asking_user_id=asker)')
    check(ast.dump(ast.parse(expected)) == ast.dump(ast.parse(source(commit))),
          "Runner differs beyond the reviewed public query dispatch")


def compare(run, bm25_audit, evidence, method="bm25-reply", probe_file=None):
    folder = run / method
    reference = read(evidence / "provenance.json")
    ordered = method == "bm25-reply-order"
    structured = method in STRUCTURED_METHODS
    if structured and probe_file is None:
        raise ValueError("Structured comparisons require the exact clean-commit retrieval probe")
    probe = read(probe_file or evidence.parent / ("ordered-reply-dev.json" if ordered else "bounded-reply-dev.json"))
    # 先锁定 dev 覆盖、数据与 prompt 文件、模型解码协议和干净源码，再对齐逐题结果。
    manifest, runtime = read(folder / "manifest.json"), read(run / "run-config.json")
    cfg = manifest["config"]
    dev = {k for k, p in partition_map(read(evidence / "split.json")).items() if p == "dev"}
    check(runtime["finished"] and manifest["status"] == "complete" and cfg["partition"] == "dev"
          and cfg["method"] == method, f"Expected a completed {method} development run")
    check(partition_map(read(run / "split.json")) == dict.fromkeys(dev, "dev")
          and len(dev) == probe["dev_questions"] == manifest["expected_questions"], "Development split mismatch")
    check(digest(evidence / "split.json") == runtime["source_split_sha256"] == reference["split_sha256"]
          == probe["split_sha256"], "Published split hash mismatch")
    check(not manifest["project_git"]["status"] and not manifest["benchmark_git"]["status"]
          and manifest["benchmark_git"]["commit"] == reference["benchmark_commit"] == probe["benchmark_commit"],
          "Code or benchmark provenance mismatch")
    check(all(runtime[k] == v for k, v in reference["runtime"].items()), "Model, packages or decoding changed")
    protocol = reference["protocol"]
    # Weight revisions and file identities are checked independently of the host's cache paths.
    separate = {"inputs", "partition", "benchmark_commit", "answer_model", "embedding_model"}
    check(all(cfg[k] == v for k, v in protocol.items() if k not in separate),
          "QA protocol differs from the controls")
    check({k: v for k, v in manifest["input_sha256"].items() if k != "split"} == protocol["inputs"],
          "Benchmark messages, questions or prompt templates changed")
    signature = implementation_signature(ROOT, manifest["project_git"]["commit"])
    # Python versions serialize ASTs differently. Read both immutable commits with this interpreter.
    baseline_commit = next(p["commit"] for p in reference["raw_parts"] if p["method"] == "bm25")
    baseline_signature = implementation_signature(ROOT, baseline_commit)
    excluded = {"src/groupmem/retrieval.py"}
    if signature["src/groupmem/runner.py"] != baseline_signature["src/groupmem/runner.py"]:
        excluded.add("src/groupmem/runner.py")
        check_query_dispatch(ROOT, manifest["project_git"]["commit"], baseline_commit)
    if structured:
        check(not probe["project_git"]["status"] and method in probe["methods"], "Uncommitted or missing retrieval probe")
        check(signature == implementation_signature(ROOT, probe["project_git"]["commit"]),
              "Retrieval probe and QA run execute different code")
        if method.startswith("hybrid"):
            frozen_model = read(evidence.parent / "ordered-reply-dev.json")["model"]
            check(runtime["embedding_weight_sha256"] == probe["embedding"]["weight_sha256"] == frozen_model["weight_sha256"]
                  and probe["embedding"]["revision"] == frozen_model["revision"], "Hybrid E5 identity differs")
    check(all(signature[k] == v for k, v in baseline_signature.items() if k not in excluded),
          "Data, QA, runner or generation code differs")

    # 此后使用相同 179 道题的 BM25、Dense 和本方法判决。analyze_exploration 汇总各次 compare 的返回。
    baseline = [r for r in read_rows(evidence / "outcomes.jsonl") if r["partition"] == "dev"]
    records = {m: [r for r in baseline if r["method"] == m] for m in ("bm25", "dense")}
    records[method] = read_rows(folder / "predictions.jsonl")
    indexed, metrics = {}, {}
    for m, group in records.items():
        indexed[m] = {key(r): r for r in group}
        # 键集合查缺题或越界，列表长度查重复，再用保存的 judge_answer 复算正式判分。
        check(set(indexed[m]) == dev and len(group) == len(dev), f"Missing, duplicate or extra questions in {m}")
        check(all(r["partition"] == "dev" and r["method"] == m and r["status"] == "ok"
                  and r["official_correct"] == official_correct(r["judge_answer"]) for r in group), f"Invalid {m} record")
        result = summarize(group)
        metrics[m] = {k: result[k] for k in ("overall", "by_category", "by_domain")}
    reported = read(folder / "metrics.json")
    check(reported["complete"] and all(reported[k] == v for k, v in metrics[method].items()), "Run metrics differ")

    old = audit_calls(bm25_audit, "bm25", dev, allow_other_partitions=True)
    attempts = {qid: r.get("attempt", 1) for qid, r in indexed[method].items()}
    new = audit_calls(run / "generation-audit.jsonl", method, dev, attempts=attempts)
    # 结构化探针保存每道题的最终前十。这里提取相对 BM25 的改动，回复探针则已经存成差异。
    if structured:
        check(len(probe["questions"]) == len(dev) and {key(r) for r in probe["questions"]} == dev,
              "Retrieval probe does not cover the fixed development questions")
        changes = {key(r): r["methods"][method]["final_ids"] for r in probe["questions"]
                   if r["methods"][method]["final_ids"] != indexed["bm25"][key(r)]["retrieved_ids"]}
    else:
        changes = {key(r): r["final_ids"] for r in probe["changed_questions"]}
    check(all(qid in dev and ids != indexed["bm25"][qid]["retrieved_ids"] for qid, ids in changes.items()),
          "Retrieval probe lists a question outside dev or an unchanged baseline ranking")
    if ordered:
        check(probe["model"]["revision"] == cfg["model_provenance"]["embedding_revision"],
              "E5 revision differs from retrieval probe")
        reply_changes = {key(r): r["final_ids"] for r in probe["changed_from_reply"] if r["method"] == method}
        changes.update(reply_changes)
    # questions 将逐题正式判分、上下文是否变化及回答一起交给配对统计和冻结阶段。
    questions = []
    for qid in sorted(dev):
        a, b = indexed[method][qid], indexed["bm25"][qid]
        ids = [h["message"]["id"] for h in a["retrieval"]]
        # 比较有序列表，同一组消息换顺序也会改变提示。没有变化记录时应等于基线排序。
        changed = ids != b["retrieved_ids"]
        check(ids == changes.get(qid, b["retrieved_ids"]), f"Retrieval differs: {qid}")
        for stage in ("answer", "judge"):
            call = new[qid, stage]
            check(call["usage"] == a[stage + "_usage"] and call["finish_reason"] == a[stage + "_finish_reason"],
                  f"Generation trace differs: {qid}/{stage}")
        # 回答提示依赖有序检索上下文，判分提示依赖保存的回答和共同参考答案。
        # 此处是两侧归档哈希的一致性比较，未从原文重建提示。
        prompt = new[qid, "answer"]["prompt_sha256"]
        check(changed == (prompt != old[qid, "answer"]["prompt_sha256"]), f"Answer prompt mismatch: {qid}")
        same_answer = a["answer"] == b["answer"]
        check(same_answer == (new[qid, "judge"]["prompt_sha256"] == old[qid, "judge"]["prompt_sha256"]),
              f"Judge prompt mismatch: {qid}")
        questions.append({"domain": qid[0], "category": qid[1], "question_id": qid[2],
                          **{m: indexed[m][qid]["official_correct"] for m in records},
                          "changed_context": changed, "same_answer_as_bm25": same_answer,
                          "answer": a["answer"], "judge_answer": a["judge_answer"], "answer_prompt_sha256": prompt})

    # 报告记录原始文件哈希、调用数、时长、token 及配对结果，保留逐题上下文变化和回答。
    costs = {k: runtime[k] for k in ("gpu_name", "wall_seconds", "gpu_hours", "peak_allocated_gpu_bytes")}
    costs["index_seconds_by_domain"] = manifest["index_seconds_by_domain"]
    for stage in ("answer", "judge"):
        costs[stage] = {k: sum(r[stage + "_usage"][k] for r in records[method]) for k in ("prompt_tokens", "completion_tokens")}
    costs["stage_seconds"] = {k: sum(r[k] for r in records[method]) for k in ("retrieval_seconds", "answer_seconds", "judge_seconds")}
    report = {
        "run": run.name, "project_commit": manifest["project_git"]["commit"],
        "benchmark_commit": reference["benchmark_commit"], "source_split_sha256": runtime["source_split_sha256"],
        "raw_sha256": {"predictions": digest(folder / "predictions.jsonl"), "run_config": digest(run / "run-config.json"),
                       "calls": digest(run / "generation-audit.jsonl"), "bm25_calls": digest(bm25_audit)},
        "calls": len(new), "metrics": metrics, "cost": costs,
        "vs_bm25": paired_by_context(questions, method, "bm25", "changed_context"),
        "vs_dense": paired(questions, method, "dense"), "questions": questions,
    }
    if structured:
        report["raw_sha256"]["retrieval_probe"] = digest(probe_file)
        report["prompt_check"] = "Relative hash consistency with archived controls; generation code and input files also locked"
        if method.startswith("hybrid"):
            report["embedding_weight_sha256"] = runtime["embedding_weight_sha256"]
    # 按最终尝试号筛出较早调用。它们计入 retry_calls/重试用量，即使未进入最终判分。
    retries = [r for r in read_rows(run / "generation-audit.jsonl")
               if r["question"].get("attempt", 1) < attempts[key(r["question"])]]
    if retries:
        report["retry_calls"] = len(retries)
        costs["retries"] = {
            "seconds": sum(r["seconds"] for r in retries),
            **{k: sum(r["usage"][k] for r in retries) for k in ("prompt_tokens", "completion_tokens")},
        }
    # 次序改进还要和有界回复对照配对，核实只有探针记录的变动改变回答提示。
    if ordered:
        reference_path = evidence.parent / "bounded-reply-qa-dev.json"
        previous = read(reference_path)
        previous_rows = {key(r): r for r in previous["questions"]}
        check(set(previous_rows) == dev and len(previous["questions"]) == len(dev)
              and previous["source_split_sha256"] == report["source_split_sha256"]
              and previous["benchmark_commit"] == report["benchmark_commit"], "Reply control differs")
        for r in questions:
            qid = key(r)
            old_row = previous_rows[qid]
            r["bm25-reply"] = old_row["bm25-reply"]
            r["changed_from_reply"] = r["answer_prompt_sha256"] != old_row["answer_prompt_sha256"]
            r["same_answer_as_reply"] = r["answer"] == old_row["answer"]
            check(r["changed_from_reply"] == (qid in reply_changes), f"Reply-control prompt differs: {qid}")
        report["metrics"]["bm25-reply"] = previous["metrics"]["bm25-reply"]
        report["vs_bm25_reply"] = paired_by_context(questions, method, "bm25-reply", "changed_from_reply")
        report["raw_sha256"]["reply_control_evidence"] = digest(reference_path)
    return report


# --run 和 --method 定位 dev 运行。--bm25-audit 提供基线调用，结构化方法需 --probe。
# --evidence 指向 Part 1/2 证据目录，JSON 输出到终端。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--bm25-audit", type=Path, required=True, help="Part 1 BM25 generation-audit.jsonl")
    parser.add_argument("--method", choices=("bm25-reply", "bm25-reply-order", *STRUCTURED_METHODS), default="bm25-reply")
    parser.add_argument("--probe", type=Path, help="Clean-commit structured retrieval evidence for this method")
    parser.add_argument("--evidence", type=Path, default=ROOT / "docs/evidence/part12-full-20261105")
    args = parser.parse_args()
    print(json.dumps(compare(args.run, args.bm25_audit, args.evidence, args.method, args.probe), ensure_ascii=True, indent=2))
