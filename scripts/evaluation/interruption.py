# Part 3 中断续跑证据核验。给冻结 test 审计提供最初失败阶段与保留日志的身份。
"""Verify preserved prefixes of interrupted experimental runs."""
import hashlib
import json
from analyze_reply_qa import check, digest, read


def read_rows(path):
    # Messages can contain Unicode separators, which are not physical JSONL newlines.
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


# 用快照和预算账本核对退出状态。按记录长度校验旧尝试与调用日志前缀的 SHA256。
# 续跑可以追加数据，旧前缀及紧接其后的已记录错误仍可审计。
def verify(run):
    receipt = read(run / "interruption.json")
    check(digest(run / "interrupted-run-config.json") == receipt["runtime_sha256"], "Interrupted runtime snapshot changed")
    snapshot = read(run / "interrupted-run-config.json")
    check(snapshot["finished"] is False and snapshot["sessions"] == []
          and snapshot["arguments"]["methods"] == [receipt["method"]], "Interrupted session already had resource totals")
    ledger = run / receipt["budget_ledger"]
    check(digest(ledger) == receipt["budget_ledger_sha256"] and receipt["budget_stage"] in read_rows(ledger)
          and receipt["budget_stage"]["exit_code"] == 124 and receipt["budget_stage"]["wall_seconds"] > 0,
          "Original budget evidence changed")
    attempts_path = run / receipt["method"] / "attempts.jsonl"
    for path, field in ((attempts_path, "original_attempts"), (run / "generation-audit.jsonl", "original_calls")):
        original = receipt[field]
        check(hashlib.sha256(path.read_bytes()[:original["bytes"]]).hexdigest() == original["sha256"],
              f"Original evidence prefix changed: {path}")
    if receipt["error_attempt"] is not None:
        tail = attempts_path.read_bytes()[receipt["original_attempts"]["bytes"]:]
        check(json.loads(tail.split(b"\n", 1)[0]) == receipt["error_attempt"], "Interrupted attempt missing or changed")
    return receipt

