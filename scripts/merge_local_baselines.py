"""Combine complete methods or disjoint shards under one frozen split."""

# Part 1 / Part 3 的多卡结果合并入口。parts 指向各方法目录，
# split 提供完整预期题目；身份、配置、覆盖率检查在 sgmem.eval.shards.merge_runs 中。
# 输出包含逐方法预测、指标和 aggregation.json，可从报告反查分片与运行成本。

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sgmem.eval.shards import merge_runs
from sgmem.memory.precomputed import PRECOMPUTED_METHODS
from sgmem.methods import METHODS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", nargs="+", required=True, help="Completed method directories")
    parser.add_argument("--split", required=True, help="Original full dev/test split")
    parser.add_argument("--output", required=True, help="New aggregate directory")
    parser.add_argument(
        "--methods", nargs="+", choices=(*METHODS, *PRECOMPUTED_METHODS), default=["bm25", "dense"]
    )
    parser.add_argument("--partition", choices=("dev", "test", "all"), default="all")
    args = parser.parse_args()
    summary = merge_runs(
        args.parts, args.split, args.output, ROOT, methods=args.methods, partition=args.partition
    )
    for method, metrics in summary.items():
        print(method, metrics["overall"])
