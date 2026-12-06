"""Run retrieval methods with shared local Qwen answering and evaluation."""

# Part 1 / Part 3 的正式本地 QA 入口，同时产生 Part 2 分析所需的逐题记录。
# main 先固定题目与模型身份，再创建 DirectClient，逐方法调用同一个 runner.run。
# 重要输出依次是 run-config.json、generation-audit.jsonl 和各方法目录下的
# predictions.jsonl / metrics.json。建库与离线排名由各记忆方法另行完成。

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sgmem.core.constants import E5_REVISION, E5_WEIGHTS
from sgmem.core.data import CATEGORIES, DOMAINS
from sgmem.core.io import (
    file_sha256,
    git_info,
    model_fingerprint,
    package_versions,
    read_jsonl,
    write_json_atomic,
)
from sgmem.core.llm import DirectClient, load_direct_model
from sgmem.eval import runner
from sgmem.eval.shards import PUBLISHED_SPLIT, load_frozen_split, row_key, shard_split
from sgmem.memory.precomputed import PRECOMPUTED_METHODS, context_protocol
from sgmem.methods import METHODS


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Existing local Qwen chat model directory")
    parser.add_argument("--embedding-model", required=True, help="Existing local E5 directory")
    parser.add_argument("--model-revision", help="Provenance revision for the already downloaded QA weights")
    parser.add_argument(
        "--embedding-revision", help="Provenance revision for the already downloaded E5 weights"
    )
    parser.add_argument("--output", required=True, help="New directory; never overwritten")
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=["Finance", "Technology"])
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument(
        "--methods", nargs="+", choices=(*METHODS, *PRECOMPUTED_METHODS), default=["bm25", "dense"]
    )
    parser.add_argument(
        "--precomputed",
        nargs="+",
        default=argparse.SUPPRESS,
        help="Completed memory retrieval directories for the selected methods and domains",
    )
    parser.add_argument("--shards", type=int, default=1, help="Disjoint question shards; use --full")
    parser.add_argument("--shard-index", type=int, default=0, help="Zero-based shard number")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, default=1, help="Questions per dev domain/category; default 1")
    mode.add_argument(
        "--full", action="store_true", help="Run every selected question; defaults to both partitions"
    )
    parser.add_argument(
        "--split",
        default=str(ROOT / PUBLISHED_SPLIT),
        help="Published dev/test question IDs, shared by all domain and category subsets",
    )
    parser.add_argument(
        "--partition", choices=("dev", "test", "all"), help="Partition for --full; small pilots use dev"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume the same output/configuration after interruption"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--seed", type=int, default=42, help="Generation seed; question membership comes from --split"
    )
    return parser


def _validate_args(parser, args):
    if args.limit < 1:
        parser.error("--limit must be positive")
    if len(set(args.domains)) != len(args.domains) or len(set(args.categories)) != len(args.categories):
        parser.error("Domains and categories must not be repeated")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Methods must not be repeated")
    uses_precomputed = any(method in PRECOMPUTED_METHODS for method in args.methods)
    if uses_precomputed != hasattr(args, "precomputed"):
        parser.error("Provide --precomputed exactly when selecting a memory retrieval method")
    if uses_precomputed:
        args.precomputed = [str(Path(path).resolve()) for path in args.precomputed]
        if len(set(args.precomputed)) != len(args.precomputed) or any(
            not Path(path).is_dir() for path in args.precomputed
        ):
            parser.error("--precomputed requires distinct existing ranking directories")
    if args.shards < 1 or not 0 <= args.shard_index < args.shards:
        parser.error("Require shards > 0 and 0 <= shard-index < shards")
    if args.shards != 1 and not args.full:
        parser.error("Question sharding requires --full")
    if not args.full and args.partition in ("test", "all"):
        parser.error("Small pilots use dev; select --full to run test or all")
    # 小样本默认只用 dev；--full 默认包含两部分，冻结 test 时需显式指定 --partition test。
    # limit 是每个领域×题型的题数上限。seed 控制生成，题目归属来自已有 split。
    args.partition = args.partition or ("all" if args.full else "dev")
    args.split = str(Path(args.split).resolve())
    for path in (args.model, args.embedding_model):
        if not Path(path).is_dir():
            parser.error(f"Local model directory does not exist: {path}")
    output = Path(args.output).resolve()
    if output.exists() and not args.resume:
        parser.error("--output already exists")
    if args.resume and not output.is_dir():
        parser.error("--resume requires an existing output directory")
    return output


def _record_model_files(details, args):
    details["model_files"] = {}
    for label, folder in [("qa", Path(args.model)), ("embedding", Path(args.embedding_model))]:
        # JSON 配置计算内容哈希，权重此处记录文件大小；文件大小不等于完整权重哈希。
        # hybrid 的 E5 safetensors 另外在前面的 embedding_sha 分支核对固定内容摘要。
        details["model_files"][label] = {
            "configuration_sha256": model_fingerprint(folder, {".json"}),
            "weight_sizes": {
                str(p.relative_to(folder)): p.stat().st_size for p in sorted(folder.rglob("*.safetensors"))
            },
        }
    contexts = {
        method: protocol for method in args.methods if (protocol := context_protocol(method)) is not None
    }
    if contexts:
        details["context_protocols"] = contexts
        details["packages"]["tokenizers"] = metadata.version("tokenizers")
        folder = Path(args.model)
        details["model_files"]["qa"]["context_tokenizer_files_sha256"] = model_fingerprint(
            folder,
            {".json", ".txt", ".model", ".jinja"},
        )


def _record_resources(details, device, started, cpu_started, torch):
    elapsed = time.perf_counter() - started
    details["sessions"].append(
        {
            "wall_seconds": elapsed,
            "cpu_seconds": time.process_time() - cpu_started,
            "ended_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    details["wall_seconds"] = sum(s["wall_seconds"] for s in details["sessions"])
    # 多次恢复的 sessions 累加；CPU 进程时间与单卡占用墙钟是两个指标。
    details["cpu_seconds"] = sum(s["cpu_seconds"] for s in details["sessions"])
    if device == "cuda":
        details["sessions"][-1]["peak_allocated_gpu_bytes"] = torch.cuda.max_memory_allocated()
        details["sessions"][-1]["peak_reserved_gpu_bytes"] = torch.cuda.max_memory_reserved()
        for name in ("peak_allocated_gpu_bytes", "peak_reserved_gpu_bytes"):
            # 峰值在会话之间取 max，不相加；allocated 是活跃张量，reserved 含缓存分配器预留。
            details[name] = max(s[name] for s in details["sessions"])
        details["gpu_name"] = torch.cuda.get_device_name()
        details["gpu_hours"] = details["wall_seconds"] / 3600


def _run_methods(args, output, benchmark, split_path, details, clients):
    # 每个方法必须完成同一组题目，才能汇总为一份配对比较。
    paired_ids = None
    summary = {}
    for method in args.methods:
        if args.full and (
            git_info(ROOT) != details["project_git"] or git_info(benchmark) != details["benchmark_git"]
        ):
            raise ValueError("Source changed during a full run; do not mix code versions")
        run_args = argparse.Namespace(
            benchmark=str(benchmark),
            project_root=str(ROOT),
            output=str(output / method),
            split=str(split_path),
            partition=args.partition,
            domains=args.domains,
            categories=args.categories,
            method=method,
            base_url="in-process",
            answer_model=str(Path(args.model).resolve()),
            judge_model=None,
            embedding_model=str(Path(args.embedding_model).resolve()),
            embedding_revision=None,
            device=args.device,
            batch_size=64,
            top_k=10,
            timeout=300,
            limit=None if args.full else args.limit,
            resume=args.resume and (output / method).exists(),
            generation_config={
                "seed_per_call": args.seed,
                "enable_thinking": False,
                "temperature": 0.2,
                "top_p": 1.0,
                "top_k": 0,
                "answer_max_tokens": 512,
                "judge_max_tokens": 256,
            },
            model_provenance={
                "qa_revision": args.model_revision,
                "embedding_revision": args.embedding_revision,
                "files": details["model_files"],
            },
        )
        # 离线记忆方法带入预计算排名；在线方法由 runner 调用实际检索器。
        if method in PRECOMPUTED_METHODS:
            run_args.precomputed = args.precomputed
        run_path = runner.run(run_args, stage_clients=clients)
        # runner 返回目录；这里读取它实际写出的 metrics/predictions，
        # 核验 complete 与逐题键，再把该方法放入 benchmark-summary。
        metrics = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
        if metrics["overall"]["errors"] or not metrics["complete"]:
            raise RuntimeError(f"{method} is incomplete; see predictions.jsonl")
        ids = set()
        for row in read_jsonl(run_path / "predictions.jsonl"):
            qid = row_key(row)
            if qid in ids:
                raise ValueError(f"Duplicate prediction for {qid}")
            ids.add(qid)
        if len(ids) != metrics["expected_questions"] or (paired_ids is not None and ids != paired_ids):
            # 第一种方法建立 paired_ids 参照；后续方法即使题数相同也必须逐个题号相同。
            raise ValueError("Paired methods have incomplete or unequal question coverage")
        paired_ids = ids
        summary[method] = metrics
    return summary


def main():
    # 本函数将同一批公开题目、同一模型、同一解码设置分别送给多个检索方法。
    # 模型加载/生成在本文件，题目循环和落盘在 runner.run，提示与正式计分在 qa.py。
    parser = _parser()
    args = parser.parse_args()
    output = _validate_args(parser, args)
    source = git_info(ROOT)
    benchmark = ROOT / "external/GroupMemBench"
    frozen_path = Path(args.split)
    # 先按公布划分选领域和题型，再做分片。不同卡拿到的题目互斥，dev/test 身份固定。
    full_split = load_frozen_split(frozen_path, benchmark, args.domains, args.categories)
    scope = full_split
    if args.partition != "all":
        other = "test" if args.partition == "dev" else "dev"
        scope = {**full_split, other: []}
    split = shard_split(scope, args.shard_index, args.shards)
    if not (split["dev"] or split["test"]):
        parser.error("No questions in this shard; reduce --shards or change the selection")
    # 完整运行要求项目和基准都有可追溯提交。参数校验在模型加载前完成。
    if args.full and (not source["commit"] or source["status"] or git_info(benchmark)["status"]):
        parser.error("Full runs require a committed, clean project and benchmark")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select --device cpu or a GPU environment")
    embedding_sha = None
    # hybrid 对照必须使用冻结的 E5 权重。revision 描述来源，权重哈希核对本地内容。
    if any(method.startswith("hybrid") for method in args.methods):
        embedding_sha = file_sha256(Path(args.embedding_model) / "model.safetensors")
        if args.embedding_revision != E5_REVISION or embedding_sha != E5_WEIGHTS:
            parser.error("Hybrid exploration requires the frozen local E5 revision and weights")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=args.resume)
    started = time.perf_counter()
    # 结果追溯从此清单开始。非思考模式、温度和输出长度同时作用于各方法，
    # 报告中的差异才能对应检索条件；具体是否可复现还要核对软件与模型文件。
    details = {
        "purpose": f"full selected benchmark ({args.partition})"
        if args.full
        else "small development pilot, not final evaluation",
        "backend": "in-process Transformers; no HTTP server",
        "arguments": {k: v for k, v in vars(args).items() if k != "resume"},
        "project_git": source,
        "benchmark_git": git_info(benchmark),
        "source_split_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "enable_thinking": False,
        "temperature": 0.2,
        "top_p": 1.0,
        "top_k": 0,
        "answer_max_tokens": 512,
        "judge_max_tokens": 256,
        "seed_per_call": args.seed,
        "packages": package_versions(
            ("torch", "transformers", "sentence-transformers", "numpy", "rank-bm25")
        ),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "finished": False,
        "embedding_weight_sha256": embedding_sha,
    }
    _record_model_files(details, args)
    patch = subprocess.check_output(["git", "-C", str(ROOT), "diff", "--binary"])
    details["tracked_patch_sha256"] = hashlib.sha256(patch).hexdigest()
    config_path = output / "run-config.json"
    split_path = output / "split.json"
    # 续跑复核参数、源码、软件、权重身份与实际题号。
    # 即使改动仅为注释，源码哈希也会变化，旧检查点需用原始提交恢复。
    if args.resume:
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        for key in (
            "arguments",
            "project_git",
            "benchmark_git",
            "source_split_sha256",
            "script_sha256",
            "packages",
            "tracked_patch_sha256",
            "model_files",
            "embedding_weight_sha256",
        ):
            if previous[key] != details[key]:
                parser.error(f"Resume rejected: {key} changed")
        if previous.get("context_protocols") != details.get("context_protocols"):
            parser.error("Resume rejected: native context protocol changed")
        if json.loads(split_path.read_text(encoding="utf-8")) != split:
            parser.error("Saved shard differs from the frozen split")
        if json.loads((output / "full-split.json").read_text(encoding="utf-8")) != full_split:
            parser.error("Saved full split differs from the frozen split")
        details["sessions"] = previous.get("sessions", [])
    else:
        write_json_atomic(split_path, split)
        write_json_atomic(output / "full-split.json", full_split)
        details["sessions"] = []
    write_json_atomic(config_path, details)
    cpu_started = time.process_time()
    try:
        model, tokenizer = load_direct_model(args.model, args.device)
        print(f"Qwen ready in {time.perf_counter() - started:.1f}s", flush=True)
        clients = tuple(
            DirectClient(
                model,
                tokenizer,
                stage=stage,
                device=args.device,
                seed=args.seed,
                audit_path=output / "generation-audit.jsonl",
            )
            for stage in ("answer", "judge")
        )

        summary = _run_methods(args, output, benchmark, split_path, details, clients)
        write_json_atomic(output / "benchmark-summary.json", summary)
        details["finished"] = True
    finally:
        # 即便中断也记录本次占用时间，续跑累加 sessions。GPU-hours 按单卡墙钟
        # 时间计算；若外层 GPU 调度账本已包含此 run，总账应择一统计，避免重复。
        _record_resources(details, args.device, started, cpu_started, torch)
        write_json_atomic(config_path, details)
    print(f"Baselines complete: {output} ({details['wall_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
