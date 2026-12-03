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
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from groupmem import runner
from groupmem.memory.precomputed import PRECOMPUTED_METHODS, context_protocol
from groupmem.methods import METHODS
from groupmem.shards import PUBLISHED_SPLIT, load_frozen_split, row_key, shard_split


def main():
    # 本函数将同一批公开题目、同一模型、同一解码设置分别送给多个检索方法。
    # 模型加载/生成在本文件，题目循环和落盘在 runner.run，提示与正式计分在 qa.py。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Existing local Qwen chat model directory")
    parser.add_argument("--embedding-model", required=True, help="Existing local E5 directory")
    parser.add_argument('--model-revision', help='Provenance revision for the already downloaded QA weights')
    parser.add_argument('--embedding-revision', help='Provenance revision for the already downloaded E5 weights')
    parser.add_argument("--output", required=True, help="New directory; never overwritten")
    parser.add_argument("--domains", nargs="+", choices=runner.DOMAINS, default=["Finance", "Technology"])
    parser.add_argument("--categories", nargs="+", choices=runner.CATEGORIES, default=list(runner.CATEGORIES))
    parser.add_argument('--methods', nargs='+', choices=(*METHODS, *PRECOMPUTED_METHODS), default=['bm25', 'dense'])
    parser.add_argument('--precomputed', nargs='+', default=argparse.SUPPRESS,
                        help='Completed memory retrieval directories for the selected methods and domains')
    parser.add_argument('--shards', type=int, default=1, help='Disjoint question shards; use --full')
    parser.add_argument('--shard-index', type=int, default=0, help='Zero-based shard number')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--limit', type=int, default=1, help='Questions per dev domain/category; default 1')
    mode.add_argument('--full', action='store_true', help='Run every selected question; defaults to both partitions')
    parser.add_argument('--split', default=str(ROOT / PUBLISHED_SPLIT),
                        help='Published dev/test question IDs, shared by all domain and category subsets')
    parser.add_argument('--partition', choices=('dev', 'test', 'all'),
                        help='Partition for --full; small pilots use dev')
    parser.add_argument('--resume', action='store_true', help='Resume the same output/configuration after interruption')
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seed", type=int, default=42, help="Generation seed; question membership comes from --split")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if len(set(args.domains)) != len(args.domains) or len(set(args.categories)) != len(args.categories):
        parser.error('Domains and categories must not be repeated')
    if len(set(args.methods)) != len(args.methods):
        parser.error('Methods must not be repeated')
    uses_precomputed = any(method in PRECOMPUTED_METHODS for method in args.methods)
    if uses_precomputed != hasattr(args, 'precomputed'):
        parser.error('Provide --precomputed exactly when selecting a memory retrieval method')
    if uses_precomputed:
        args.precomputed = [str(Path(path).resolve()) for path in args.precomputed]
        if len(set(args.precomputed)) != len(args.precomputed) or any(not Path(path).is_dir() for path in args.precomputed):
            parser.error('--precomputed requires distinct existing ranking directories')
    if args.shards < 1 or not 0 <= args.shard_index < args.shards:
        parser.error('Require shards > 0 and 0 <= shard-index < shards')
    if args.shards != 1 and not args.full:
        parser.error('Question sharding requires --full')
    if not args.full and args.partition in ('test', 'all'):
        parser.error('Small pilots use dev; select --full to run test or all')
    # 小样本默认只用 dev；--full 默认包含两部分，冻结 test 时需显式指定 --partition test。
    # limit 是每个领域×题型的题数上限。seed 控制生成，题目归属来自已有 split。
    args.partition = args.partition or ('all' if args.full else 'dev')
    args.split = str(Path(args.split).resolve())
    for path in (args.model, args.embedding_model):
        if not Path(path).is_dir():
            parser.error(f"Local model directory does not exist: {path}")
    output = Path(args.output).resolve()
    if output.exists() and not args.resume:
        parser.error("--output already exists")
    if args.resume and not output.is_dir():
        parser.error('--resume requires an existing output directory')
    source = runner._git_info(ROOT)
    benchmark = ROOT / 'external/GroupMemBench'
    frozen_path = Path(args.split)
    # 先按公布划分选领域和题型，再做分片。不同卡拿到的题目互斥，dev/test 身份固定。
    full_split = load_frozen_split(frozen_path, benchmark, args.domains, args.categories)
    scope = full_split
    if args.partition != 'all':
        other = 'test' if args.partition == 'dev' else 'dev'
        scope = {**full_split, other: []}
    split = shard_split(scope, args.shard_index, args.shards)
    if not (split['dev'] or split['test']):
        parser.error('No questions in this shard; reduce --shards or change the selection')
    # 完整运行要求项目和基准都有可追溯提交。参数校验在模型加载前完成。
    if args.full and (not source['commit'] or source['status'] or runner._git_info(benchmark)['status']):
        parser.error('Full runs require a committed, clean project and benchmark')
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select --device cpu or a GPU environment")
    embedding_sha = None
    # hybrid 对照必须使用冻结的 E5 权重。revision 描述来源，权重哈希核对本地内容。
    if any(method.startswith('hybrid') for method in args.methods):
        frozen = json.loads((ROOT / 'docs/evidence/ordered-reply-dev.json').read_text())['model']
        embedding_sha = hashlib.sha256((Path(args.embedding_model) / 'model.safetensors').read_bytes()).hexdigest()
        if args.embedding_revision != frozen['revision'] or embedding_sha != frozen['weight_sha256']:
            parser.error('Hybrid exploration requires the frozen local E5 revision and weights')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=args.resume)
    started = time.perf_counter()
    # 结果追溯从此清单开始。非思考模式、温度和输出长度同时作用于各方法，
    # 报告中的差异才能对应检索条件；具体是否可复现还要核对软件与模型文件。
    details = {
        'purpose': f'full selected benchmark ({args.partition})' if args.full else 'small development pilot, not final evaluation',
        "backend": "in-process Transformers; no HTTP server",
        'arguments': {k: v for k, v in vars(args).items() if k != 'resume'},
        'project_git': source,
        'benchmark_git': runner._git_info(benchmark),
        'source_split_sha256': hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
        'started_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "enable_thinking": False,
        "temperature": 0.2, "top_p": 1.0, "top_k": 0,
        "answer_max_tokens": 512, "judge_max_tokens": 256,
        "seed_per_call": args.seed,
        "packages": {p: metadata.version(p) for p in
                     ("torch", "transformers", "sentence-transformers", "numpy", "rank-bm25")},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "finished": False,
        "embedding_weight_sha256": embedding_sha,
    }
    details['model_files'] = {}
    for label, folder in [('qa', Path(args.model)), ('embedding', Path(args.embedding_model))]:
        # JSON 配置计算内容哈希，权重此处记录文件大小；文件大小不等于完整权重哈希。
        # hybrid 的 E5 safetensors 另外在前面的 embedding_sha 分支核对固定内容摘要。
        details['model_files'][label] = {
            'configuration_sha256': {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(folder.rglob('*.json'))},
            'weight_sizes': {str(p.relative_to(folder)): p.stat().st_size
                             for p in sorted(folder.rglob('*.safetensors'))},
        }
    contexts = {method: protocol for method in args.methods if (protocol := context_protocol(method)) is not None}
    if contexts:
        details['context_protocols'] = contexts
        details['packages']['tokenizers'] = metadata.version('tokenizers')
        folder = Path(args.model)
        details['model_files']['qa']['context_tokenizer_files_sha256'] = {
            path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob('*')) if path.is_file() and path.suffix in {'.json', '.txt', '.model', '.jinja'}
        }
    patch = subprocess.check_output(["git", "-C", str(ROOT), "diff", "--binary"])
    details["tracked_patch_sha256"] = hashlib.sha256(patch).hexdigest()
    config_path = output / 'run-config.json'
    split_path = output / 'split.json'
    # 续跑复核参数、源码、软件、权重身份与实际题号。
    # 即使改动仅为注释，源码哈希也会变化，旧检查点需用原始提交恢复。
    if args.resume:
        previous = json.loads(config_path.read_text(encoding='utf-8'))
        for key in ('arguments', 'project_git', 'benchmark_git', 'source_split_sha256', 'script_sha256', 'packages', 'tracked_patch_sha256', 'model_files', 'embedding_weight_sha256'):
            if previous[key] != details[key]:
                parser.error(f'Resume rejected: {key} changed')
        if previous.get('context_protocols') != details.get('context_protocols'):
            parser.error('Resume rejected: native context protocol changed')
        if json.loads(split_path.read_text(encoding='utf-8')) != split:
            parser.error('Saved shard differs from the frozen split')
        if json.loads((output / 'full-split.json').read_text(encoding='utf-8')) != full_split:
            parser.error('Saved full split differs from the frozen split')
        details['sessions'] = previous.get('sessions', [])
    else:
        runner.write_json(split_path, split)
        runner.write_json(output / 'full-split.json', full_split)
        details['sessions'] = []
    runner.write_json(config_path, details)
    cpu_started = time.process_time()
    try:
        # 一次加载 Qwen，为所有方法的回答与判分共用。CUDA 用 BF16，CPU 用 FP32。
        # tokenizer 还用于原生记忆 token 预算及实际生成提示的审计。
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
        ).to(args.device).eval()
        # eval 切换推理行为；后面的 inference_mode 禁用梯度记录。这里不执行优化器或训练。
        eos_ids = model.generation_config.eos_token_id
        eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
        print(f"Qwen ready in {time.perf_counter() - started:.1f}s", flush=True)

        # 适配 qa.LocalClient 的 complete 接口，但直接调用本地 Transformers。
        # runner 将题目身份与 attempt 写入 context，用于将生成日志关联回逐题结果。
        class DirectClient:
            def __init__(self, *unused, **kwargs):
                # runner 按 HTTP 客户端签名构造两个实例；这里忽略地址等参数，
                # complete 闭包访问外层同一个 model/tokenizer，因此不重复加载两套 Qwen。
                self.last_usage = None
                self.last_finish_reason = None
                self.context = None
                self.tokenizer = tokenizer

            def complete(self, system_prompt, user_prompt, max_tokens):
                # evaluate_question 每题先以512调用一次，再以256调用一次；返回字符串，
                # last_usage/last_finish_reason 被 evaluate_question 拷贝到对应阶段的结果字段。
                self.last_usage = None
                self.last_finish_reason = None
                # 使用模型自带的聊天模板并关闭 thinking，保存的哈希针对最终完整提示。
                prompt = tokenizer.apply_chat_template(
                    [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": user_prompt}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
                batch = tokenizer(prompt, return_tensors="pt").to(args.device)
                # 单题 input_ids 为 [1,T]，attention_mask 随 **batch 一并传入 generate；
                # n_input=T 同时用于上下文上限校验、输出切片和调用日志的 prompt_tokens。
                n_input = batch.input_ids.shape[1]
                # 输入加最大输出必须在上下文窗口内，超长题直接留下错误。
                if n_input + max_tokens > model.config.max_position_embeddings:
                    raise ValueError("Prompt exceeds model context; no silent truncation")
                # 每次调用重新固定种子，使不同方法遇到同提示时尽量可比。
                # 这仍依赖记录中的硬件与软件运行环境。
                torch.manual_seed(args.seed)
                if args.device == "cuda":
                    torch.cuda.manual_seed_all(args.seed)
                call_started = time.perf_counter()
                with torch.inference_mode():
                    # do_sample=True 配 temperature=0.2；top_p=1、top_k=0 不再做概率/词表截断。
                    # 这里的 top_k 是生成采样参数，下面 run_args.top_k=10 才是检索证据条数。
                    result = model.generate(
                        **batch, do_sample=True, temperature=0.2, top_p=1.0, top_k=0,
                        max_new_tokens=max_tokens, pad_token_id=tokenizer.eos_token_id,
                    )
                # generate 返回“输入+输出”，此处只解码新生成部分。
                # 最后 token 是否为 EOS 决定 stop/length，并连同用量保留。
                generated = result[0, n_input:]
                # result 形状 [1,T+G]；选择第0个样本并跳过 T 个输入 token，得到长度 G 的输出。
                # 日志计数包含生成的特殊 token，decode(skip_special_tokens=True) 才在展示时移除。
                ended = int(generated[-1]) in eos_ids
                self.last_finish_reason = "stop" if ended else "length"
                self.last_usage = {"prompt_tokens": n_input, "completion_tokens": len(generated),
                                   "total_tokens": int(result.shape[1])}
                # QA 固定 max_tokens=512，judge 固定 256，因此可据此标记阶段。
                # 若追问报告某题，先按题目/方法/attempt 找到这里的提示哈希和结束原因。
                with (output / "generation-audit.jsonl").open("a", encoding="utf-8") as handle:
                    # context 由 runner 在每次尝试前设置，哈希针对最终聊天模板字符串。
                    # 审计脚本用它区分“检索上下文改变了”与“同提示下模型输出改变了”。
                    handle.write(json.dumps({
                        'question': self.context,
                        'stage': 'answer' if max_tokens == 512 else 'judge',
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "max_tokens": max_tokens, "output_tokens": len(generated),
                        "seconds": time.perf_counter() - call_started,
                        "finish_reason": self.last_finish_reason, "usage": self.last_usage,
                    }) + "\n")
                return tokenizer.decode(generated, skip_special_tokens=True)

        # 每个方法必须完成同一组题目，才能汇总为一份配对比较。
        paired_ids = None
        summary = {}
        for method in args.methods:
            if args.full and (runner._git_info(ROOT) != source or runner._git_info(benchmark) != details['benchmark_git']):
                raise ValueError('Source changed during a full run; do not mix code versions')
            run_args = argparse.Namespace(
                benchmark=str(benchmark), project_root=str(ROOT), output=str(output / method),
                split=str(split_path), partition=args.partition, domains=args.domains,
                categories=args.categories, method=method, base_url="in-process",
                answer_model=str(Path(args.model).resolve()), judge_model=None,
                embedding_model=str(Path(args.embedding_model).resolve()), embedding_revision=None,
                device=args.device, batch_size=64, top_k=10, timeout=300,
                limit=None if args.full else args.limit,
                resume=args.resume and (output / method).exists(),
                generation_config={'seed_per_call': args.seed, 'enable_thinking': False,
                                   'temperature': 0.2, 'top_p': 1.0, 'top_k': 0,
                                   'answer_max_tokens': 512, 'judge_max_tokens': 256},
                model_provenance={'qa_revision': args.model_revision, 'embedding_revision': args.embedding_revision,
                                  'files': details['model_files']},
            )
            # 离线记忆方法带入预计算排名；在线方法由 runner 调用实际检索器。
            if method in PRECOMPUTED_METHODS:
                run_args.precomputed = args.precomputed
            run_path = runner.run(run_args, client_factory=DirectClient)
            # runner 返回目录；这里读取它实际写出的 metrics/predictions，
            # 核验 complete 与逐题键，再把该方法放入 benchmark-summary。
            metrics = json.loads((run_path / "metrics.json").read_text(encoding='utf-8'))
            if metrics['overall']['errors'] or not metrics['complete']:
                raise RuntimeError(f'{method} is incomplete; see predictions.jsonl')
            ids = set()
            with (run_path / 'predictions.jsonl').open(encoding='utf-8') as predictions:
                for line in predictions:
                    qid = row_key(json.loads(line))
                    if qid in ids:
                        raise ValueError(f'Duplicate prediction for {qid}')
                    ids.add(qid)
            if len(ids) != metrics['expected_questions'] or (paired_ids is not None and ids != paired_ids):
                # 第一种方法建立 paired_ids 参照；后续方法即使题数相同也必须逐个题号相同。
                raise ValueError('Paired methods have incomplete or unequal question coverage')
            paired_ids = ids
            summary[method] = metrics
        runner.write_json(output / 'benchmark-summary.json', summary)
        details["finished"] = True
    finally:
        # 即便中断也记录本次占用时间，续跑累加 sessions。GPU-hours 按单卡墙钟
        # 时间计算；若外层 GPU 调度账本已包含此 run，总账应择一统计，避免重复。
        elapsed = time.perf_counter() - started
        details['sessions'].append({'wall_seconds': elapsed, 'cpu_seconds': time.process_time() - cpu_started,
                                    'ended_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
        details['wall_seconds'] = sum(s['wall_seconds'] for s in details['sessions'])
        # 多次恢复的 sessions 累加；CPU 进程时间与单卡占用墙钟是两个指标。
        details['cpu_seconds'] = sum(s['cpu_seconds'] for s in details['sessions'])
        if args.device == "cuda":
            details['sessions'][-1]['peak_allocated_gpu_bytes'] = torch.cuda.max_memory_allocated()
            details['sessions'][-1]['peak_reserved_gpu_bytes'] = torch.cuda.max_memory_reserved()
            for name in ('peak_allocated_gpu_bytes', 'peak_reserved_gpu_bytes'):
                # 峰值在会话之间取 max，不相加；allocated 是活跃张量，reserved 含缓存分配器预留。
                details[name] = max(s[name] for s in details['sessions'])
            details["gpu_name"] = torch.cuda.get_device_name()
            details['gpu_hours'] = details['wall_seconds'] / 3600
        runner.write_json(config_path, details)
    print(f"Baselines complete: {output} ({details['wall_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
