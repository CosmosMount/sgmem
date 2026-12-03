"""Disjoint question selection and strict aggregation of local baseline runs."""

# Part 1 / Part 3 共用的固定划分与多卡结果合并。
# 题目身份用 (domain, category, id)，分片在固定划分内分工，最后严格检查覆盖。

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess

from groupmem.data import load_questions
from groupmem.qa import summarize
from groupmem.methods import METHODS
from groupmem.runner import question_file, write_json

PUBLISHED_SPLIT = Path('docs/evidence/part12-full-20261105/split.json')


def row_key(row):
    # 原问题用 id，预测用 question_id，统一后才能逐题配对、排重和追溯。
    return row['domain'], row['category'], row.get('question_id', row.get('id'))


def partition_map(split):
    # load_frozen_split、shard_split 和 merge_runs 都通过这张 qid->分区表对齐身份。
    # result 在两个分区间共用，因此 dev 中已经出现的键不能再次进入 test。
    # 同时发现分区内重复与 dev/test 交叉，防止同一题被统计两次。
    result = {}
    for partition in ('dev', 'test'):
        for row in split[partition]:
            key = row_key(row)
            if key in result:
                raise ValueError('Duplicate question or overlapping dev/test split')
            result[key] = partition
    return result


def load_frozen_split(path, benchmark, domains, categories):
    """Select complete cells from a published split, keeping their original labels."""
    # 本地运行脚本先调用它。返回保留 seed 等原配置、只缩小题目范围的 split 对象，
    # 后续 shard_split 在这个已验证范围内分工，不重新决定哪题属于 dev/test。
    split = json.loads(Path(path).read_text(encoding='utf-8'))
    cells = {(domain, category) for domain in domains for category in categories}
    # 从已发布题号选择领域/题型，保持原有 dev/test 标签；缺题和未知题都报错。
    published = {key for key in partition_map(split) if key[:2] in cells}
    expected = {(domain, category, q['id']) for domain, category in cells
                for q in load_questions(question_file(benchmark, domain, category), domain, category)}
    if not expected or published != expected:
        # 两个集合差分别表示划分漏了语料中的题、或划分引用了不存在的题。
        raise ValueError(f'Frozen split and benchmark disagree in selected cells: '
                         f'{len(expected - published)} missing, {len(published - expected)} unknown question IDs')
    return {**split, **{part: [row for row in split[part] if row_key(row) in published]
                        for part in ('dev', 'test')}}


def shard_split(split, index, count):
    """Filter a frozen split; never reshuffle or reassign dev/test membership."""
    if count < 1 or not 0 <= index < count:
        raise ValueError('Invalid shard index/count')
    keys = sorted(partition_map(split))
    # 对同一有序列表按步长切片，各 shard 互斥且并集完整，适合多卡并行。
    selected = set(keys[index::count])
    # 教学例：有序键 [q0,q1,q2,q3,q4] 分两片，index=0 得 q0/q2/q4，index=1 得 q1/q3。
    # 各位置模 count 的余数唯一，故不会抢同题；下面仍按原分区列表顺序输出。
    return {**split, **{p: [r for r in split[p] if row_key(r) in selected] for p in ('dev', 'test')}}


def implementation_signature(root, commit):
    """Allow orchestration-only commits while checking the executed core code."""
    def content(path):
        return subprocess.check_output(['git', '-C', str(root), 'show', f'{commit}:{path}'])

    # 历史实验使用 src/sgmem，重组后使用 src/groupmem。
    # 从实验记录的 Git 提交读取实际源文件，支持追查旧布局下的报告结果。
    files = subprocess.check_output(
        ['git', '-C', str(root), 'ls-tree', '-r', '--name-only', commit, '--', 'src/sgmem', 'src/groupmem'],
        text=True).splitlines()
    if 'src/sgmem/retrieval.py' in files:
        selected = ['src/sgmem/data.py', 'src/sgmem/retrieval.py', 'src/sgmem/qa.py', 'src/sgmem/runner.py']
        selected += [path for path in ('src/sgmem/query_metadata.py', 'src/sgmem/structured.py') if path in files]
    else:
        selected = [path for path in files if path.endswith('.py')]
    # 核心文件使用内容哈希，生成端额外比较 DirectClient 与加载设置的 AST。
    # 核心注释变化也会改变内容哈希，因此此签名比“可执行语义相同”更严格。
    signature = {path: hashlib.sha256(content(path)).hexdigest() for path in selected}
    # DirectClient 定义在 main 内部，用 ast.walk 才能找到嵌套类；仅比较完整提交号
    # 会把无关调度修改也视为模型行为变化，所以生成端另抽取实际执行的节点。
    tree = ast.parse(content('scripts/run_local_baselines.py'))
    nodes = [node for node in ast.walk(tree)
             if isinstance(node, ast.ClassDef) and node.name == 'DirectClient']
    # The model/tokenizer construction also fixes dtype and attention implementation.
    nodes += [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id in ('model', 'tokenizer', 'dtype', 'eos_ids')
                      for target in node.targets)]
    if not any(isinstance(node, ast.ClassDef) for node in nodes):
        raise ValueError('Cannot verify local generation implementation')
    signature['local_generation_ast'] = hashlib.sha256(
        # include_attributes=False 不计源码行号等位置；但类内的常量、调用参数和字符串仍在 AST 中。
        '\n'.join(ast.dump(node, include_attributes=False) for node in nodes).encode()).hexdigest()
    return signature


def merge_runs(parts, split_path, output, project_root, *, methods=("bm25", "dense"), partition="all"):
    """Merge completed method directories, refusing missing IDs or mixed protocols."""
    # scripts/merge_local_baselines.py 的入口。parts 是各方法子目录，split_path 给最终全集。
    # 返回 method->metrics，同时持久化合并预测与 aggregation 来源；当前允许的方法来自 METHODS。
    # records[method][qid] 既用于去重，也保证可按相同题目顺序重新计算各方法分数。
    output, split_path = Path(output), Path(split_path)
    if output.exists():
        raise ValueError('Aggregate output already exists')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    partition_map(split)  # Validate the full reference before restricting its scope.
    if partition not in ('dev', 'test', 'all'):
        raise ValueError('Invalid aggregation partition')
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError('Invalid aggregation methods')
    if partition != 'all':
        split['test' if partition == 'dev' else 'dev'] = []
    expected = partition_map(split)
    if not expected:
        raise ValueError('Empty reference split')
    records = {method: {} for method in methods}
    provenance, resource_runs = [], {}
    # 第一份分片给出协议参照，后续逐份核对模型、输入、生成设置和源码。
    reference_protocol = reference_runtime = reference_implementation = None
    for raw_part in parts:
        part = Path(raw_part).resolve()
        manifest = json.loads((part / 'manifest.json').read_text(encoding='utf-8'))
        config = manifest['config']
        method = config['method']
        if method not in records or manifest['status'] != 'complete':
            raise ValueError(f'Incomplete or unknown method: {part}')
        if config['partition'] != partition or config['limit'] is not None:
            raise ValueError('Aggregated shards must cover the requested partition without a limit')
        protocol = {k: v for k, v in config.items()
                    if k not in {'method', 'output', 'project_root', 'benchmark', 'split', 'resume'}}
        # 主机路径、分片 split 路径和方法名允许不同；模型、K、生成设置等实验条件必须相同。
        # split 文件各片必然不同，其题目成员稍后对照完整 expected 单独验证。
        protocol['benchmark_commit'] = manifest['benchmark_git']['commit']
        protocol['inputs'] = {k: v for k, v in manifest['input_sha256'].items() if k != 'split'}
        run = json.loads((part.parent / 'run-config.json').read_text(encoding='utf-8'))
        runtime = {k: run[k] for k in ('packages', 'model_files', 'enable_thinking', 'temperature',
                                      'top_p', 'top_k', 'answer_max_tokens', 'judge_max_tokens', 'seed_per_call')}
        # 未提交修改无法只凭 commit 恢复，因此完整结果合并要求源码工作区干净。
        if manifest['project_git']['status'] or manifest['benchmark_git']['status']:
            raise ValueError('Cannot merge uncommitted source')
        signature = implementation_signature(project_root, manifest['project_git']['commit'])
        if reference_protocol is None:
            reference_protocol, reference_runtime, reference_implementation = protocol, runtime, signature
        elif protocol != reference_protocol or runtime != reference_runtime or signature != reference_implementation:
            raise ValueError('Shards differ in protocol, runtime, model, input, or core implementation')
        subset = partition_map(json.loads((part.parent / 'split.json').read_text(encoding='utf-8')))
        # subset 不仅必须在全集内，每个键的 dev/test 标签也必须与公布划分相同。
        if any(key not in expected or expected[key] != value for key, value in subset.items()):
            raise ValueError('Shard changes the frozen dev/test membership')
        part_records = [json.loads(line) for line in (part / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        if len(part_records) != manifest['expected_questions'] or len(part_records) != len(subset):
            raise ValueError('Shard record count disagrees with manifest or split')
        # 一道题既不能在分片内部重复，也不能在同一方法的不同分片间重复。
        # 题目数相同仍可能缺一题、多一题，所以后面还比较完整 ID 集合。
        seen = set()
        for record in part_records:
            key = row_key(record)
            if record['status'] != 'ok' or record['method'] != method:
                raise ValueError('Failed record or wrong method')
            if key not in subset or record.get('partition') != expected.get(key):
                raise ValueError('Question missing from split or incorrect partition')
            if key in seen or key in records[method]:
                # seen 抓同一文件内部重复；records[method] 抓同一方法跨分片重复。
                # 不同方法答同一道题是配对比较所需，不属于这里要禁止的重复。
                raise ValueError('Duplicate result across shards')
            seen.add(key)
            records[method][key] = record
        if seen != set(subset):
            raise ValueError('Incomplete shard coverage')
        provenance.append({'path': str(part), 'commit': manifest['project_git']['commit'],
                           'method': method, 'questions': len(part_records),
                           'sha256': {name: hashlib.sha256((part / name).read_bytes()).hexdigest()
                                      for name in ('manifest.json', 'predictions.jsonl', 'metrics.json')}})
        # 同一 run 目录可包含多个方法；按父目录去重，避免将整次占卡重复计费。
        resource_runs[str(part.parent)] = {'gpu_hours': run.get('gpu_hours'),
                                         'wall_seconds': run.get('wall_seconds'),
                                         'gpu': run.get('CUDA_VISIBLE_DEVICES')}
    # 所有分片合并后，每种方法必须覆盖同一完整预期集合，才计算可比较的结果。
    if any(set(rows) != set(expected) for rows in records.values()):
        raise ValueError('Requested methods do not cover the entire frozen selection')
    output.mkdir(parents=True)
    summary = {}
    for method, rows in records.items():
        method_output = output / method
        method_output.mkdir()
        ordered = [rows[key] for key in sorted(expected)]
        (method_output / 'predictions.jsonl').write_text(
            ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in ordered), encoding='utf-8')
        metrics = summarize(ordered)
        # 重新从合并后的逐题 judge 文本计数，不能直接平均不同大小分片的 accuracy。
        # 例如 1/2 与 9/10 的合并准确率是 10/12，而不是 (50%+90%)/2。
        metrics.update(complete=True, expected_questions=len(expected))
        write_json(method_output / 'metrics.json', metrics)
        summary[method] = metrics
    write_json(output / 'split.json', split)
    write_json(output / 'benchmark-summary.json', summary)
    # 任一 run 缺少计时就将汇总成本留空，避免把未知用量当成零。
    costs = [r['gpu_hours'] for r in resource_runs.values()]
    write_json(output / 'aggregation.json', {
        'complete': True, 'parts': provenance, 'implementation': reference_implementation,
        'protocol': reference_protocol, 'runtime': reference_runtime, 'resource_runs': resource_runs,
        'gpu_hours': sum(costs) if all(cost is not None for cost in costs) else None,
        'split_sha256': hashlib.sha256(split_path.read_bytes()).hexdigest(),
        'merged_split_sha256': hashlib.sha256((output / 'split.json').read_bytes()).hexdigest(),
    })
    return summary
