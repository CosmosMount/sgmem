"""Run content-only retrieval baselines with the GroupMemBench QA protocol."""

# Part 1 / Part 3 共用执行主干。支持基线、结构化检索和离线记忆排名三种来源。
# 阅读顺序为固定题目 -> 核对配置/输入 -> 检索 -> QA/judge -> 落盘 -> 汇总。
# Part 2 使用这里保存的原消息、模型输出和错误记录分析失败。

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

from groupmem.data import load_messages, load_questions
from groupmem.qa import JudgeFailure, LocalClient, evaluate_question, summarize
from groupmem.methods import build_retriever

CATEGORIES = ("multi_hop", "knowledge_update", "temporal", "user_implicit", "term_ambiguity", "abstention")
DOMAINS = ("Finance", "Technology", "Healthcare", "Manufacturing")


def question_file(benchmark: Path, domain: str, category: str) -> Path:
    return benchmark / "questions" / domain / f"{category}.jsonl"


def make_split(benchmark: Path, domains: list[str], seed: int, dev_fraction: float) -> dict:
    """Deterministic question-level stratification; does not claim dialogue independence."""
    # cli.split 的自定义划分入口；正式报告使用已经公布的 split.json，不在每轮实验重抽。
    if not 0 < dev_fraction < 1:
        raise ValueError("dev fraction must be between 0 and 1")
    # 按领域×题型分层抽题，使每个单元都同时有 dev 与 test。
    # 两部分共享历史对话；这是题目级留出，不能解释为独立对话间泛化。
    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"dev": [], "test": []}
    for domain in domains:
        for category in CATEGORIES:
            questions = load_questions(question_file(benchmark, domain, category), domain, category)
            if len(questions) < 2:
                raise ValueError(f"Need at least two questions for {domain}/{category}")
            # 先排序再用固定随机种子抽样，排除输入文件行序变化的影响。
            # 正式比较读取已发布 split，此函数用于创建新的自定义划分。
            ids = sorted(question["id"] for question in questions)
            rng.shuffle(ids)
            # 把四舍五入后的 dev 题数限制在 [1, N-1]，两边至少各一题；上面已拒绝 N<2。
            # 切片来自同一个打乱列表，前缀和后缀天然互斥且并集等于本格的全部题号。
            ndev = max(1, min(len(ids) - 1, round(len(ids) * dev_fraction)))
            for partition, selected in (("dev", ids[:ndev]), ("test", ids[ndev:])):
                splits[partition].extend({"domain": domain, "category": category, "id": qid} for qid in selected)
    return {"seed": seed, "dev_fraction": dev_fraction, "unit": "question", **splits}


def split_keys(path: Path, partition: str) -> set[tuple[str, str, str]]:
    # run 用返回的集合做选题与归属查询。先在 list 上比较数量，再转 set，
    # 否则 set 会悄悄折叠重复项，无法发现划分文件中同题出现两次。
    # 显式检查重复和 dev/test 交集，后续用完整题目身份选题。
    data = json.loads(path.read_text(encoding="utf-8"))
    sets = {}
    for name in ("dev", "test"):
        rows = data[name]
        keys = [(row["domain"], row["category"], row["id"]) for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate question in split {name}")
        sets[name] = set(keys)
    if sets["dev"] & sets["test"]:
        raise ValueError("Development and test splits overlap")
    return sets['dev'] | sets['test'] if partition == 'all' else sets[partition]


def _git_info(path: Path) -> dict:
    # 同时记录 commit 和工作区状态；只有 commit 不能说明运行时是否有未提交改动。
    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(["git", "-C", str(path), *args], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--porcelain")}


def write_json(path: Path, value: object) -> None:
    """Replace a small snapshot atomically; the JSONL attempt log is append-only."""
    # 先写临时文件再替换，使读取方看到完整旧快照或完整新快照。
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _checkpoint(path: Path) -> list[dict]:
    """Recover only an incomplete final write, preserving the discarded bytes."""
    # run(--resume) 的输入是 append-only attempts 日志；此函数只修复字节层面的末尾中断，
    # 不负责判定题号/方法是否属于当前实验，语义身份由 run 随后验证。
    if not path.exists():
        return []
    raw = path.read_bytes()
    # 保留每行换行符并累计“字节偏移”。UTF-8 中文字符不一定占一个字节，
    # 因而不能用字符串字符数作为 truncate 的文件位置。
    lines = raw.splitlines(keepends=True)
    records = []
    offset = 0
    for i, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            # 仅容许最后一条未写完的 JSON；中间坏行或已结束的坏行意味着损坏，
            # 直接报错。丢弃的尾字节另存，可追查中断发生在哪里。
            if i != len(lines) - 1 or line.endswith(b'\n'):
                raise ValueError(f'Corrupt checkpoint at line {i + 1}: {path}')
            tail = path.with_name(f'interrupted-tail-{time.time_ns()}.bin')
            tail.write_bytes(line)
            with path.open('r+b') as handle:
                handle.truncate(offset)
            break
        offset += len(line)
    else:
        # for-else 仅在所有行都成功解析时执行。最后一条完整 JSON 可能恰好还没写换行，
        # 补上换行后，下一次追加不会把两条合法 JSON 粘在同一行。
        if raw and not raw.endswith(b'\n'):
            with path.open('ab') as handle:
                handle.write(b'\n')
    return records


def run(args, client_factory=None) -> Path:
    # 上游：cli.main（HTTP）或 run_local_baselines.main（本地 DirectClient）。
    # 下游：在线 build_retriever/retrieve 或离线 load_rankings，再统一 evaluate_question。
    # 返回输出目录 Path；模型答案本身持久化在 predictions.jsonl，不作为函数返回值传递。
    # 1. 先确定完整预期题目集合，所有完成状态与分母都以 expected 为准。
    # client_factory 让 HTTP 客户端和本地 Transformers 共用这一评测流程。
    benchmark = Path(args.benchmark).resolve()
    output = Path(args.output).resolve()
    resume = getattr(args, 'resume', False)
    if bool(args.split) != bool(args.partition):
        raise ValueError('split and partition must be provided together')
    selected = split_keys(Path(args.split), args.partition) if args.split else None
    if len(set(args.domains)) != len(args.domains) or len(set(args.categories)) != len(args.categories):
        raise ValueError("Domains and categories must not be repeated")
    if args.top_k <= 0 or args.batch_size <= 0 or (args.limit is not None and args.limit <= 0):
        raise ValueError("top-k, batch-size and limit must be positive")
    if selected is not None:
        allowed = {(domain, category) for domain in args.domains for category in args.categories}
        # key=(domain,category,id)，key[:2] 是实验选择的格子；先限定格子，再验证题号存在。
        selected = {key for key in selected if key[:2] in allowed}
        if not selected:
            raise ValueError("No split questions match the selected domains and categories")
    questions_by_cell = {
        (domain, category): load_questions(question_file(benchmark, domain, category), domain, category)
        for domain in args.domains for category in args.categories
    }
    if selected is not None:
        available = {(domain, category, question["id"])
                     for (domain, category), questions in questions_by_cell.items() for question in questions}
        missing = selected - available
        # 集合差能发现“题数看似正确，但具体题号不在语料中”；不能只检查两边长度。
        if missing:
            raise ValueError(f"Split contains {len(missing)} question IDs absent from benchmark")

    # questions_by_cell 把加载与执行分开：同一格问题只读一次，下面的运行循环复用它。
    for (domain, category), questions in questions_by_cell.items():
        if selected is not None:
            questions = [q for q in questions if (domain, category, q['id']) in selected]
        questions_by_cell[domain, category] = questions[:args.limit] if args.limit is not None else questions
    # expected 同时是完整题目字典、完成条件的集合和最终输出顺序。
    # 小样本 limit 在每个领域×题型内应用，所以不是整个运行的全局题数上限。
    expected = {(d, c, q['id']): q for (d, c), qs in questions_by_cell.items() for q in qs}
    if not expected:
        raise ValueError('No questions selected')
    partition_by_id = {}
    if args.split:
        for partition in ('dev', 'test'):
            partition_by_id.update({key: partition for key in split_keys(Path(args.split), partition)})
    # 2. 固定上游提示并记录内容哈希。路径相同但内容有变也应拒绝混入旧运行。
    agent_path = benchmark / 'prompts/hipporag_agent_system.txt'
    judge_path = benchmark / 'prompts/hipporag_judge_system.txt'
    agent_system = agent_path.read_text(encoding='utf-8').strip()
    judge_system = judge_path.read_text(encoding='utf-8').strip()
    inputs = [agent_path, judge_path]
    inputs += [benchmark / f'data/final/{d}/synthetic_domain_channels_rolevariants_{d}.json' for d in args.domains]
    inputs += [question_file(benchmark, d, c) for d, c in questions_by_cell]
    fingerprints = {str(p.relative_to(benchmark)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    if args.split:
        fingerprints['split'] = hashlib.sha256(Path(args.split).read_bytes()).hexdigest()
    config = {key: value for key, value in vars(args).items() if key not in {'handler', 'resume'}}
    # resume 是本次执行方式，handler 是分发对象，两者不定义实验条件；其余参数都纳入身份。
    config["benchmark"] = str(benchmark)
    manifest = {
        'schema_version': 2,
        "config": config,
        "project_git": _git_info(Path(args.project_root).resolve()),
        "benchmark_git": _git_info(benchmark),
        'input_sha256': fingerprints,
        "evaluation": "GroupMemBench prompt and typed-summary protocol with local models",
    }
    replay = None
    context = None
    # Part 3 的记忆管线先建库/检索，再把可核对来源的排名送入同一 QA。
    # 这里的 retrieval_seconds 只计排名查表，上游建库和检索耗时需要另查记录。
    if getattr(args, 'precomputed', None):
        from groupmem.memory.precomputed import context_protocol, load_rankings

        context = context_protocol(args.method)
        if context is not None:
            from groupmem.memory.context import select_units

            if client_factory is None or args.base_url != 'in-process':
                raise ValueError('Native context requires the in-process QA client')
            # 原生上下文以 token 数限制，需用实际 QA tokenizer 算预算，
            # 因此 manifest 显式记录独立协议，top_k 置空。
            config['top_k'] = None
            # manifest['config'] 引用同一个 config 字典；此赋值也更新清单中的上下文口径。
            manifest['context_protocol'] = context
        replay, provenance, context_sources = load_rankings(args.precomputed, args.method, benchmark, expected, args.top_k)
        # replay[qid] = (已验证命中/记忆单元, 查询轨迹)；provenance 绑定导出文件，
        # context_sources[domain] 保存权威原消息，用于稍后的 token 预算和来源核对。
        manifest['precomputed'] = provenance
        manifest['retrieval_timing'] = 'Precomputed ranking lookup, excluding upstream retrieval'
    index_times = {}
    records_by_id = {}
    # 3. 续跑先检查代码、配置、提示、语料和划分身份，再读取逐题尝试。
    # 注释也会影响源码/commit 指纹，旧实验应在记录的原提交下恢复。
    if resume:
        previous = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
        if any(previous.get(key) != value for key, value in manifest.items()):
            raise ValueError('Resume rejected: configuration, source, or input fingerprint changed')
        index_times = previous.get('index_seconds_by_domain', {})
        for record in _checkpoint(output / 'attempts.jsonl'):
            qid = (record['domain'], record['category'], record['question_id'])
            if qid not in expected or record['method'] != args.method:
                raise ValueError('Checkpoint contains a question outside this run')
            prior = records_by_id.get(qid)
            if prior and prior['status'] == 'ok':
                raise ValueError('Checkpoint repeats a completed question')
            # 保留最后一次失败尝试供重试；成功的题目只能出现一次。
            # 同题先 error 再 ok 可覆盖内存中的旧记录；一旦已有 ok，再出现任何记录都拒绝。
            # 磁盘 attempts 仍保留两次尝试，最终 predictions 才折叠为每题一个结果。
            records_by_id[qid] = record
        manifest = previous
    else:
        output.mkdir(parents=True, exist_ok=False)
        manifest['started_at_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    manifest.update(status='running', expected_questions=len(expected))
    write_json(output / 'manifest.json', manifest)
    key = os.environ.get("SGMEM_API_KEY")
    client_factory = client_factory or LocalClient
    # 两个客户端表示回答/判分两个职责；DirectClient 版本在外层闭包共享同一份模型权重。
    answer_client = client_factory(args.base_url, args.answer_model, timeout=args.timeout, api_key=key)
    judge_client = client_factory(args.base_url, args.judge_model or args.answer_model, timeout=args.timeout, api_key=key)
    started = time.perf_counter()
    try:
        if context is not None and not callable(getattr(answer_client, 'tokenizer', None)):
            raise ValueError('Native context requires the in-process answer client tokenizer')
        with (output / 'attempts.jsonl').open('a' if resume else 'x', encoding='utf-8') as handle:
            for domain in args.domains:
                # 成功题在续跑时跳过；失败题会整题重新回答并判分。
                pending = {qid for qid in expected if qid[0] == domain
                           and records_by_id.get(qid, {}).get('status') != 'ok'}
                if not pending:
                    # 该领域没有待跑题就连索引也不重建，恢复不会重复花费已完成领域的建库成本。
                    continue
                # 每个领域建一次在线索引，供该领域各题复用。
                # GroupMemBench 当前使用该领域全部公开历史，未另做逐题时间截断。
                if replay is None:
                    message_path = benchmark / "data/final" / domain / f"synthetic_domain_channels_rolevariants_{domain}.json"
                    messages = load_messages(message_path)
                    index_started = time.perf_counter()
                    retriever = build_retriever(args.method, messages, args.embedding_model, args.device,
                                                args.batch_size, args.embedding_revision)
                    index_times[domain] = index_times.get(domain, 0) + time.perf_counter() - index_started
                for category in args.categories:
                    questions = questions_by_cell[(domain, category)]
                    for q in questions:
                        qid = (domain, category, q['id'])
                        if qid not in pending:
                            continue
                        record = {"domain": domain, "category": category, "question_id": q["id"],
                                  "method": args.method, "question": q["question"],
                                  "asking_user_id": q.get("asking_user_id"), "reference_answer": q["answer"]}
                        if partition_by_id:
                            record['partition'] = partition_by_id[qid]
                        record['attempt'] = records_by_id.get(qid, {}).get('attempt', 0) + 1
                        # DirectClient.context 会写进 generation-audit 的 question 字段；
                        # (题目键, method, attempt, stage) 因此可把一次模型调用关联回这条尝试。
                        for client in (answer_client, judge_client):
                            if hasattr(client, 'context'):
                                client.context = {'domain': domain, 'category': category, 'question_id': q['id'],
                                                  'method': args.method, 'attempt': record['attempt']}
                        try:
                            asker = q.get("asking_user_id") or ""
                            retrieval_started = time.perf_counter()
                            # 4. 检索器仅接收问题文本、公开提问者和 K。
                            # 记录中保存 reference_answer 便于评估，但它未作为检索参数。
                            if replay is None:
                                retrieved = retriever.retrieve(q["question"], args.top_k, asking_user_id=asker)
                            else:
                                retrieved, record['query_trace'] = replay[qid]
                            record["retrieval_seconds"] = time.perf_counter() - retrieval_started
                            if context is None:
                                record["retrieval"] = retrieved
                                # K 条原消息主协议：evaluate_question 内部负责格式化命中。
                                result = evaluate_question(q, retrieved, answer_client, judge_client, agent_system, judge_system)
                            else:
                                # token 预算协议：先用实际回答 tokenizer 选证据前缀，
                                # 再把已渲染 documents 交给同一个 evaluate_question，不二次格式化。
                                documents, trace = select_units(
                                    q, retrieved, answer_client.tokenizer, agent_system, context['budget_tokens'],
                                    sources=context_sources[domain], raw=context['view'] == 'raw-budget',
                                )
                                record['context_trace'] = {**trace, 'view': context['view']}
                                record["retrieval"] = retrieved[:len(documents)]
                                result = evaluate_question(q, [], answer_client, judge_client, agent_system, judge_system,
                                                           documents=documents)
                            record.update(result)
                            # prediction 是 Part 2 标注接口的字段名，answer 是 QA 返回的字段名。
                            record["prediction"] = result["answer"]
                            if context is not None:
                                usage = result.get('answer_usage')
                                if not isinstance(usage, dict) or usage.get('prompt_tokens') != trace['prompt_tokens']:
                                    raise ValueError('Rendered context token count differs from actual answer prompt usage')
                            # 只有问答、判分和必要的预算核验都成功后，整题才标记 ok。
                            record["status"] = "ok"
                        # 失败也先落盘。judge 失败额外保存已产生的回答，便于诊断
                        # “召回不足、回答错误、服务故障”分别发生在哪一层。
                        except JudgeFailure as exc:
                            record.update(exc.partial)
                            record["prediction"] = exc.partial["answer"]
                            record["status"] = "error"
                            record["error"] = str(exc)
                        except (RuntimeError, ValueError, OSError, TimeoutError) as exc:
                            record["status"] = "error"
                            record["error"] = str(exc)
                        # 5. 每题写入追加日志并刷盘；progress 是可覆盖的进度快照。
                        # attempts 包含失败重试史，最终 predictions 每道题只取最新记录。
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        handle.flush()
                        # flush 将 Python 缓冲交给系统，fsync 请求系统将文件内容刷盘；
                        # 先完成持久化，再更新内存记录和 progress，降低中断造成进度虚报的风险。
                        os.fsync(handle.fileno())
                        records_by_id[qid] = record
                        write_json(output / 'progress.json', {
                            'expected': len(expected), 'recorded': len(records_by_id),
                            'completed': sum(r['status'] == 'ok' for r in records_by_id.values()),
                            'last_question': list(qid),
                            'updated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                        })
                        print(f"{domain}/{category}/{q['id']}: {record['status']} {record.get('judge_answer', '')}", flush=True)
                        if record['status'] == 'error':
                            # 已经保存失败记录后停止本轮；修复原因再 --resume，避免持续制造同类错误。
                            raise RuntimeError(f'Model call failed for {qid}; fix the cause, then resume')
                if replay is None:
                    del retriever
    finally:
        # 6. 正常结束与异常结束都保存已有结果；完成条件同时检查覆盖率与 status。
        # 有 metrics 文件不等于任务完成，还需检查 complete 和 expected_questions。
        records = [records_by_id[qid] for qid in expected if qid in records_by_id]
        # expected 的键序保证恢复前后输出排列一致；不能只以“已记录行数”等于题数判完成，
        # 还要求所有最后尝试均 ok。即使中途抛异常，也保留已完成与失败的现有记录。
        manifest['status'] = 'complete' if len(records) == len(expected) and all(r['status'] == 'ok' for r in records) else 'incomplete'
        manifest['index_seconds_by_domain'] = index_times
        manifest['wall_seconds'] = manifest.get('wall_seconds', 0) + time.perf_counter() - started
        manifest['question_ids'] = [{'domain': r['domain'], 'category': r['category'], 'id': r['question_id']} for r in records]
        temporary = output / 'predictions.jsonl.tmp'
        temporary.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf-8')
        temporary.replace(output / 'predictions.jsonl')
        metrics = summarize(records)
        # summarize 的分母是已记录条数；expected_questions/complete 额外揭示缺题。
        # 只有 complete=True 的全覆盖结果才适合报告整份 benchmark 的准确率。
        metrics['expected_questions'] = len(expected)
        metrics['complete'] = manifest['status'] == 'complete'
        write_json(output / 'metrics.json', metrics)
        write_json(output / 'manifest.json', manifest)
    return output
