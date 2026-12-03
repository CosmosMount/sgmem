# Part 1 / Part 2 / Part 3：中文代码面试导读

本文对应队友整理后的 `groupmem` 框架，以 `main` 的 `6979ebe` 为注释基线。代码中的 `# Part 1/2/3` 和中文说明帮助定位实现；历史实验仍以结果记录中的原始提交和配置为准。

## 1. 老师实际考查什么

依据仓库中的[评分细则](<requirements/AIAA4051_Project_Evaluation (1).pdf>)，code interview 是个人考核，100 分折合课程总成绩 12%。

| 项目 | 分数 | 应准备的具体能力 |
|---|---:|---|
| Q1：Core implementation | 20 | 打开函数，解释输入、输出、核心步骤和设计理由 |
| Q2：Trace reported results | 20 | 从报告一行数字定位配置、划分、逐题结果及统计函数 |
| Q3：Behavior and failures | 20 | 解释一个成功与一个失败案例，以及边界条件下代码如何处理 |
| Organization and modularity | 10 | 说清目录职责、共用流程与方法接口 |
| Naming and local clarity | 10 | 解释关键变量、消息身份、题目身份和分数含义 |
| Comments and documentation | 10 | 注释解释算法与约束，能结合文档阅读实际代码 |
| Configuration and experiment traceability | 10 | 找到模型、参数、源码、划分、调用日志与证据链 |

前三项合计代码理解 60 分，后四项合计可读性 40 分。Topic 12 的 Part 1/2/3/4 权重是另一套项目任务划分，见[选题要求](<requirements/AIAA4051_26Fall_Final_Research_Projects (1).pdf>)。准备时，每位成员都应能讲通一条完整数据流，再深入自己负责的模块。

## 2. 按 Part 找代码

| 部分 | 文件与关键函数 | 阅读目的 |
|---|---|---|
| Part 1：数据 | [`data.py`](../src/groupmem/data.py)：`load_messages`、`load_questions` | 原始群聊怎样变成统一消息和题目；哪些字段可供检索使用 |
| Part 1：基线 | [`bm25/retriever.py`](../src/groupmem/methods/bm25/retriever.py)、[`dense/retriever.py`](../src/groupmem/methods/dense/retriever.py) | 正文索引、E5 前缀、分数和稳定 top-K |
| Part 1/3：执行 | [`runner.py`](../src/groupmem/runner.py)：`run`；[`run_local_baselines.py`](../scripts/run_local_baselines.py)：`main`、`DirectClient` | 选题、检索、生成、检查点与结果落盘 |
| Part 1/3：统一问答 | [`qa.py`](../src/groupmem/qa.py)：`evaluate_question`、`official_correct`、`summarize` | QA 与 judge 的输入边界、正式正确率和失败状态 |
| Part 1/3：配置与分片 | [`cli.py`](../src/groupmem/cli.py)、[`shards.py`](../src/groupmem/shards.py) | HTTP 入口、冻结划分、多卡互斥分工和严格合并 |
| Part 2：归因 | [`analysis.py`](../src/groupmem/analysis.py)：`build_annotation_template`、`summarize_annotations` | 标注模板、F1–F9 分类、支持消息与分母 |
| Part 2：核验与诊断 | [`verify_part12_evidence.py`](../scripts/evaluation/verify_part12_evidence.py)、[`analyze_full_baselines.py`](../scripts/evaluation/analyze_full_baselines.py)、[`analyze_metadata_hints.py`](../scripts/evaluation/analyze_metadata_hints.py) | 已保存失败如何对应原文；元数据有哪些可用线索 |
| Part 3：有界回复 | [`reply/retriever.py`](../src/groupmem/methods/reply/retriever.py)：`expand`、`retrieve` | 两跳父子回复、保留前缀、有限槽位和质量门槛 |
| Part 3：主方案 | [`structured/query.py`](../src/groupmem/methods/structured/query.py)、[`structured/retriever.py`](../src/groupmem/methods/structured/retriever.py)：`query_plan`、`candidate_orders`、`reciprocal_rank_fusion` | 公开元数据怎样进入召回与排名，hybrid-meta 与 hybrid 的差别 |
| Part 3：四个探索方向 | [`densex/`](../src/groupmem/methods/densex/)、[`lightmem/`](../src/groupmem/methods/lightmem/)、[`raptor/`](../src/groupmem/methods/raptor/)、[`hipporag/`](../src/groupmem/methods/hipporag/) | 命题、话题记忆、摘要层级、关联图怎样构建和回溯原文 |
| Part 3：共用记忆接口 | [`memory/ranking.py`](../src/groupmem/memory/ranking.py)、[`precomputed.py`](../src/groupmem/memory/precomputed.py)、[`context.py`](../src/groupmem/memory/context.py) | 排名导出、来源核对、元数据配对和 token 预算 |
| Part 3：选型与分析 | [`select_exploration.py`](../scripts/evaluation/select_exploration.py)、[`analyze_frozen_test.py`](../scripts/evaluation/analyze_frozen_test.py)、[`replay_cases.py`](../scripts/evaluation/replay_cases.py) | dev 选择、冻结依据、test 配对得失和案例回放 |

Part 2 读取 Part 1 的逐题结果；Part 3 继续使用 Part 1 的回答和评分代码。文件按功能组织，因此共用模块有多个 Part 标签。Part 4 是报告与展示，主要由 `docs/` 中的说明和结果支撑。

## 3. 第一遍：跟着一道题走完整流程

```text
公布的 split + GroupMemBench 原消息/问题
  -> runner.run 确定预期题目与配置身份
  -> load_messages + build_retriever（每个领域复用索引）
  -> retrieve(question, K, asking_user_id=asker)
  -> evaluate_question：原文上下文 -> QA 回答 -> judge 对照参考答案
  -> attempts.jsonl -> predictions.jsonl -> summarize -> metrics.json
```

四个记忆方法在检索前增加“公开输入导出 → 离线建库 → 排名导出”，随后由 `memory/precomputed.py` 核对原消息、问题身份和完成状态，再接回同一条 QA 流程。

阅读时需要弄清以下六点：

1. **消息与题目身份不同。** 消息是 `(domain, id)`；题目是 `(domain, category, id)`。题号字符串不能独自作为跨域唯一键。同一道题在两个方法下会产生两条结果。
2. **加载金标不等于给模型看金标。** `load_questions` 包含参考答案，`runner` 只将问题文本、公开提问者 ID 和 K 传给检索器；`build_answer_prompt` 不读答案。参考答案在 `evaluate_question` 的 judge 提示中加入。
3. **基线 QA 也能看到元数据标签。** `format_message` 把原消息的人物、群组等字段放进上下文。Part 3 的关键是这些字段在检索阶段已经影响了候选和排名。
4. **QA 和 judge 是两次调用。** 正式本地入口 `run_local_baselines.py` 用同一个 Qwen3-8B 模型、不同提示完成两项任务；`python -m groupmem run` 则使用 HTTP 客户端。回答上限 512 tokens，判分上限 256 tokens，均记录结束原因。
5. **正式分数使用 `official_correct`。** 判分字符串移除非字母并转小写后，必须恰好为 `correct`。`parse_judgment` 较宽松，用于解释输出和统计 unclear；不能拿它的布尔结果替代正式分数。
6. **完成状态必须核对覆盖。** 成功调用但无法解析的判分仍计入分母；调用错误会让相应准确率暂不可用。`attempts` 保留失败重试，最终预测每题只取最新记录；有一个 `metrics.json` 文件不足以证明运行完成。

当前协议是四域完整历史上的题目级划分：all=715，dev=179，test=536。dev/test 共用历史对话，代码没有另做逐题时间窗口，因此面试中应说明这一泛化边界。

## 4. Q1：把核心算法讲明白

### Part 1：为什么需要两个基线

BM25 对消息正文分词，使用词频饱和、IDF 和长度归一化计算词法相关性；没有训练额外模型。E5 对消息加 `passage:`、对问题加 `query:`，保存归一化向量，再用点积计算余弦相似度。两者最终都返回原消息对象和分数，同分时沿用固定输入顺序。

可追问：名字、术语或特定状态词为什么可能更适合 BM25？语义改写为什么可能帮助 Dense？两者分数的尺度不同，不能当成同一概率直接相加。BM25 的英语分词规则在 `text.py`，不应声称是通用中文分词器。

### Part 2：如何证明“结构有帮助”

从一个判错样本回查参考答案、实际回答、检索 ID 和原消息，先定位是召回、QA 推理还是判分问题，再填写支持消息及 F1–F9 类型。`annotate` 只生成空模板，`analyze` 只验证和汇总填写后的标签，不会自动给出可靠原因。

F1–F6 对应人物、群组、观点归属、回复、时间更新、跨参与者推理；F7 是其他检索问题，F8 是 QA 推理，F9 是判分争议。F9 保留原始正式判分并单独列出。当前样本是 24 道 dev 题、38 条失败记录，其中 4 条为 F9；这些是经过 AI 辅助来源核对的诊断样本，不能称为全 test 的独立人工金标。

需要区分三个观测：支持消息在图中可达、支持消息进入最终前十、模型回答因此修复。回复可达性检查只能支持第一个结论。

### Part 3 主方案：hybrid-meta

在 `StructuredRetriever.candidate_orders` 中，正文 BM25 和 E5 各取最多 `max(50, K)` 条候选。hybrid-meta 再从公开问题解析群组、阶段、话题和人物线索，以这些条件筛选全库消息，并用去掉已匹配范围名称后的剩余问题做 BM25 排序，得到第三条支路。没有合格结构候选时，保留已有正文支路。

`reciprocal_rank_fusion` 对消息在各支路的名次累计 `1 / (60 + rank)`，rank 从 1 开始，同分按原消息次序，最后取 K=10。正文两路最多 100 个不同候选；加入结构支路后最多 150 个。K 相同不代表内部候选池相同。

可追问：结构支路为什么能找回正文两路前 50 之外的消息？因为它在全库分数上施加元数据筛选。为什么不会总偏向提问者自己的发言？只有明确的人物主语，或匹配个人状态表达时才使用提问者作为目标，`asking_user_id` 并不自动等于被问的人。

有界回复是另一个 Part 3 对照：仅使用同群父子链接，限制子节点数和两跳范围，在十条结果中最多替换两条；词法门槛不足时保留原内容命中。`bm25-reply-order` 只在特定顺序词触发时，用 E5 对合格回复排序。它不能保证补齐没有回复链接的语义第二跳。

### 四个探索方向：每人至少能说出机制和风险

| 方法 | 当前实现的关键步骤 | 应能解释的局限 |
|---|---|---|
| Dense X | 单条消息抽取命题；命题向量检索；每条父消息取其命题最高分 | 命题可能丢失条件或否定；异常抽取显式回退原文；原生命题与回溯原文效果不同 |
| LightMem | 分群压缩、分段、STM 事实抽取、LTM 与有界 sleep；查询时检索同域全部群组 | sleep 合并或删除会损失细节；来源 ID 正确不保证事实仍完整；pre/post 是关键消融 |
| RAPTOR | 固定上游聚类与递归摘要；节点保留孩子与来源；分数向后代传播后投影原消息 | 软聚类可共享孩子；摘要可能泛化过度；leaf-only 隔离上层摘要的影响 |
| HippoRAG 2 | NER/OpenIE、phrase/passage 图、事实识别过滤、PPR、原消息映射 | 实体/关系抽取、关系匹配和同义边都可能出错；合法空识别与异常须区分；DPR 隔离图传播 |

这四种方法的 `-meta` 对照在**同一份最多 50 条原消息候选中重排**，与在线 hybrid-meta 从全库新增结构候选不同。不要把两种设计讲成同一个召回过程。

独立的 native / raw-budget 实验使用 3,500 个实际 QA 证据增量 tokens。native 返回命题、摘要或事实；raw-budget 沿用相应方法的原消息排名。两者分别导出候选，`context.select_units` 计算完整聊天模板相对于空证据提示的增量，遇到第一条超预算单元就停止。它们不是 K=10 主表里的同一协议。

## 5. Q2：从一行结果追到实现

| 面试可能指向的数字 | 仓库证据 | 对应实现 / 应说明的分母 |
|---|---|---|
| BM25 234/715、Dense 204/715 | [`part12-full-20261105/metrics.json`](evidence/part12-full-20261105/metrics.json)、[`outcomes.jsonl`](evidence/part12-full-20261105/outcomes.jsonl) | `qa.official_correct`、`qa.summarize`；这是 all，不能与 536 道 test 的比例直接混比 |
| 24 道诊断题、38 条失败 | [`failure-annotations.jsonl`](evidence/part12-full-20261105/failure-annotations.jsonl)、`verify_part12_evidence.py` | 按域×题型固定抽样；同题的两个方法可各算一条失败 |
| dev 选中 hybrid-meta：65/179，对照 hybrid：62/179 | [`structured-qa-dev.json`](evidence/structured-qa-dev.json)、[`structured-freeze.json`](evidence/structured-freeze.json) | `select_exploration.select`；先按 dev 正确数，再按有证据修复、成本和固定顺序选型 |
| test：hybrid-meta 177/536，对照 164/536 | [`structured-test-comparison.json`](evidence/structured-test-comparison.json) | `runs[method].metrics.overall` 与 `paired.overall`；`analyze_frozen_test.py` 保存配对分析 |
| 四方向 20 个 dev 条件及最终 HippoRAG test | [`memory-final-20261128.json`](evidence/memory-final-20261128.json) | `dev` 与 `frozen_test` 分开；HippoRAG 0.90 基础 166/536、元数据 167/536 |

以结构化 test 为例，两个方法在相同题目上有 35 道新增正确、22 道退化，净增 13 道，即约 2.43 个百分点。精确 McNemar p≈0.111，不能声称统计显著；hybrid-meta 的 177 题也比 BM25 的 178 题少一题。应说清改进相对于哪个对照成立。

完整追溯顺序是：报告表格 → 汇总 JSON → 同题键对应的逐题结果 → 检索 ID/分数与原文 → QA/judge 输出 → 运行配置及源码身份。`outcomes.jsonl` 是紧凑归档；完整运行另有 `manifest.json`、`run-config.json`、`generation-audit.jsonl` 和 `attempts.jsonl`。仓库未包含全部原始推理日志，只有汇总的地方应明确证据粒度。

四个方向都完成了开发集探索，但 RAPTOR、LightMem 没有完整 test 准确率。Dense X 的 test 和后续冻结的 HippoRAG test 属于先后进行的比较，不能表述成四方法一次性盲选后全部完成 test。详细数字以[实验结果](results.md)为准。

## 6. Q3：行为与失败的练习题

| 追问 | 应指向的代码与回答要点 |
|---|---|
| 正确消息已在 top-10，为什么仍答错？ | `qa.evaluate_question`；检查证据歧义、顺序、人物归属、截断和推理。增加召回不必然修复 QA |
| 正文候选没命中，元数据能否补救？ | 在线 `candidate_orders` 可新增范围内候选；记忆 `PairedMemoryRetriever` 只重排已有池，不能找回池外消息 |
| 元数据不完整或问题没有明确人物怎么办？ | `query_plan` 和掩码构造；保留正文支路，不能用参考答案猜目标人物或群组 |
| 重启会不会重复算成功题？ | `runner` 先校验清单、读取 attempts；跳过成功题，失败题整题重试，最终分母按完整题目键集合检查 |
| judge 输出 `Correct because ...` 算答对吗？ | 正式 `official_correct` 要求归一化后完全匹配，宽松解析结果不替代正式分数 |
| 模型回答截断时怎么办？ | 保存实际输出与 `length`，按实际输出判分；不能把已截断回答当成未截断成功，也不能静默丢题 |
| LightMem 来源齐全，为什么还会退化？ | `_check_updates` 检查来源与操作一致，事实文本仍可能漏掉条件；用 pre/post 和已保存多跳案例解释 |
| HippoRAG 输出关系不在候选中怎么办？ | `CheckedFilter.rerank` 优先精确匹配，否则映射到最近候选，记录 `remapped_triples`；弱匹配可能引入噪声 |
| 为什么改注释后旧实验不能直接 resume？ | 源码字节、commit 或适配器指纹也在恢复身份中；历史恢复使用原提交，不能改清单绕过校验 |
| 我们训练过模型吗？GPU-hours 包含什么？ | 本项目使用固定模型推理；建库、QA/judge 及失败重试消耗 GPU。不同账本可能覆盖同一阶段，汇总需要去重 |

## 7. 面试前可直接做的离线练习

在仓库根目录、按 [README](../README.md) 配好的环境中执行：

```bash
python -m groupmem --help
python scripts/evaluation/verify_part12_evidence.py
python scripts/evaluation/verify_part12_evidence.py --benchmark external/GroupMemBench
python scripts/evaluation/replay_cases.py --list
```

第三条需要已初始化的固定 GroupMemBench 子模块，会额外检查来源消息与回复关系。上述命令不调用模型。已有[六个案例的离线回放](evidence/report/case-demo.html)可配合代码阅读；`Technology/multi_hop_24` 展示支持消息加入，`Healthcare/temporal_23` 展示证据仍在却回答退化，`Finance/term_ambiguity_14` 展示判分争议。

每位成员各挑一条案例，现场完成四步：找出题目与方法；指出检索如何改变；解释 QA/judge 输出；给出结论的适用范围。再相互交换案例，检查能否独立走通。

当前重构版有一个历史审计入口限制：`analyze_reply_qa.py` 固定比较 `src/groupmem/runner.py`，而旧运行在 `src/sgmem` 下。直接拿旧原始运行执行它或其上层 `analyze_exploration.py` 会遇到路径/键不兼容，应在对应历史提交下重审；上面的离线核验入口不受此问题影响。完整说明见[评测与结果复核](evaluation.md)。

注释版本保留模型提示、参数、算法和保存结果。源码中的注释说明当前实现，不能替代实际运行，也不能将历史测试数量当作重构版当前测试结果。当前仓库没有 `tests/` 目录；面试时应分别说明静态代码核对、归档证据复算和真实模型推理三类验证。

## 8. 第二遍：逐行精读与跨函数追踪

读过第 3 节后，按下面的调用关系打开源码。关键计算旁的中文注释进一步说明了维度、索引、排序、判断条件和下游用途。面试时，应先指出正在解释的变量来自哪里，再解释这一行怎样改变它，最后指出结果由哪个函数使用。

### 8.1 一道题的函数调用关系

```mermaid
flowchart TD
    local["run_local_baselines.main：加载一次模型，定义 DirectClient"] --> run["runner.run：选题、恢复、逐题调度"]
    http["cli.main：HTTP 运行入口"] --> run
    run --> online["build_retriever → retrieve：在线检索"]
    run --> offline["load_rankings：核验离线排名及来源"]
    online --> qa["evaluate_question：接收原消息或已渲染证据"]
    offline --> raw["K 条原消息命中"]
    offline --> budget["select_units：按实际 tokenizer 选证据前缀"]
    raw --> qa
    budget --> qa
    qa --> prompt["format_message / build_answer_prompt"]
    prompt --> answer["answer_client.complete → extract_final"]
    answer --> judge["加入参考答案 → judge_client.complete"]
    judge --> verdict["extract_final → parse_judgment + official_correct"]
    verdict --> record["runner 保存尝试、最终预测 → summarize"]
    record --> part2["build_annotation_template → 人工补标 → summarize_annotations"]
```

这里的两个入口共用 `runner.run`；本地入口通过 `client_factory=DirectClient` 替换客户端实现。`DirectClient` 定义在 `main` 内部，访问外层已经加载的模型和 tokenizer。回答与判分的两个客户端实例共享模型权重，但分别保存自己的最近一次用量和结束原因。

图中的 `format_message` 只用于原消息；`select_units` 返回的 `documents` 已经渲染好，`evaluate_question` 不会再给它们套一次原消息标签。参考答案到判分阶段才加入，在线检索器收到的是问题文本、K 和公开提问者 ID。

### 8.2 老师指着关键代码行时，应解释什么

下面的表达式均可在对应函数中直接搜索；表内的小数组和计数是教学例子，不是新实验结果。

| 位置 / 核心表达式 | 这一行的具体含义 | 和前后代码的联系 |
|---|---|---|
| `DenseRetriever.retrieve`：向量矩阵与查询向量的 `@` | 消息矩阵为 `N×D`，查询为 `D`，得到每条消息一个分数，共 `N` 个；归一化后点积就是余弦相似度 | 构造函数先用 `self.model.encode` 编码消息，`retrieve` 再编码查询；稳定降序排序得到原消息下标，再构造统一 hit |
| BM25 / Dense：`np.argsort(-scores, kind="stable")[:top_k]` | 负号使升序排序等价于按原分数降序；稳定排序让相同分数沿用输入顺序；切片才限制条数 | 返回的是下标，须用同一个下标取 `self.messages` 和 `scores`，不能把下标当消息 ID |
| `query_plan`：范围线索、人物线索、`content_query` | 群组/阶段/话题来自消息中真实出现的名称；人物来自明确指代或受条件限制的提问者回退；剩余问题供范围内正文排序 | 输出给 `candidate_orders`；记忆方法也复用同一个计划，但只在已有候选中判断元数据 |
| `candidate_orders`：布尔 `scope` / `actor` 掩码 | 数组位置与全库消息顺序一致，逐位置组合范围与人物条件；不同方法分支决定使用哪些条件 | 过滤后仍使用全库 BM25 的分数，不是对每个小群组重建一套 IDF |
| `reciprocal_rank_fusion`：`1.0 / (60 + rank)` | 累加名次贡献而非原始分数；同一消息出现在多条支路会获得多次贡献 | 输入各支路的消息下标序列，返回融合后的下标和分数；`retrieve_with_trace` 再取最终 K 条 |
| `BM25ReplyRetriever.expand`：保留前缀与回复槽 | 从最终保留的正文种子探索有界父子回复；候选还需通过资格和词法门槛，不能直接把所有邻居追加进去 | `retrieve` 先得到正文排序，`expand` 决定哪些尾部位置可以被替换，并保存路径和拒绝原因供诊断 |
| `PropositionRetriever.retrieve`：`np.maximum.reduceat(scores, self.offsets[:-1])` | `offsets` 标记每条父消息的命题分段；每段取最高分，一个父消息只产生一个候选分数 | 命题向量先得到命题分数，再投影回父消息；QA 主协议消费原消息，native 分支才消费命题文本 |
| `PropositionRetriever.retrieve_native`：`np.searchsorted(self.offsets, position, side="right") - 1` | 把命题位置反查为父消息下标；`right` 让恰好落在分段起点的位置归到新的一段 | native 单元同时保存命题文本和父消息来源，后续预算选择与审计依靠该来源关系 |
| `RaptorRetriever.retrieve`：反向遍历节点并比较得分 | 上层节点的编号较大；从后向前把较高分传播到孩子，叶子继承其相关祖先中最好的分数 | 叶子再映射原消息，多条路径可能汇合；该过程不是把祖先得分一路相加 |
| `PairedMemoryRetriever.rank`：`base` 与 `metadata` 两条名次序列 | 两条序列中的数值是同一候选池的位置；元数据仅对命中的位置增加 RRF 贡献 | `ids[position]` 转回真实消息 ID；与在线结构支路不同，这一步不能新增池外消息 |
| `select_units`：完整提示 token 数减空证据提示 token 数 | 度量证据实际增加的输入长度，包含编号、分隔符和聊天模板的影响；不是字符长度，也不是单段 token 数简单相加 | 每增加一个候选都重算整个前缀；第一条超预算就停止，`runner` 再与真实回答调用的 prompt 用量核对 |
| `DirectClient.complete`：`result[0, n_input:]` | 输出包含输入提示和新生成内容；第一个索引取单题样本，切片去掉前面的输入 tokens | 只解码新生成部分，避免把提示误当答案；生成 token 计数还包括被解码器省略的特殊 token |
| `evaluate_question`：先保存回答，再调用 judge | 回答与判分是两个阶段，不能在第二次调用后才读取第一次的用量；判分异常以 `JudgeFailure.partial` 保留已生成答案 | `runner` 接住异常，保存失败尝试；成功返回时把 `answer` 复制为 Part 2 使用的 `prediction` |
| `official_correct`：删去非英文字母后整串等于 `correct` | `Correct.` 通过；`Incorrect` 和 `Correct because ...` 不通过；这是严格格式匹配，没有置信度阈值 | `parse_judgment` 仅作宽松诊断；`summarize` 用保存的 judge 文本重新计算正式分子 |
| `summarize.aggregate`：`correct / total` 与错误状态 | 分母是传入的最终记录数，包括正常完成但答错或 unclear 的记录；存在调用错误时不报告完整准确率 | 外层 `runner` 还检查实际题目覆盖和 `complete`；本函数本身不检测缺题或重复题 |
| `summarize_annotations`：`evidence_set & retrieved_ids` / `evidence_set <= retrieved_ids` | 前者判断至少命中一条，后者判断所有支持消息都命中；只有支持集合非空才进入统计 | 同一个失败可能有多标签，但只有一个主标签；证据覆盖、主标签和多标签必须各用自己的分母 |
| `select_exploration.select`：`(-correct, -grounded_repairs, gpu_hours)` | `min` 按元组从左到右比较；负号让更多正确题和更多有证据修复优先，随后才比较较小成本 | 全部指标相同则沿用候选顺序；依据来自 dev，输出冻结记录供 test 审计读取 |
| `analyze_frozen_test.audit_generation`：题目、尝试号、阶段组成的键 | 同题重试不能覆盖历史调用；回答与判分也不能混为一次调用 | 配对比较使用双方各自最终成功尝试，早先失败调用仍计入重试资源 |

### 8.3 三个值得手算的例子

**RRF：多支路命中为什么可能超过某一路第一名？** 设 A 只在 BM25 排第一，B 在 BM25 排第二、Dense 排第三。A 得 `1/61≈0.01639`，B 得 `1/62+1/63≈0.03200`，因此 B 排在 A 前。这个例子说明融合比较的是排名证据，不要求 BM25 与余弦分数同尺度。继续追问时，应能指出融合后的下标如何取回原消息，及同分如何确定顺序。

**Dense X：为什么同一消息的多条命题不占多个前十名额？** 设三条消息分别有 2、1、3 条命题，`offsets=[0,2,3,6]`，命题分数为 `[0.2,0.8,0.5,0.4,0.9,0.1]`。`reduceat` 得到父消息分数 `[0.8,0.5,0.9]`，原消息排序为第三、第一、第二。若老师改问 native 分支，命题位置 4 经 `searchsorted(..., side="right")-1` 得父下标 2；但 native 的排名单位仍是命题，不能把它和父消息排名混为一谈。

**配对比较：净增与正确率差为什么必须基于同题？** 假设同一批 20 题中，实验方法独自答对 5 题、对照独自答对 3 题，净增为 2 题，准确率差为 `2/20=0.10`，即 10 个百分点。两边同对或同错也在 20 题分母内；精确 McNemar 只用 `5+3=8` 个不一致对。若仅看两个汇总正确数而不核对题目键，就无法确认这是否是一组合法的配对比较。

### 8.4 成员互问时，不只停在当前函数

每次选择一个关键函数，沿上下游各追一步。例如讲 `PropositionRetriever.retrieve` 时，先解释建库记录如何形成命题分段，再说明返回的 hit 如何进入 `PairedMemoryRetriever.raw_candidates`、导出的排名如何经 `load_rankings` 回到统一 QA。讲 `official_correct` 时，先解释 judge 文本如何被 `extract_final` 提取，再解释结果如何进入逐题记录、准确率和 Part 2 失败筛选。

对任何一处核心计算，都应能回答：输入是什么类型和形状；循环或切片处理哪些元素；空值、同分、超预算或异常走哪条分支；返回值怎样影响下一步；有哪些逐题文件可以证明该路径实际运行过。遇到源码未覆盖的情形，应明确说明实现边界，不能用注释推断代码不存在的能力。
