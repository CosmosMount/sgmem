# GroupMem：系统框架与接口

## 总体流程

```mermaid
flowchart LR
    M[公开历史消息] --> A[数据规范化]
    Q[公开问题与提问者 ID] --> R[检索]
    A --> B[BM25 / E5 / 结构化检索]
    A --> I[离线记忆索引]
    B --> R
    I --> R
    R --> S[原消息投影与排序]
    S --> C[十条原消息或单独的 token 预算]
    C --> QA[统一 Qwen QA]
    QA --> J[统一 judge]
    G[参考答案] --> J
    J --> O[逐题记录与指标]
```

在线检索直接在消息上排序；记忆方法先建索引，再导出排名，最后复用同一个 QA 入口。索引与检索不读取答案或事后支持标注。QA 接收公开问题和检索上下文，judge 才接收参考答案。

## 目录职责

```text
src/groupmem/
  data.py                 GroupMemBench 消息与题目读取
  text.py                 正文解码与词法分词
  methods/
    __init__.py           在线检索方法选择与实例化
    bm25/retriever.py      BM25
    dense/retriever.py     E5 Dense
    reply/retriever.py     有界回复扩展及父消息重排
    structured/           元数据解析、RRF 与结构化消融
    densex/               命题抽取、索引、建库入口
    raptor/               摘要树、建库入口、上游补丁
    lightmem/             分群记忆、sleep、上游补丁
    hipporag/             OpenIE、图检索适配
  memory/
    sources.py            公开消息与查询字段校验
    ranking.py            共用候选池、元数据配对、排名导出
    precomputed.py        预计算排名与原语料核对
    context.py            原生记忆和原文的 token 预算
  qa.py                   提示、模型客户端、判分及汇总
  runner.py               题目迭代、检查点和运行清单
  shards.py               固定划分、分片与严格合并
  analysis.py             失败分类及标注统计
  cli.py                  HTTP QA 与标注命令
```

各方法包含实际实现，不保留旧模块转发层。`scripts/run_local_baselines.py` 负责本地 Transformers QA；`prepare_memory_inputs.py` 和 `retrieve_memories.py` 分别导出公开输入与可供 QA 使用的排名。

## 数据契约

规范化消息包含 `id, content, speaker, group, role, timestamp, reply_to, phase_name, topic`；记忆输入额外包含 `domain`。未知元数据为 `null`。消息身份为 `(domain, id)`；题目身份为 `(domain, category, id)`。

基准适配器保持上游的群组、时间及 ID 排序。当前 GroupMemBench 协议使用每域提供的完整历史，dev/test 按题目划分并共享该历史；没有另外实现逐题时间窗口，因此不能据此声称支持任意流式基准的未来消息屏蔽。

在线方法接口：

```python
retriever.retrieve(question, top_k, asking_user_id=asker)
# [{"message": original_message, "score": float, ...trace}]
```

`asking_user_id` 是公开查询信息，不自动代表目标人物。原消息是唯一权威元数据来源。结构化检索还提供 `retrieve_with_trace`，记录查询解析、各候选列表与回复路径。

离线方法保留来源消息。排名目录包含完成清单和方法 JSONL；加载时核对题目、问题文本、提问者、来源 ID、原文和配置。原生记忆条件保留 `unit_id, text, source_ids`，使用独立上下文预算，不能混作十条原消息对照。

## 运行状态

每次新运行使用新的输出目录。`manifest.json` 保存配置、输入与代码身份；`attempts.jsonl` 保留逐题尝试；`predictions.jsonl` 和 `metrics.json` 保存最终输出。错误显式记录，不丢题。`--resume` 只接受同代码、同配置、同输入，不把旧布局的检查点直接用于新布局继续推理。

历史结果保持原始提交和路径身份。新的提交布局不改变历史结果的标签，也不冒充历史实验的执行源码。
