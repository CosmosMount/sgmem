# SGMem：系统框架与接口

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
src/sgmem/
  cli.py                  评测、建库、排名和诊断命令
  core/
    constants.py            冻结模型及预算默认值
    data.py                 GroupMemBench 消息、题目与路径约定
    embeddings.py           E5 编码及无损切分
    io.py                   工件读写、文件锁及来源校验
    llm.py                  本地模型客户端和服务响应校验
    prompts.py              原文格式与回答提示
    query.py                公开元数据解析与排名融合
    retrieval.py            原文、轨迹和原生记忆检索接口
    text.py                 正文解码、分词与查询格式
  methods/
    __init__.py           在线检索构建与离线索引加载
    bm25.py               BM25
    dense.py              E5 Dense
    reply.py              有界回复扩展及父消息重排
    structured.py         元数据召回与结构化消融
    densex/               命题抽取、索引、建库入口
    raptor/               项目内构建的递归摘要树
    lightmem/             分群记忆、sleep、上游补丁
    hipporag/             OpenIE、图检索适配
  memory/
    schema.py             公开消息、查询和原生记忆单元校验
    ranking.py            共用候选池、元数据配对、排名导出
    prepare.py            公开消息及问题输入导出
    export.py             加载索引并导出逐题排名
    precomputed.py        预计算排名与原语料核对
    context.py            原生记忆和原文的 token 预算
  eval/
    qa.py                 回答生成、判分及汇总
    runner.py             题目迭代、检查点和运行清单
    local.py              本地模型、多方法对照和资源记录
    shards.py             固定划分、分片与严格合并
    analysis.py           失败分类及标注统计
```

`sgmem prepare` 导出公开输入，`sgmem build <方法>` 建库，`sgmem retrieve` 导出逐题排名。`sgmem run-local` 执行本地 Transformers 对照，`sgmem merge` 合并完成的分片。原脚本和建库模块继续调用这些实现。

评测通过 `RunConfig` 接收配置。回答和判分各自返回 `CompletionResult`，包含文本、用量和结束原因。调用审计的题目身份随当次请求传入。RAPTOR 树算法位于 `tree.py`，HippoRAG 建库和缓存校验位于 `build.py`，LightMem 的 E5 编码可在未导入上游 worker 时独立加载。

## 数据契约

规范化消息包含 `id, content, speaker, group, role, timestamp, reply_to, phase_name, topic`；记忆输入额外包含 `domain`。未知元数据为 `null`。消息身份为 `(domain, id)`；题目身份为 `(domain, category, id)`。

基准适配器保持上游的群组、时间及 ID 排序。当前 GroupMemBench 协议使用每域提供的完整历史，dev/test 按题目划分并共享该历史；没有另外实现逐题时间窗口，因此不能据此声称支持任意流式基准的未来消息屏蔽。

在线方法接口：

```python
retriever.retrieve(question, top_k, asking_user_id=asker)
# [{"message": original_message, "score": float, ...trace}]
```

`asking_user_id` 是公开查询信息，不自动代表目标人物。原消息是唯一权威元数据来源。结构化检索还提供 `retrieve_with_trace`，记录查询解析、各候选列表与回复路径。

离线方法保留来源消息。排名目录包含完成清单和方法 JSONL；加载时核对题目、问题文本、提问者、来源 ID、原文和配置。原生记忆接口 `retrieve_native(query, top_k, asking_user_id=asker)` 返回 `unit_id, text, score, source_ids`。独立预算对照按顺序测量完整 QA 提示，在首个超限单元处截取证据。

## 运行状态

每次新运行使用新的输出目录。`manifest.json` 保存配置、输入与代码身份；`attempts.jsonl` 保留逐题尝试；`predictions.jsonl` 和 `metrics.json` 保存最终输出。错误显式记录，不丢题。`--resume` 只接受同代码、同配置、同输入，不把旧布局的检查点直接用于新布局继续推理。

历史结果保持原始提交和路径身份。新的提交布局不改变历史结果的标签，也不冒充历史实验的执行源码。
