# Dense X：命题级索引

实现：`src/groupmem/methods/densex/index.py`；建库入口：`python -m groupmem.methods.densex.build`。

## 框架与组成

`单条消息 → 命题抽取 → 带父消息 ID 的命题列表 → E5 编码 → 查询相似度 → 按父消息聚合 → 原文 QA`。

支持 FLAN-T5、直接 Transformers Qwen 和本地 HTTP Qwen 三种提取后端；正式结果使用 Qwen3-8B。抽取器只读当前消息正文，不读取题目、参考答案或邻近消息。提示要求保留条件、否定、数量、时间、请求/建议状态和不确定性；无法消解的指代保持原样。

## 公式

设消息 \(m_i\) 抽取为 \(P_i=\{p_{i1},\dots,p_{in_i}\}\)。

\[
s(q,p_{ij})=\cos(E(\texttt{query: }+q),E(\texttt{passage: }+p_{ij})),
\quad S(q,m_i)=\max_j s(q,p_{ij}).
\]

先对所有命题打分，再对父消息取 max，最后选择唯一父消息；不能先取前 50 个命题再去重，那会改变候选池。返回记录包含 `winning_unit`，保留胜出命题和抽取状态。每次查询约 \(O(Pd+N\log N)\)，其中 P 为命题总数。

## 算法与异常

```text
逐消息抽取 JSON 字符串数组
校验非空命题、去重与父消息身份，保存原始输出
输入过长 / 输出截断 / JSON 错误 / 空提取：显式标记 fallback，使用原文单元
运行时故障：终止，保留完成记录，允许同配置恢复
编码全部命题并记录父消息连续区间
查询点积 → 区间 max → 稳定排序 → 原消息与胜出命题
```

`propositions.jsonl` 与 `manifest.json` 保留抽取记录和来源摘要。同一输出只允许一个写进程，恢复前检查输入、提取器、模型和配置身份。

## 对照

- `densex-meta`：共用该索引和前 50 条原消息，在池内做公开元数据重排。
- `densex-sentences`：按标点和缩写规则切句，复用相同父消息 max 聚合，不调用抽取模型。
- `densex-native`：直接给 QA 命题。
- `densex-raw-budget`：按同一命题排序回溯原消息、去重；与 native 共用 3,500-token 证据预算。

来源 ID 正确仅表示可追溯，不保证命题忠实。把请求改成事实、丢失否定或时间约束都会影响检索。论文与模型来源见 [依赖说明](../references.md)。
