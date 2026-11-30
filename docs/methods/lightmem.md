# LightMem：分群记忆与离线整合

实现及命令：`src/groupmem/methods/lightmem/index.py`，`python -m groupmem.methods.lightmem.index`；同目录 `upstream.patch` 修补固定上游。

## 框架与组成

`按群组和时间排列消息 → LLMLingua-2 压缩 → 注意力/相邻轮次相似度分段 → 512-token STM → flat 事实抽取 → LTM → sleep 更新 → E5 检索 → 原消息回溯`。

每个 `(domain, group)` 使用独立缓冲和 LTM。压缩率为 0.6，sleep 相似度阈值默认 0.9。真实说话者采用 user 加空 assistant 的轮次表示，源消息 ID 与原始元数据独立保留。检索阶段合并同域所有群组，不用答案选择正确群组。

## 更新与公式

sleep 候选必须来自同群严格较新的事实，候选相似度满足阈值，每个目标最多十条，按相似度、来源时间和 ID 确定顺序。相同时刻不建立更新关系。

\[
\mathcal C(x)=\operatorname{Top10}\{y:g_y=g_x,\ t_y>t_x,
\cos(v_x,v_y)\geq0.9\}.
\]

本地 Qwen 策略先选择一条依据并判断关系：矛盾时删除目标，重复或无关时忽略，补充时只用目标和入选证据改写。有效更新保留两者来源并重新计算向量；改写恰好达到 1,024 字符边界时保留原目标并显式记录拒绝。空白、超限、结构错误及未完成生成不是成功更新。

事实查询分数是 E5 余弦相似度。超长事实按 tokenizer 的字符偏移连续切片，各片不超过 512 tokens；每片独立加 passage 前缀，按片段正文 token 数做归一化加权平均：

\[
v_x=\operatorname{normalize}\left(\frac{\sum_j n_jv_{x_j}}{\sum_j n_j}\right).
\]

切片可重建原事实。查询和轮次编码超长时显式报错，不使用此聚合规则。

## 算法与保存

```text
对每个群组按源时间和 ID 输入真实轮次
完成分段、STM 抽取并清空尾部缓冲
保存 sleep 前完整状态
构造严格时间有向候选，执行有界 sleep
重新嵌入更新事实，核验来源和有效文本
原子保存 pre/post 快照、向量和更新记录
查询全部群组事实，按分数回溯并去重原消息
```

每组保存独立 NPZ，输出目录只允许一个建库进程。`--resume` 复用完成组及完整抽取检查点，不接着使用失败的半轮更新。`lightmem-pre` 读取 sleep 前快照；`lightmem-meta` 在 post 的相同原消息候选池内重排。

服务必须支持 JSON 对象、JSON schema、非 thinking、seed 和用量字段。生成到长度上限时最多一次有界重试；其他错误显式失败。该更新策略和来源投影是本地适配，不是论文原始模型配置的精确复现。sleep 可能合并不同事件或遗漏条件，来源可追溯并不能消除这些风险。
