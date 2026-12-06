# HippoRAG 2：实体、关系与图传播

建库入口为 `python -m sgmem.methods.hipporag.build`。检索器校验已完成索引的模型、语料和生产者身份。新索引的清单命名为 `groupmem-hipporag.json`。

## 框架

```mermaid
flowchart LR
    M[源消息] --> O[NER 与三元组抽取]
    O --> G[phrase / passage 图]
    Q[公开查询] --> T[query-to-triple]
    T --> F[recognition filter]
    F --> P[Personalized PageRank]
    G --> P
    P --> R[passage 排名与原消息回溯]
```

使用固定官方实现的 online OpenIE、关系/包含/同义边、recognition filter 和 PPR。相同正文可共享 passage，但保留该正文对应的所有源消息 ID，按原语料顺序展开。实体使用 E5 query 命名空间，passage 使用 passage 命名空间，查询使用 query 前缀。

## 图和公式

同义边由短语向量相似度及上游近邻规则建立，阈值为 \(\tau\)。对列随机转移矩阵 P、查询个性化重启分布 r，PPR 满足：

\[
\pi=(1-\alpha)r+\alpha P\pi,\qquad \alpha=0.5.
\]

r 由被识别关系涉及的短语与 passage 检索信号构成；具体归一化沿用固定上游。适配器设置 `linking_top_k=5`、`passage_node_weight=0.05`，不能把前者误写为最后给 QA 的 K。主图默认 \(\tau=0.80\)，阈值对照为 0.90。

## 算法与约束

1. 按规范化正文建立 passage 与原消息 ID 映射。
2. OpenIE 抽取实体和三元组。实体必须在当前正文出现；NER 最多 64 项，关系最多 32 项，去重后建图。
3. 查询匹配关系，经 recognition filter 将输出对回候选关系；空有效选择采用官方 Dense 回落。
4. 非空关系进入 PPR，获得 passage 排名；相同正文的原消息继承 passage 分数，稳定展开并取 K。
5. 保存候选关系、原始识别响应、最终关系、回落状态与来源轨迹。

只有三字段且非空的关系有效；三字段关系中出现空白字段时丢弃该条并记录原始响应，其余结构错误和截断使建库失败。查询识别输出格式错误或截断时显式报错。合法关系归一化后若不能精确命中候选，当前实现按字符串相似度映射到最近候选，并在 `remapped_triples` 中记录原文、对应候选和相似度。匹配下限为 0，因此可能接受较弱的对应；来源可追溯不代表这一步语义判断一定正确。

## 消融与缓存

- `hipporag2-dpr`：同一 passage 编码器与源消息映射，关闭图传播。
- `hipporag2-meta`：共用图检索原消息候选，在池内做元数据重排。
- `--synonym-threshold 0.90`：从已完成的低阈值图删除低相似度同义贡献，保留同边上的关系/包含贡献，复用 recognition 缓存；须先导出原阈值查询。文件中的方法名仍为 `hipporag2`，阈值在来源记录中区分，目录应分别命名。

索引身份包含适配代码、源语料、模型和抽取策略。任意身份变化都会拒绝复用；更换布局后不能静默修改旧清单绕过校验。上游精确同义近邻构造涉及全对相似度，图构建复杂度不能只用 PPR 的 \(O(T|E|)\) 描述。
