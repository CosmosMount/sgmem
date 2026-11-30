# 方法索引

所有主比较最终给 QA 十条原消息。`-meta` 表示元数据参与选择或排序，不只是附加到提示中。公式描述本仓库实现；上游模型替换与来源投影属于本地适配。

| 方法 | 组成 | 运行方法名 | 说明 |
|---|---|---|---|
| BM25 | 词法索引、稳定排序 | `bm25` | [算法](bm25.md) |
| E5 Dense | 消息向量、余弦相似度 | `dense` | [算法](dense.md) |
| 回复扩展 | BM25、同群回复图、有界替换 | `bm25-reply`, `bm25-reply-order` | [算法](reply.md) |
| 结构化融合 | 内容排名、公开元数据支路、RRF | `hybrid`, `hybrid-meta` 与六个词法消融 | [算法](structured.md) |
| Dense X | 命题抽取、E5、父消息聚合 | `densex`, `densex-meta`, `densex-sentences` | [算法](densex.md) |
| RAPTOR | UMAP/GMM、递归摘要、多层检索 | `raptor`, `raptor-meta`, `raptor-leaf` | [算法](raptor.md) |
| LightMem | 压缩、分段、STM/LTM、sleep | `lightmem`, `lightmem-meta`, `lightmem-pre` | [算法](lightmem.md) |
| HippoRAG 2 | 实体与关系、识别过滤、PPR | `hipporag2`, `hipporag2-meta`, `hipporag2-dpr` | [算法](hipporag.md) |

Dense X、RAPTOR、LightMem 另提供 `-native` 与 `-raw-budget`：使用同排序记忆单元，在 3,500-token 证据预算下比较原生内容与回溯原文。执行命令见 [部署](../deployment.md)。

## 四种离线方法共用的元数据重排

基础方法先返回至多 50 条唯一原消息。公开问题解析出群组、阶段、主题和明确目标人物；在同一个候选池中选出满足条件的子序列，保持其基础次序。基础与元数据列表按下式融合：

\[
s(m)=\frac{1}{60+r_{base}(m)}+
\mathbf{1}[m\in L_{meta}]\frac{1}{60+r_{meta}(m)}.
\]

没有有效匹配时保留基础排序和分数。有匹配时取融合后的前十条；同分依基础候选位置排序。基于阶段/主题的范围结合显式群组；显式人物优先于角色，不能由答案推断人物或群组。

这里是固定候选池内重排。`hybrid-meta` 则添加全库元数据召回支路，两者并不相同。公共实现位于 `src/groupmem/memory/ranking.py` 的 `PairedMemoryRetriever`。
