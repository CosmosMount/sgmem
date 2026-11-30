# E5 Dense

实现：`src/groupmem/methods/dense/retriever.py`，类 `DenseRetriever`。

## 组成与公式

使用 Sentence Transformers 加载 E5。当前对照为 E5-small-v2，384 维。正文与查询使用不同前缀：

\[
v_m=\operatorname{normalize}(E(\texttt{passage: }+m)),\quad
v_q=\operatorname{normalize}(E(\texttt{query: }+q)),\quad s(q,m)=v_m^Tv_q.
\]

E5 已归一化，因此点积就是余弦相似度。公开 asker ID 按基线协议置于查询正文前。群组、角色等不参与本方法的向量编码。

## 算法

```text
建库：按消息顺序批量编码正文 → float32 归一化向量矩阵 V
查询：编码公开查询 → V @ query_vector
      稳定降序 argsort → 前 K 条原消息
```

K 和 batch size 必须为正。向量编码使用模型的最大序列长度；本方法没有额外的长文本无损切块步骤，不使用 LightMem 的长事实切块规则。

运行方法名为 `dense`。索引存储约 \(O(Nd)\)，每次相似度计算 \(O(Nd)\)，完整排序 \(O(N\log N)\)，另计查询编码。这里采用精确全库向量排序，没有引入近似近邻索引。
