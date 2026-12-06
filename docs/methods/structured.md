# 元数据与混合检索

实现位于 `src/sgmem/core/query.py` 和 `src/sgmem/methods/structured.py`。主方案是 `hybrid-meta`。

## 框架与公式

```mermaid
flowchart LR
    Q[公开查询] --> B[BM25 前 50]
    Q --> D[E5 前 50]
    Q --> P[解析范围及目标人物]
    P --> S[范围内正文 BM25 前 50]
    B --> F[等权 RRF]
    D --> F
    S --> F
    F --> K[前十条原消息]
```

\[
s_{RRF}(m)=\sum_{L:m\in L}\frac{1}{60+rank_L(m)}.
\]

rank 从 1 开始；不在某列表中的消息不获得该支路分数。同分按原语料顺序。每支路深度 \(\max(50,K)\)，主比较 K=10。融合阶段约 \(O(Ld+C\log C)\)，不含全库 BM25 与 E5 计算。

## 公开查询解析

目录只由可见消息的 `group, phase_name, topic` 建立。名称匹配规范化大小写和标点，重叠时优先完整长名称，但保留明确并列的名称。内容支路保留完整问题；范围支路去除已识别名称，以剩余正文重新做词法排序。

显式 `does/did/has/had/is/was/should + 人物或角色` 识别目标主体；个人状态谓词中的 `I/my` 才可关联 asker。背景从句、接收者以及仅存在的 asker ID 不构成目标人物。人物 ID 优先于角色。

范围优先使用阶段或主题，只有群组线索时使用群组。一个显式群组约束范围；多个群组使用群组并集。若范围和人物各有匹配，则取交集；否则使用已有有效条件。范围候选必须具有正的剩余正文分数。

## 方法组成

| 方法 | 排名支路或变化 |
|---|---|
| `bm25-fields` | 把 role/group/phase/topic 拼到索引正文，不拼 speaker；直接取此排名 |
| `bm25-scope` | 全文 BM25 + 范围内正文 BM25 |
| `bm25-person` | scope 支路再加入明确目标人物/角色 |
| `bm25-time` | person + 条件性的时间排名支路 |
| `hybrid` | 全文 BM25 + E5 |
| `hybrid-meta` | 全文 BM25 + E5 + 范围/人物正文支路 |
| `bm25-scope-reply` | scope 融合后再做有界回复替换 |
| `bm25-focus` | scope + 去除明确背景从句后的主问句范围召回 |

时间支路仅在 `current/updated/latest/most recent/still need` 触发时工作；候选还须具备时间戳，且正文分数至少为范围最高分的一半。随后按时间降序排列，并参与 RRF，不直接覆盖全部内容排名。

focus 在匹配范围且出现 `when incorporating/in light of/given that` 背景结构时增加主问句支路。scope-reply 的返回分数仍是扩展前 RRF 分数，新回复可能为零，应结合 `reply_path` 解读。

## 算法

```text
生成内容 BM25 列表
如为 hybrid 家族，生成 Dense 列表
若为纯 hybrid，直接融合
否则解析公开范围和目标，生成正分范围列表
按方法加入时间、主问句或回复处理
等权 RRF，稳定排序，保留 K 条原文及候选轨迹
```

这是规则化查询解析，不能覆盖所有自然语言指代。最终 K 一致，但内部候选数量不同；hybrid-meta 测量的是新增元数据召回支路的整体作用，不是固定池内纯重排。
