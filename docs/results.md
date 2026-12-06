# 实验结果

主比较使用相同的 536 道 test、十条原消息及固定 Qwen3-8B/E5-small-v2。基线全量 715 题结果不能直接与本表混比。

| 方法 | 正确 / 536 | 准确率 |
|---|---:|---:|
| BM25 | 178 | 33.21% |
| Dense | 146 | 27.24% |
| hybrid | 164 | 30.60% |
| hybrid-meta | 177 | 33.02% |
| Dense X | 156 | 29.10% |
| Dense X + 元数据 | 167 | 31.16% |
| HippoRAG 2，0.90 | 166 | 30.97% |
| HippoRAG 2，0.90 + 元数据 | 167 | 31.16% |

hybrid-meta 比内容对照 hybrid 多答对 13 题，比 BM25 少 1 题。Dense X 和 HippoRAG 来自先后冻结的比较。

## 完整开发集

以下分母均为 179。RAPTOR、LightMem 未进行完整 test，因此没有 test 准确率。

| 方法 | 基础 | 元数据 | 机制消融 |
|---|---:|---:|---:|
| BM25 / Dense | 56 / 58 | — | — |
| 回复 / 次序重排 | 56 / 57 | — | — |
| hybrid | 62 | 65 | — |
| Dense X | 52 | 55 | 简单分句 54 |
| RAPTOR | 48 | 54 | 仅叶子 56 |
| LightMem | 35 | 43 | sleep 前 46 |
| HippoRAG 2，0.80 | 49 | 58 | passage Dense 58 |
| HippoRAG 2，0.90 | 57 | 59 | 同一抽取与向量 |

结构化词法变体：fields=55、scope=62、person=64、time=62、scope-reply=62、focus=63。范围与明确人物有帮助，继续叠加时间或回复规则未得到同样收益。

## 独立 token 预算对照

| 方法 | 原生记忆 / 179 | 同排序回溯原文 / 179 |
|---|---:|---:|
| Dense X | 36 | 54 |
| RAPTOR | 43 | 44 |
| LightMem | 27 | 43 |

这里是 3,500-token 证据预算，与上面的 K=10 不是同一协议。结果说明命题化、摘要和 sleep 后的来源 ID 可追溯，并不保证保留回答所需信息。LightMem 多跳正确数从 sleep 前 12/45 降至 3/45，是需要解释的退化。

## 选型与配对证据

结构化方法按 dev 正确数排序，同分时依次比较有来源支持的修复数、实测成本和预定方法顺序。hybrid 是内容对照，dev 为 62/179。hybrid-meta 在 2026-11-21 冻结。

| 候选方法 | dev 正确 / 179 | 有来源支持的修复 | QA GPU-hours |
| --- | --- | --- | --- |
| hybrid-meta | 65 | 4 | 0.5748 |
| bm25-person | 64 | 2 | 0.4605 |
| bm25-focus | 63 | 2 | 0.8818 |
| bm25-scope | 62 | 1 | 0.4575 |
| bm25-time | 62 | 2 | 0.4390 |
| bm25-scope-reply | 62 | 1 | 0.8816 |
| bm25-reply-order | 57 | 1 | 0.4376 |
| bm25-reply | 56 | 0 | 0.4303 |
| bm25-fields | 55 | 2 | 0.4607 |

| 正式 test 配对 | 题数 | 新增正确 | 丢失正确 | 净增 | 百分点变化 | McNemar p |
| --- | --- | --- | --- | --- | --- | --- |
| hybrid-meta vs hybrid | 536 | 35 | 22 | +13 | +2.43 | 0.111 |
| Dense X + 元数据 vs Dense X | 536 | 23 | 12 | +11 | +2.05 | 0.0895 |
| HippoRAG 2 0.90 + 元数据 vs 基础 | 536 | 12 | 11 | +1 | +0.19 | 1 |

hybrid-meta 相对 hybrid 的 test 分组得失如下。每题只在一种题型和一个领域计数。

| 维度 | 分组 | 题数 | 新增正确 | 丢失正确 | 净增 |
| --- | --- | --- | --- | --- | --- |
| 题型 | multi_hop | 137 | 10 | 8 | +2 |
| 题型 | knowledge_update | 80 | 3 | 2 | +1 |
| 题型 | temporal | 122 | 3 | 1 | +2 |
| 题型 | user_implicit | 36 | 5 | 6 | -1 |
| 题型 | term_ambiguity | 79 | 10 | 4 | +6 |
| 题型 | abstention | 82 | 4 | 1 | +3 |
| 领域 | Finance | 161 | 13 | 6 | +7 |
| 领域 | Technology | 160 | 9 | 10 | -1 |
| 领域 | Healthcare | 97 | 2 | 3 | -1 |
| 领域 | Manufacturing | 118 | 11 | 3 | +8 |

正负案例的原问题、参考答案、模型回答及来源见 [案例回放](evidence/report/case-demo.html)。基线分组和失败样本见 [基线与失败分析](evidence/baselines/README.md)。冻结时间、代码和原始证据定位见 [运行记录](evidence/runs.md)。建库、评测与续跑的用量见 [各 pipeline 的 GPU 账目](evidence/runs.md#各-pipeline-的-gpu-记录)。

| 比较 | 案例题目 | 来源消息 | 基础结果 | 改动后结果 |
| --- | --- | --- | --- | --- |
| HippoRAG 0.90 元数据重排 | `Manufacturing/multi_hop_37` | `Msg_22948` | Incorrect | 来源在第 2 位，回答命中 supplier sample sign-off，Correct |
| HippoRAG 0.90 元数据重排 | `Technology/multi_hop_24` | `Msg_27529` | 来源第 2 位，Correct | 来源升到第 1 位，两个答案均包含参考要点，判分因补充信息改为 Incorrect |
| LightMem sleep（dev） | `Technology/multi_hop_30` | `Msg_21540` | 来源第 10 位，Correct | 来源掉出前 50，回答缺少离线重试截止与过期重放拒绝，Incorrect |
