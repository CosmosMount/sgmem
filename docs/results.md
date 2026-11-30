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

hybrid-meta 相对 hybrid 新增 35、退化 22，净增 13 题，精确 McNemar p=0.111；相对 BM25 少 1 题。HippoRAG 加元数据净增 1 题，p=1.00。结果支持部分条件下元数据有帮助，不支持整体超过最强 BM25 基线。Dense X 和 HippoRAG 来自先后冻结的比较，不是全部方法一次性盲选。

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

## 证据

- [基线指标](evidence/part12-full-20261105/metrics.json)与[逐题结果](evidence/part12-full-20261105/outcomes.jsonl)
- [结构化 dev](evidence/structured-qa-dev.json)、[冻结记录](evidence/structured-freeze.json)及[test 比较](evidence/structured-test-comparison.json)
- [记忆方法最终汇总](evidence/memory-final-20261128.json)及[Dense X 较早 test](evidence/memory-results-20261126.json)
- [失败标注](evidence/part12-full-20261105/failure-annotations.jsonl)与[正负案例](evidence/structured-test-cases.json)

这些是固定配置下的本地适配结果，不是论文原始模型配置的精确复现。方法和评测细节分别见 [方法索引](methods/README.md)与[评测说明](evaluation.md)。
