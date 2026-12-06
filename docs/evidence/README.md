# 实验证据

| 评测要点 | 分支内证据 |
| --- | --- |
| 基线质量及分母 | [基线成绩](baselines/README.md#基线成绩)，含全量、dev/test 和四域六题型 |
| 失败分析与案例 | [基线失败诊断](baselines/README.md#失败诊断)、[改进及退化案例回放](report/case-demo.html) |
| 对照、消融与冻结结果 | [实验结果](../results.md)，含选型依据、配对得失及独立 token 预算对照 |
| 运行身份、资源及复现定位 | [关键运行记录](runs.md)和[各 pipeline 的 GPU 账目](runs.md#各-pipeline-的-gpu-记录) |
| 固定评测输入 | [题目划分](baselines/split.json)，供脚本读取 |
| 最终报告 | [报告及源码](report/README.md) |

## 历史归档

完整的已归档结果、诊断和运行收据保存在 Git 提交 `61b5c37ada7be50404649463efe94709533a022a` 下原有的 `docs/evidence/` 路径。需要逐题核查时，可直接读取原始记录：

```bash
git ls-tree -r --name-only 61b5c37ada7be50404649463efe94709533a022a docs/evidence
git show 61b5c37ada7be50404649463efe94709533a022a:docs/evidence/part12-full-20261105/outcomes.jsonl
```

服务器上的完整推理记录、原始归档和账本路径见 [关键运行记录](runs.md#原始证据定位)。

同一提交的 `docs/requirements/` 包含评分细则 `AIAA4051_Project_Evaluation (1).pdf` 与 Topic 12 选题要求 `AIAA4051_26Fall_Final_Research_Projects (1).pdf`。
