# 课程报告

- [报告 PDF](report.pdf) · [LaTeX 源文](main.tex) · [参考文献](references.bib)
- [代表性案例回放](case-demo.html)
- [结果汇总](../../results.md) · [方法索引](../../methods/README.md) · [实验记录](../runs.md)

Topic 12 选题说明要求报告约 6 页，未明确参考文献和附录是否计入。当前 PDF 共 10 页。第 1–6 页为正文和分工，第 7 页为参考文献，第 8–10 页为附录。正文包含研究问题、方法、对照、失败案例与算力核算。附录 A 讨论词法、稠密、回复和结构化检索，附录 B 拆解四种记忆索引与阅读对照，附录 C 汇总八种测试方法和开发集证据命中。

第 5 节的三组配对均使用同一批 536 道题，按每题正确性变化（+1、0、−1）计算均值和近似 95% 置信区间。区间假设题目独立，未校正多重比较，也未覆盖随机种子变化。分组结果仅用于解释总分。

### 复核正文和附录

使用[历史归档](../README.md#历史归档)中的 `61b5c37:docs/evidence/`。所有逐题连接均使用 `(domain, category, question_id)`，划分见 [split.json](../baselines/split.json)。

- 测试集用 `structured-test-comparison.json` 的 `changed_context`、`same_answer` 和 `outcome` 统计有序上下文、回答文本和判分变化。与 `structured-selected-test.json` 对齐后可复核 BM25 与 Hybrid-meta 的 113 个判分分歧，以及 BM25 和 Dense 均答错的 307 题。上下文变化包含顺序变化。
- 开发集连接 `structured-retrieval-dev.json` 和 `structured-qa-dev.json`。按 `query_plan` 的名称、人物或角色匹配分组。用 Hybrid-meta 前十条 ID 减去 Hybrid 两张候选表的并集，差集非空才算引入池外消息。
- 将 `part12-full-20261105/metadata-diagnostics.json` 的 28 条失败记录按题合并为 18 题。前十条命中任一复核目标即计一次。测试集的 `structured-test-cases.json` 仅提供选例，无法据此估计全量证据召回率或归因比例。

- 回复扩展查 `ordered-reply-dev.json` 的 15 条 BM25 失败子集及 `bounded-reply-qa-dev.json`、`ordered-reply-qa-dev.json` 的 179 题配对。其他开发集检索对照见 `structured-qa-dev.json` 的 `pairwise`。
- 记忆方法查 `memory-final-20261128.json` 的 `dev.paired`、`dev.small_source_diagnostic` 和 `frozen_test`。附录 B 的阅读对照按原生单元到原文的方向展示，得失与归档反向。Dense X 与 RAPTOR 的开发集分题型计数在 `memory-dev-20261125.json`，Dense X 测试集和跨方法对照在 `memory-results-20261126.json`。

### 算力与评测工作量

本报告只列出 NVIDIA A800 同范围运行的算力信息。团队提供的总量约为 55 GPU-h，覆盖建库、开发和测试。这次运行已超过 Topic 12 的 `< 50 GPU-hours`。没有该次运行的逐阶段计时，不能按方法分配耗时或据此比较速度。

[工作量明细](evaluation-workload.csv) 汇总用于准确率统计的逐题记录，保留 32 个开发集配置和 8 个测试集配置。每个配置、每道题计入最终有效的回答与判分各一次。Token 数反映模型处理的文本量，不能换算为各方法的 A800 运行时间。

- 表 4 和附录 A 散点图的横轴采用每题平均输出量。将 `answer_output_tokens` 与 `judge_output_tokens` 相加，再除以 `questions`。纵轴为 `100 × correct / questions`。
- 表 8 选取 `split=test` 的八行。输入量为回答提示词与判分提示词之和。`answer_length_stops` 记录因达到长度上限而结束的回答，仍纳入准确率统计。
- 表 9 按 `split` 和 `context` 分组求和，同一配置在两个划分上各计一次。共计 10,016 条评测记录，排除重试和离线建库调用。所有计数均可从逐题记录的 `answer_usage`、`judge_usage` 和对应的 `finish_reason` 字段复核。

### 图表

| 位置 | 内容 | 可修改的源文件 |
| --- | --- | --- |
| 图 1、图 2 | 两条消息的排名、检索路径，逐题变化和题型得失 | [绘图脚本](figures/render_figures.py) 中的 `architecture` 和 `paired_changes` |
| 图 3、图 4 | 索引对照、3,500-token 阅读对照与四条记忆管线 | 同一脚本中的 `memory_comparisons` 和 `memory_routes` |
| 表 3、表 10 | 失败阶段、准确率与每题输出量 | [标签表](figures/failure-taxonomy.tex) 与绘图脚本中的 `error_stages`、`quality_workload` |
| 表 5、表 12 | 配对差值与近似 95% 置信区间、各题型正确数和准确率 | [results.tex](results.tex) 中的 `OverallTestRows`、`interval` 和 `TestCounts` |

表 12 按列取最小值和最大值，将其间的正确数线性映射到 2%–25% 的蓝色浓度。并列第一全部加粗。图中数值是固定实验快照。改动结果时需要同步核对正文、表格、绘图脚本和 PDF。

### 编译

教师提供的 [NeurIPS 课程样式](neurips_2026_for_aiaa4051.sty) 来自 [远端报告分支 `add1994`](https://github.com/CosmosMount/sgmem/tree/add1994725c866e7afa2d69b9238ce81aa0b0133/docs/evidence/report)，使用 `[empty,final]`。

表格用 LaTeX、booktabs 和 TikZ 排版。六张图均为矢量 PDF，使用 Helvetica 和 Helvetica Bold 对应的 Nimbus Sans 字库。修改图时安装 PyMuPDF 1.24.4 或更高版本，在本目录运行 `python figures/render_figures.py` 后重新编译。直接编译 PDF 无需 Python。[失败分析单页](figures/failure-taxonomy.pdf)和[算力与工作量单页](figures/compute-cost.pdf)仅供单独阅读，论文不会从这两个导出文件读取数字。

可在 Overleaf 用 pdfLaTeX 编译，入口为 `main.tex`。本地在此目录运行以下命令可直接生成 `report.pdf`。

```sh
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report main.tex
bibtex report
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report main.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report main.tex
```
