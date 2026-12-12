# 课程报告

- [报告 PDF](report.pdf) · [LaTeX 源文](main.tex) · [参考文献](references.bib)
- [代表性案例回放](case-demo.html)
- [结果汇总](../../results.md) · [方法索引](../../methods/README.md) · [运行与 GPU 账本](../runs.md)

第 5 节分别比较加入元数据前后的配对结果，以及 Hybrid-meta 与 BM25 在不同题型上的正确数。三组配对均使用同一批 536 道题，按每题正确性变化（+1、0、−1）计算均值和近似 95% 置信区间。区间假设题目独立，未校正多重比较，也未覆盖随机种子变化。分组结果仅用于解释总分。

### 复核第 5 节的逐题分析

使用[历史归档](../README.md#历史归档)中的 `61b5c37:docs/evidence/`。所有逐题连接均使用 `(domain, category, question_id)`，划分见 [split.json](../baselines/split.json)。

- 测试集用 `structured-test-comparison.json` 的 `changed_context`、`same_answer` 和 `outcome` 统计有序上下文、回答文本和判分变化。与 `structured-selected-test.json` 对齐后可复核 BM25 与 Hybrid-meta 的 113 个分歧，以及 BM25 和 Dense 均答错的 307 题。上下文变化包含顺序变化。
- 开发集连接 `structured-retrieval-dev.json` 和 `structured-qa-dev.json`。按 `query_plan` 的名称、人物或角色匹配分组。用 Hybrid-meta 前十条 ID 减去 Hybrid 两张候选表的并集，差集非空才算引入池外消息。
- 将 `part12-full-20261105/metadata-diagnostics.json` 的 28 条失败记录按题合并为 18 题。前十条命中任一复核目标即计一次。测试集的 `structured-test-cases.json` 仅提供选例，无法据此估计全量证据召回率或归因比例。

### 编译

教师提供的 [NeurIPS 课程样式](neurips_2026_for_aiaa4051.sty) 来自 [远端报告分支 `add1994`](https://github.com/CosmosMount/sgmem/tree/add1994725c866e7afa2d69b9238ce81aa0b0133/docs/evidence/report)，使用 `[empty,final]`。

失败分类与计算开销使用原生 LaTeX 表格。测试配对图由正文直接引入 [TikZ 源文件](figures/test-results.tex)，使用模板的默认字体。框架图使用 [原生 LaTeX picture 源文件](figures/retrieval-architecture.tex)。可单独查看 [成本表 PDF](figures/compute-cost.pdf)。

可在 Overleaf 用 pdfLaTeX 编译，入口为 `main.tex`。本地在此目录运行以下命令可直接生成 `report.pdf`。

```sh
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report main.tex
bibtex report
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report main.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report main.tex
```
