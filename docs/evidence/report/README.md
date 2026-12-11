# GroupMem 报告协作入口

这份报告在 **`codex/report-collaboration`** 分支，基于 GitHub `main` 的
`61b5c37ada7be50404649463efe94709533a022a` 创建。当前入口是 [report.pdf](report.pdf)，
LaTeX 主文件是 [main.tex](main.tex)。本次改动仅涉及本报告目录，没有重跑实验或修改项目代码。

报告按照用户提供的 [最新英文稿](manuscript.md) 和 [排版指令](reconstruction-guide.md)
迁入教师的 `neurips_2026_for_aiaa4051.sty`，使用 `[empty,final]`，保留全文、五张主表和两项声明占位。
四张图按新指令重新绘制为矢量 PDF；原 F1–F9 分类表完整移入 Appendix B，成为 Table 6。
附录另收录方法参数、32 个 dev 条件、8 个 test 条件的四域结果，以及六个案例全文。

**当前为可继续编辑的协作稿，尚不是可直接提交的最终稿。** 新版正文为 **9 页**，
References 在第 **10 页**，Appendix A/B/C 分别从第 **11/13/15 页**开始，共 **24 页**。
最新指令原先要求正文 8 页；实际编译仍为 9 页，用户随后明确确认“保留全文，先提交这版 9 页正文”。
因此本稿没有为了凑页数删句、修改教师样式、缩小正文 10pt 字号或改变页边距。
姓名、学号、作者分工和 AI 使用声明需要团队填写。
新版稿已经吸收前版成本漏项及 test 截断口径补正。本轮仅经用户授权，将 Table 5 的
“100-msg functional pipeline checks”改为“Shared pilots and cost checks”；其余正文与表格数据单元格保留新稿文字。
修改依据及需要团队注意的解释边界见 [交接核对事项](EDITORIAL_NOTES.md)。

## 从 GitHub 找到这份报告

- 分支：[codex/report-collaboration](https://github.com/CosmosMount/sgmem/tree/codex/report-collaboration)
- 文件夹：[docs/evidence/report](https://github.com/CosmosMount/sgmem/tree/codex/report-collaboration/docs/evidence/report)
- 直接预览：[report.pdf](https://github.com/CosmosMount/sgmem/blob/codex/report-collaboration/docs/evidence/report/report.pdf)

在 GitHub 左上角分支下拉框选择 `codex/report-collaboration`，然后进入 `docs/evidence/report/`。
本分支尚未合并到 `main` 或 `refactor-memory-pipelines`。

## 队友修改哪些文件

| 修改内容 | 文件 |
|---|---|
| 标题、作者、摘要、Sections 1–8、分工和 AI 声明 | [main.tex](main.tex)，正文已全部合入此文件 |
| 五张主表 | [tables/](tables/) 中的 `paths`、`test`、`paired`、`dev_ablation`、`cost` 五个 `.tex` 文件 |
| 附录 F1–F9 分类表（Table 6） | [tables/taxonomy.tex](tables/taxonomy.tex) |
| 方法参数、完整 dev/test 表、六个案例全文 | [appendices.tex](appendices.tex) |
| 十条参考文献 | [reference.bib](reference.bib) |
| 四张图的数据与排版 | [figure_data.json](figure_data.json)、[make_figures.py](make_figures.py) |
| 已生成的四张矢量图 | [fig/](fig/) |

`manuscript.md` 和 `reconstruction-guide.md` 是本轮收到的原稿与指令的逐字节存档，不是自动同步的编辑入口。
其指定的 8 页目标已被上述后续用户确认替代；其他排版要求继续遵守。
团队后续直接修改上表中的 `.tex`、`.bib` 文件；不要把原稿重新覆盖到已编辑的正文。
原有的 [case-demo.html](case-demo.html) 保留为独立的案例浏览工具，不参与 PDF 编译。

## 本地协作

首次检出远端分支（先提交或妥善保留你自己的未提交修改）：

```bash
git fetch origin
git switch --track origin/codex/report-collaboration
```

已经有同名本地分支时，用 `git switch codex/report-collaboration`，开始编辑前运行
`git pull --ff-only`。可按正文、表格、附录分文件分工，减少同时修改同一行。
完成一项后编译检查，再提交源文件、需要更新的图片和新 PDF：

```bash
git add docs/evidence/report
git commit -m "Revise GroupMem report discussion"
git pull --rebase
git push
```

若遇到冲突，应核对双方修改后解决；不要使用强制推送覆盖队友提交。

## 编译与重新画图

在本目录执行以下四步。使用 pdfLaTeX；需要完整的 TeX Live 或同等 LaTeX 发行版。
Windows 的既有环境可先运行 `conda activate latex`。

```bash
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report main.tex
bibtex report
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report main.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=report main.tex
```

输出是本目录的 `report.pdf`。辅助文件已由本目录 `.gitignore` 排除。
也可将本目录作为 Overleaf 项目，选择 `main.tex` 为主文件、pdfLaTeX 为编译器。
不需要 GPU、模型权重或重新运行 benchmark。

修改图片时，在安装 Matplotlib 的 Python 环境中运行 `python make_figures.py`，然后重新编译。
四张图从相邻的 `figure_data.json` 读取固定数值；该脚本不会从运行日志重新汇总统计。
更新实验数字时，需要先核对下方来源，再同步正文、表格和图数据。

## 证据与检查

- 基线和失败分类：[基线 metrics](../part12-full-20261105/metrics.json)、[failure-analysis](../part12-full-20261105/failure-analysis.json)。
- Hybrid 对照：[逐题比较](../structured-test-comparison.json)、[冻结 test](../structured-selected-test.json)。
- 记忆扩展：[阶段结果](../memory-results-20261126.json)、[最终验收](../memory-final-20261128.json)。
- 方法和运行入口：[方法索引](../../methods/README.md)、[结果汇总](../../results.md)、[运行与部署](../../deployment.md)。
- 本稿另使用了 2026-12-11 的 GroupMem 全量信息包：`full_metrics.json`、`cases_full_evidence.json`、`resource_accounting.json`。
  六个案例的所需原文已完整保存在本稿附录；信息包是核对来源，不是 LaTeX 编译依赖。

2026-12-11 检查：pdfLaTeX → BibTeX → pdfLaTeX → pdfLaTeX 通过；10 条参考文献解析成功；
无编译错误、未定义引用、缺字或 overfull 盒警告。24 页均已渲染检查，所有文字在页面内。
附录的 32 条 dev 记录、40 个 test 总体/领域单元格、70 个案例文本块与信息包交叉核对通过。
主表的 8 个 test 总体正确数与 48 个分题型准确率也通过逐项核验。
英文稿至 LaTeX 的脚本比对通过：摘要、Sections 1–8、两项声明、五张表的标题和全部数据单元格均与来源一致，
唯一文字差异是上文已批准的共享试跑说明。

| 图文件 | 尺寸（英寸） | 检查结果 |
|---|---|---|
| `fig1_failure_audit.pdf` | 5.5 × 1.90 | 分类计数、阶段占比和两个不同分母的回复可达性均核对；无遮挡 |
| `fig2_architecture.pdf` | 5.5 × 2.10 | 在线/离线卡片、来源投影、QA/Judge 及仅传入 Judge 的参考答案路径清楚 |
| `fig3_test_results.pdf` | 5.5 × 2.15 | 8 个准确率及正确数、6 类 gained/lost 与净增核对通过 |
| `fig4_efficiency.pdf` | 5.5 × 2.10 | 5 个不同成本口径均显式标注；互斥阶段之和为 102.70，dev-only 结果在图注中 |

四图无嵌入位图，文字可提取，字号 7.2–8.5 pt，无越界或重叠。

教师样式文件与提供的 ZIP 逐字节相同，SHA-256：
`d478e0a1f84ef627c524934fbc84c217a045b499a29add6cffba13fdf2e8fe4b`。
编译时会出现样式文件名与其内部 `ProvidesPackage{neurips_2026}` 名称不一致的提示；
这是原模板自带的提示，不影响编译，也没有为消除提示而改动教师样式。
最终日志另有 3 条 `Underfull hbox` 和 6 条 `Underfull vbox` 排版诊断，涉及长标识符断行及页内留白；
逐页检查没有内容溢出、截断或重叠。它们不是编译错误，不能据此声称“零警告”。
