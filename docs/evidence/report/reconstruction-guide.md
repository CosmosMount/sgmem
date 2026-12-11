请基于已提供的教师原版 NeurIPS 模板（`\usepackage[empty,final]{neurips_2026_for_aiaa4051}`）和项目仓库证据，将当前 10 页正文版 `report.pdf` 升级重构为**严格控制在 8 页正文以内（Pages 1–8 正文 + Author/AI 占位符，Page 9 起放 References，之后接 Appendix A/B/C）**的最终高质量版本。

### 一、正文与表格规则（严格执行，不得自行扩写或删改文笔）
1. **逐字采用我提供的重写正文与 5 张主表（Table 1–5）**：
   - 正文（Abstract、Sections 1–8、Author Contributions & AI Usage Disclosure 占位符）请严格按照我附上的定稿英文版本填入 `main.tex`，**不要自行改写、润色、拉长或重新把段落拆回多行编号列表**。
   - **已采纳你的两处核验补正**：Table 5 已补齐 `Shared memory pilots`（`1.38 GPU-h`）使家族列严格闭合 `102.70 GPU-h`；Section 7 截断统计已全部统一到 `test (n=536)` 口径（BM25 4, E5 6, Hybrid 6, Hybrid-meta 5, Dense X 8, Dense X+meta 6, HippoRAG 2 6, HippoRAG 2+meta 9; judge 0）。
   - **原 Table 1 移入 Appendix B**：将原正文里的 F1–F9 完整分类表（含 `Any-Label Count` 列）作为 Appendix B 的第一张表保留，确保零信息丢失；正文只保留这 5 张紧凑 `booktabs` 表（字号 `\footnotesize`，行距 `\renewcommand{\arraystretch}{1.08}`，列宽适配 5.5 英寸单栏，严禁 `Overfull \hbox`）。
   - **作者栏横向并排**：在 `\author{...}` 中用 `\And` 将三位成员占位符横向排成一行，减少标题区垂直占位。
   - **保留现有 References 与 Appendix A/B/C**（仅更新附录交叉引用编号，确保与正文 Table 1–5、Figure 1–4 完全对齐）。

### 二、参考 `CV_Project_Report.pdf` 全面重绘 4 张矢量 PDF 图（核心视觉升级）
请彻底废弃当前粗糙的 4 张图，用 Python (`matplotlib` + 矢量 patch / 精确坐标排版) 重新生成 4 张达到 CVPR/NeurIPS 顶会水准的矢量 PDF 图，**严格对齐 `CV_Project_Report.pdf` 的视觉规范**：

- **统一视觉规范（强制遵守）**：
  - **画布宽度**：严格匹配 NeurIPS 单栏正文宽 **5.5 inches**（图高严格控制在 **1.85–2.15 inches** 之间，绝不浪费纵向空间）。
  - **统一配色（与 CV 报告同色系）**：
    - 主高亮 / 元数据方案：`#0B6FA4`（深海蓝，Deep Cerulean）
    - 增益 / 辅助高亮：`#1B9E77`（翡翠绿，Teal/Mint）
    - 警示 / 次级突出 / 离线建库：`#D96B27`（暖陶橙，Burnt Orange）
    - 损失 / 退化 / 超限线：`#B91C1C`（暗绯红，Crimson）
    - 基线 / 中性对照：`#64748B`（石板灰，Slate）与 `#CBD5E1`（浅灰）
    - 主文字：`#1E293B`；次文字：`#475569`；柔和卡片底色：`#F4F8FB`（淡蓝底）、`#FDF6F0`（淡橙底）、`#F8FAFC`（淡灰底）。
  - **排版微调**：全局使用无衬线字体（`DejaVu Sans` 或 `Helvetica`），主标题 `8.5pt` Bold，子图标题 `(a) ...` `8.5pt` Bold 左对齐，坐标轴/数值标签 `7.2–7.8pt`，图例 `7.2pt`（**严禁字号大于 9pt**）。去掉 top/right 边框，剩余轴线 `0.75pt` `#475569`，极淡水平/垂直网格 `0.5pt` `#E2E8F0`（`zorder=0`）。`dpi=300` 矢量输出 PDF，检查**零文字遮挡、零越界、零重叠**。

- **逐图设计规格**：
  1. **`fig1_failure_audit.pdf`（5.5 × 1.90 in，放 Section 3）**：
     - 双面板 `(a)`（左 58%）与 `(b)`（右 42%），取代原 Fig 1 和原 Table 1。
     - `(a) Primary Failure Taxonomy (n=38)`：水平条形图，按类分组排序：F5 Temporal (5)、F2 Group (3)、F4 Reply (3)、F3 Opinion (2)、F1 Speaker (1)、F6 Cross-part. (0) 全部用 `#0B6FA4`，左侧用细括弧标 `Structural F1–F6: 14/38 (36.8%)`；F7 Other Retrieval (9) 用 `#64748B`；F8 QA Reading/Reasoning (11) 用 `#D96B27`；F9 Judge Dispute (4) 用 `#CBD5E1`。每根条右侧标精确整数与百分比（如 `5 (13.2%)`）。
     - `(b) Failure Stages & Reply Ceiling`：上半部画一条精致的 100% 横向堆叠条显示 4 阶段占比（Retrieval 14 / 36.8% `#0B6FA4`、QA 12 / 31.6% `#D96B27`、Mixed 8 / 21.1% `#64748B`、Eval 4 / 10.5% `#CBD5E1`），直接在色块内或正上方标注；下半部画紧凑 3 步漏斗/水平条展示 28 条正向目标与 15 条 BM25 目标的 2-hop 可达性衰减（`28 audited: Top-10 6 → 2-hop 10`；`15 BM25: Top-10 4 → Bounded 5 → QA Δ +0`），直观呈现“为何从回复图转向结构元数据”。
  2. **`fig2_architecture.pdf`（5.5 × 2.10 in，放 Section 4，重点仿照 `CV_Project_Report.pdf` Fig 1b 质感）**：
     - 三列清晰架构流（左 Input 20% → 中 Interchangeable Paths 52% → 右 Shared Contract 28%），使用圆角卡片（`FancyBboxPatch`）、顶部小胶囊徽章（如深灰底白字 `30k MSGS/DOMAIN`、深蓝底白字 `POOL-EXPANDING`、暖橙底白字 `FIXED-POOL RERANK`、深绿底白字 `SHARED CONTRACT`）。
     - 左列两个紧凑白底细边卡片：`Domain Corpus`（normalized 9 fields）与 `Public Query`（`question` + optional `asking_user_id`）。
     - 中列上下两大块：
       - 上块（淡蓝底 `#F4F8FB`，`#0B6FA4` 描边）：**Online Paths**，横向展示 `BM25`、`E5-Dense`、`Bounded Reply` 与高亮子框 `Hybrid-meta (3-List RRF, k=60, union ≤150)`。
       - 下块（淡橙底 `#FDF6F0`，`#D96B27` 描边）：**Offline Memory Families**，2×2 精致小卡片（`Dense X` Propositions、`RAPTOR` Summary Tree、`LightMem` Sleep LTM、`HippoRAG 2` PPR Graph），每张卡左侧带一个极简矢量小图标（条纹/树节点/月牙/小网络），底部汇聚到一行高亮条 `Source Projection (Top-50) → Fixed-Pool Meta RRF`。
     - 右列（淡绿/青底 `#F0FAF7`，`#1B9E77` 描边）：`Top-10 Unique Source Messages`（带 `[user / channel / phase / ts]` 标头）→ `Qwen3-8B Answer (512 tok)` → `Qwen3-8B Judge (256 tok)`，右侧外部用虚线箭头引入红色/灰色小标签 `Gold Answer (judge only)`。所有连线正交利落，留白充足，绝不拥挤。
  3. **`fig3_test_results.pdf`（5.5 × 2.15 in，放 Section 5）**：
     - 双面板 `(a)`（左 53%）与 `(b)`（右 47%）。
     - `(a) Held-Out Test Accuracy (n=536)`：8 个冻结配置按准确率降序水平条形图。元数据变体用 `#0B6FA4`（Hybrid-meta 33.02%, Dense X+meta 31.16%, HippoRAG 2+meta 31.16%），最强基线 BM25 (33.21%) 用深石板灰 `#334155` 并加极淡竖直虚线标出 33.21% 基准线，其余基线用 `#94A3B8`。柱内或右侧精准标注 `33.21% (178)`，x 轴 0–42%。
     - `(b) Hybrid-meta vs. Hybrid Flips`：按净增降序排列 6 类题型双向发散条形图（左侧 Lost 用 `#B91C1C`，右侧 Gained 用 `#1B9E77`，中心 0 轴细黑线），最右侧对齐单列 `Net Δ`（`+6, +3, +2, +2, +1, −1`，正值蓝色加粗、负值红色加粗），底部用极简一行图例说明 `Losses (−22) | Gains (+35) | Net +13 (p=0.111)`。
  4. **`fig4_efficiency.pdf`（5.5 × 2.10 in，放 Section 7，彻底解决旧图文字碰撞与错位）**：
     - 双面板 `(a)`（左 52%）与 `(b)`（右 48%）。
     - `(a) Quality vs. Recorded Compute`：横轴对数刻度 `Recorded GPU-hours`（1.2–60），纵轴 `Held-out Test Accuracy (%)`（25–36%）。用极淡背景色带区分左侧 `Online paths`（`#F4F8FB`）与右侧 `Offline LLM builders`（`#FDF6F0`），区域标签放在顶部极浅位置。绘制 5 个 test 点：BM25 `(1.66, 33.21)`、E5 Dense `(1.93, 27.24)`、Hybrid-meta `(2.20, 33.02)`、Dense X+meta `(8.95, 31.16)`、HippoRAG 2+meta `(31.33, 31.16)`（在线圆点、离线方块；元数据款 `#0B6FA4`，基础款 `#64748B`）。**必须使用精细偏移坐标 + 细灰引导线（`arrowprops`）标注点名和统计口径**（如 `BM25 (1.66h, full 715)`、`Hybrid-meta (2.20h, test)`、`Dense X+meta (8.95h, family)`、`HippoRAG 2+meta (31.33h, family)`），确保 5 组标签彼此间距充裕、绝不与边框或点重叠；将 dev-only 说明（`Dev-only (+meta): RAPTOR 30.17% (4.46h), LightMem 24.02% (43.23h)`）整洁地收进图内左下角淡灰说明框或 Figure caption，严禁悬挂在 x 轴外！
     - `(b) 102.70 GPU-h by Execution Phase`：5 个互斥阶段水平条形图，按耗时降序：`Offline build / recovery / export` (70.77, `#D96B27`)、`Dev QA & exploration` (15.10, `#64748B`)、`Frozen test runs` (10.83, `#0B6FA4`)、`Baseline 715 full` (3.59, `#334155`)、`Pilots / debug` (2.41, `#CBD5E1`)。在 `x=50` 处画 `#B91C1C` 竖直虚线并贴顶部标注 `50 GPU-h guideline`，x 轴留足到 `85` 防止 `70.77` 贴边。

### 三、编译与 8 页硬性验收检查（交付前必跑）
1. 编译 `pdflatex` + `bibtex` 至零报错、零未定义引用（`??`）、零明显 `Overfull \hbox`。
2. **强制页数验收**：渲染全部正文页面为 PNG 并逐页目视检查：
   - **主文（Title 至 AI Usage Disclosure 占位符结束）必须严格落在 Pages 1–8**（理想状态：Page 8 填充率 75%–95%，`References` 从 Page 9 顶部开始，Appendix A/B/C 紧接其后）。
   - 如果轻微溢出到第 9 页（如多出 3–8 行），**不得删改正文句子或全局缩正文 10pt 字号**，而是通过微调图高（每张减少 0.08–0.12 in）、收紧 `\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}` / `\setlength{\intextsep}{8pt plus 2pt minus 2pt}` 和表格 `\tabcolsep` 把正文干净收进 8 页。
   - 目视逐图检查 4 张新图：无任何重叠文字、无截断标签、风格统一接近 `CV_Project_Report.pdf`。
3. 交付时汇报：最终正文页数、总页数、4 张图的逐图核验结果、以及编译日志中是否存在任何警告。