# 报告交接核对事项

本轮采用用户新提供的英文稿和排版指令，存档分别为 `manuscript.md` 与 `reconstruction-guide.md`。
下述后续用户确认优先于存档中的原始要求。没有重新运行实验、改动项目方法代码或替换原始结果。

## 已确认的页数、文字与作者占位

1. **保留全文，交接 9 页正文。** 新稿、五张主表和四张指定尺寸的图在教师原模板中仍占 9 页正文。
   第 9 页包含健康度说明、结论和两项声明，占大半页，不是原指令预想的轻微溢出。
   用户明确选择“保留全文，先提交这版 9 页正文”。References 位于第 10 页，附录从第 11 页开始，总计 24 页。
   此选择不是教师对页数的批准；最终提交仍需团队按课程要求处理。
2. **教师样式保持原样。** `[empty,final]`、10/11 pt 正文、纸张和页边距均未修改。
   主表使用 `footnotesize`、`arraystretch=1.08` 和 5.5 英寸栏宽；浮动间距只作正常排版调整。
3. **文字保留。** 摘要、Sections 1–8 和两项声明完整合入 `main.tex`。原 `body.tex` 已移除，避免两个正文入口混淆。
   脚本逐段比对新稿转换结果，并核对五张表标题和全部数据单元格。
   数学排版、引用命令和断行不算文笔修改；本轮唯一批准的文字补正见下一节。
4. **表格顺序。** 主文 Tables 1–5；原 F1–F9 表（含 Any-Label Count）完整移入 Appendix B，成为 Table 6。
   完整 dev、token-budget dev、分领域 test 表依次为 Tables 7、8、9。
5. **待填信息。** 三位作者姓名、学号和联系方式仍是横向占位。
   Author Contributions 与 AI Usage Disclosure 由团队依据真实分工及工具使用填写，均在 `main.tex`。

## 本轮唯一获批的事实描述修正

Table 5 的 `Shared memory pilots` 金额 **1.38 GPU-h** 正确。
原稿将其全部称为 `100-msg functional pipeline checks`，但该项包含多次共享试跑、失败检查和整卡成本检查，
不是单一 100 条消息的功能测试。因此经用户明确批准，只将该单元格改为 **Shared pilots and cost checks**。

来源是全量信息包 `resource_accounting.json` 中 `extension_family_totals.shared-pilots`：
**1.3843467629924027 GPU-h**。家族视图打印值为 13.35、8.95、4.46、31.33、43.23、1.38，合计 102.70。
左侧五个执行阶段同样合计 102.70；两套视图不能相加。26.44 GPU-h 是 20 个非零退出阶段的重叠子集。

前版成本漏项和混用 all/test 的截断统计已由用户的新稿自行吸收。本轮没有重复改写这些句子。
新稿 Section 7 的八项截断数均对应 test 536 题：4、6、6、5、8、6、6、9；judge 截断为 0。

## 保留原稿、供团队定稿时检查的解释边界

以下事项未擅自改写正文，不应理解为已由独立实验验证的因果结论：

- **89.35 GPU-h 的实际范围。** Section 7 将其称为 offline LLM memory builders 的消耗，
  但 89.35 是整个记忆扩展系列的记录总量，包含 70.77 建库/恢复/混合导出、9.58 dev、6.87 冻结 test、2.12 试跑，
  不是纯建库耗时（各分项分别四舍五入，显示值相加有 0.01 GPU-h 舍入差）。Table 5 和 Figure 4 的执行阶段视图提供了准确拆分。
- “pool expansion outperforms fixed-pool reranking” 比较了不同基础检索器，未完成只改变候选池策略的单因素实验。
- Dense X 的 temporal 准确率优势有真实数据支持；“because atomic propositions isolate standalone deadline statements”
  是机制解释，没有独立消融证明这一因果关系。
- native/raw 的 3,500-token 上限相同，但记忆单元、来源投影、元数据头和条目数仍不同，不能视为仅改变压缩一个变量。
- `Healthcare/temporal_23` 证明 rank-1 证据仍可能答错；没有逐条移除干扰消息的对照，不能断言某一条新增消息是唯一原因。
- RAPTOR 和 LightMem 只完成所列 dev 条件。不能把 dev 数字写成 test，也不能宣称它们已经在 test 输给 BM25。
- Figure 4 的 BM25/E5 成本是 715 题运行，Hybrid-meta 是 536 题 test，Dense X/HippoRAG 2 是全家族累计。
  图中已标出不同范围；这些点不构成统一成本口径的受控效率排名。
- 102.70 GPU-h 是有记录的下界，包含加载、等待和已记录重试，并超过 Topic 12 的 `< 50 GPU hours` 条款。
  未将该数值改写为“符合预算”。

## 验证与编译提示

- 三项来源文件核验通过：新稿与指令存档逐字节一致，教师 `.sty` 与原 ZIP 的 SHA-256 一致。
- 附录保留 70 个案例文本块；32 条 dev 记录、40 个 test 总体/领域单元格、主表 48 个题型准确率及 8 个正确数核对通过。
- 四张新图替换旧图，均为矢量、5.5 英寸宽、7.2–8.5 pt 文字；源数据在 `figure_data.json`，生成脚本为 `make_figures.py`。
- 编译无错误、未定义引用、缺字或 overfull 盒。模板自带的包名提示仍保留；最终日志另有 3 条 underfull hbox 和 6 条 underfull vbox 诊断。
  它们涉及断行与留白，逐页目视检查没有重叠或截断；因此本稿不标作“零警告”。
