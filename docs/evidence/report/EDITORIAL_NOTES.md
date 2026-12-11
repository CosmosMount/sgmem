# 报告交接核对事项

本稿保留所提供 Gemini 原稿的正文与数值，仅完成 LaTeX 转换、列表排版、图片和附录补齐。
下面列出发现的冲突，供团队明确决定后修改。这里的说明不代表正文中的问题已经修复。

## 提交前需要处理

1. **正文页数。** 教师样式的纸张、页边距和 10/11 pt 正文均未修改。完整原稿加六表四图为 10 页正文，
   不是指令的 7–8 页。若最终须限制在 8 页，需要授权精简重复论述，或明确允许移动部分图表。
   不能通过缩小正文字号、修改版心或把附录页误算成正文页来声称达标。
2. **作者信息。** `main.tex` 保留三个作者姓名、学号和联系方式占位；`body.tex` 保留 Author Contributions
   和 AI Usage Disclosure。应由成员根据真实分工与实际工具使用填写。
3. **Table 6 家族成本漏项。** 五个已列家族项为 13.35、8.95、4.46、31.33、43.23 GPU-h，打印值合计 101.32，
   不能完整划分 102.70。信息包 `resource_accounting.json` 的 `extension_family_totals.shared-pilots`
   另有 **1.3843467629924027 GPU-h**；建议增列 shared pilots 1.38。
   最后一行的 26.44 是 20 个非零退出阶段的重叠子集，不能当作漏项相加。
   102.70 的项目总量在仓库 [memory-final](../memory-final-20261128.json) 的 `resources` 中有记录。
   左侧五个执行阶段的划分是完整的；图 4 右侧使用的是这一执行阶段划分。
4. **§7.1 截断数量的口径。** 原句列 BM25 5、E5 Dense 10、Hybrid-meta 5 并放在 “on test” 旁边。
   BM25 5、Dense 10 来自完整 715 题；只看 536 道 test 时，分别应是 **4、6**，Hybrid-meta test 是 **5**。
   可统一写 test 4/6/5，也可明确写前两项为 full 715、第三项为 test。
   来源是 [基线 metrics](../part12-full-20261105/metrics.json) 的 `overall` / `by_partition.test.overall`
   与 [structured-selected-test](../structured-selected-test.json) 的对应 test 汇总。

## 解释力度与比较边界

这些项保留原稿，不替团队重新写结论，但在最终定稿时应确认措辞：

- §3.1 的 715 道题是四个领域的合计；各域分别为 214、213、130、158。
  原句的 “each containing ... and 715 questions” 应避免让读者误以为每域有 715 题。
- “pre-registered” 对应仓库保存的 dev-first 计划和冻结记录，不能理解为另有外部正式预注册平台。
- “pool expansion outperforms fixed-pool reranking” 横跨不同基础检索器；目前不构成只改变候选池策略的单因素实验。
- Dense X 在 temporal 上的优势由数据支持，“因为原子命题隔离日期”仍是机制解释，未被独立消融证明。
- native/raw 的 3,500-token 上限相同，但单元、来源投影、元数据头和条目数仍有区别；不宜概括为只控制压缩这一个变量。
- `Healthcare/temporal_23` 展示 rank-1 证据仍可能被答题模型误读。没有逐条移除干扰消息的对照，
  不能断言新增的某一条消息是唯一原因。完整模型输出在 Appendix C.4。
- LightMem 和 RAPTOR 的这些条件只完成 dev，不能把 dev 数字写成 test，或宣称已在 test 输给 BM25。
- Figure 4 的成本包含不同范围：BM25/E5 是 715 题运行，Hybrid-meta 是 536 题 test，
  Dense X/HippoRAG 2 是全家族累计。图中已明示范围，因此不标注受控的 Pareto frontier。
  “orders of magnitude more compute” 也应结合不同计时范围谨慎使用。

## 本次未改变的实验事实

没有为了本稿重新训练、推理、判分、调整 test 或替换原始日志；没有把图 4 的 102.70 GPU-h 改写为低于 50。
附录使用真实记录补齐原稿要求的证据，正文中的统计显著性仍以原稿和已存精确配对检验为准。
