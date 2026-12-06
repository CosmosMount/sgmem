# 评测与结果复核

## 固定协议

四域共 715 道题，固定 dev=179、test=536；题目身份是 `(domain, category, id)`。所有方法使用相同域语料、Qwen3-8B QA/judge、E5-small-v2、提示和判分规则。主比较最终 K=10 条原消息，内部候选池可不同。模型配置见 [部署](deployment.md)。

参考答案与支持标注只进入判分及事后分析。方法选择用 dev，冻结后报告 test；已观察 test 上的新探索不称首次盲测。当前划分共享历史对话，不能外推为跨独立对话泛化。

## 指标

\[
\mathrm{Accuracy}=\frac{\sum_i\mathbf1[\text{official judge marks correct}]}{N}.
\]

报告总体、六类问题、四域及域内题型的分母。成功调用但 judge 无法解析时，按上游口径计入分母且不计正确，并记录 unclear；调用失败显式保留，受影响准确率不可用。截断响应按实际保存输出判分，保留结束原因。

配对比较使用同题得失：新增正确 G、丢失正确 L，净增 \(G-L\)，百分点变化 \(100(G-L)/N\)。精确 McNemar 检验基于不一致对；题目共享历史，检验不能作为独立对话上的显著性保证。原生记忆与回溯原文使用同 tokenizer 的 3,500-token 证据增量预算，单列结果。

## 分支证据与运行输出

仓库提交以[结果表](results.md)、[来源案例](evidence/report/case-demo.html)和[关键运行记录](evidence/runs.md)覆盖结果追溯、失败分析和资源核算。固定 dev/test 划分随代码提供。

以下文件由运行脚本写入运行目录，用于续跑、合并和逐题复核。

| 文件 | 内容 |
|---|---|
| `run-config.json` | 本地模型、软件、解码与执行配置 |
| `split.json`, `full-split.json` | 实际运行题目与完整固定划分 |
| `generation-audit.jsonl` | 回答/判分调用、提示身份、结束状态 |
| `<method>/manifest.json` | 数据、代码、参数、预计算来源 |
| `<method>/attempts.jsonl` | 逐题尝试，包括失败 |
| `<method>/predictions.jsonl` | 最终回答、判断、检索来源和分数 |
| `<method>/metrics.json` | 总体和分组指标 |

逐题结果和完整推理日志按[历史归档说明](evidence/README.md#历史归档)取用。重建提示或逐题复核需要相应归档。

## 错误分析

F1–F8 分别覆盖人物、群组、观点归属、回复、时间更新、跨参与者推理、其他召回、QA 推理。F9 是独立列出的判分争议，不静默修改正式标签。已有诊断样本为 24 道 dev 题、38 条失败记录，AI 辅助来源复核不是独立人工金标，其比例不能外推到全 test。

新标注可用 `python -m sgmem annotate` 生成模板，填写证据与原因后使用 `python -m sgmem analyze` 汇总。题型准确率不是结构性错误率；结构性改善应同时检查支持消息是否进入候选/前十及回答是否修复。
