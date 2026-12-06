# 基线与失败分析证据

## 基线成绩

同一份 GroupMemBench 题目、Qwen3-8B 回答和判分、十条原文。计数来自保存的正式结果。

| 划分 | 题数 | BM25 正确数（准确率） | Dense 正确数（准确率） | 仅 BM25 正确 | 仅 Dense 正确 | McNemar p |
| --- | --- | --- | --- | --- | --- | --- |
| all | 715 | 234 (32.73%) | 204 (28.53%) | 112 | 82 | 0.0371 |
| dev | 179 | 56 (31.28%) | 58 (32.40%) | 29 | 31 | 0.897 |
| test | 536 | 178 (33.21%) | 146 (27.24%) | 83 | 51 | 0.00718 |

下表每格为 BM25 正确数 / Dense 正确数（共同分母），覆盖 all 的 715 道题。

| 领域 | abstention | knowledge_update | multi_hop | temporal | term_ambiguity | user_implicit | 总计 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Finance | 22 / 17（29） | 11 / 6（32） | 18 / 21（48） | 12 / 6（45） | 7 / 16（45） | 9 / 5（15） | 79 / 71（214） |
| Healthcare | 16 / 12（19） | 2 / 6（17） | 8 / 10（48） | 5 / 7（37） | 0 / 1（7） | 2 / 1（2） | 33 / 37（130） |
| Manufacturing | 24 / 19（33） | 4 / 2（22） | 12 / 10（45） | 10 / 5（43） | 2 / 2（11） | 0 / 0（4） | 52 / 38（158） |
| Technology | 20 / 19（28） | 14 / 7（36） | 13 / 9（41） | 10 / 4（37） | 4 / 6（43） | 9 / 13（28） | 70 / 58（213） |
| 合计 | 82 / 67（109） | 31 / 21（107） | 51 / 50（182） | 37 / 22（162） | 13 / 25（106） | 20 / 19（49） | 234 / 204（715） |

| 方法 | 平均检索秒/题 | 平均回答秒/题 | 平均判分秒/题 | 回答总 tokens | 判分总 tokens | 调用错误 / unclear | 回答截断 / 判分截断 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.114 | 5.227 | 2.988 | 1254622 | 182015 | 0 / 0 | 5 / 0 |
| dense | 0.013 | 6.187 | 3.329 | 1330774 | 187979 | 0 / 0 | 10 / 0 |

## 失败诊断

dev 共 358 条方法×问题记录，244 条判错。按领域×题型抽取 24 道题，覆盖 38 条已判错记录，其中 34 条任务失败和 4 条判分争议。以下是 AI 辅助复核样本，未独立人工裁定。

| 主要类型 | 含义 | 样本计数 |
| --- | --- | --- |
| F1 | speaker_confusion | 1 |
| F2 | group_confusion | 3 |
| F3 | belief_attribution | 2 |
| F4 | reply_context_loss | 3 |
| F5 | temporal_update | 5 |
| F6 | cross_participant_reasoning | 0 |
| F7 | other_retrieval_error | 9 |
| F8 | qa_reasoning_error | 11 |
| F9 | judge_disagreement | 4 |

| dev 题目 | 方法 | 标签 | 来源消息 | 原始排名 | 检索分数 | 正式判分 | 复核发现 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Healthcare/multi_hop_48` | bm25 | F1 | `Msg_24002` | 前十未召回 | — | Incorrect | 模型把 Nurse Leader 的观点当作 Health IT Specialist 的观点。 |
| `Manufacturing/multi_hop_24` | bm25 | F4 | `Msg_29329` | 前十未召回 | — | Incorrect | 回复分支里给出 controls trends 建议的消息缺失。 |
| `Technology/multi_hop_2` | bm25 | F4 | `Msg_847` | 前十未召回 | — | Incorrect | 回答遗漏后续回复明确提出的 single fallback。 |
| `Technology/user_implicit_18` | bm25 | F9 | `Msg_20015` | 1 | 27.9709 | Incorrect | 已召回目标原文，回答包含参考要点。判分将补充信息视为超出参考范围。 |

公开问题中的组线索在 179 道 dev 题中有 93 道唯一、6 道歧义、80 道无匹配。28 条具正向支持的失败记录中，14 条具有可用组线索且全部与复核来源一致。原 top-10 含目标的有 6 条，扩至两跳回复候选池覆盖 10 条。候选池诊断没有重跑 QA。

来源消息可按领域与消息 ID 在固定 GroupMemBench 语料中复查。代码许可见 [GroupMemBench LICENSE](GroupMemBench-LICENSE)，数据许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

完整逐题记录、原始归档定位和资源凭证见 [运行记录](../runs.md)。
