# 来源与依赖

本项目使用固定上游源码和本地模型。基准提示与判分来自 GroupMemBench；Qwen/E5、来源投影及各适配策略构成本地配置，不等同于论文原始模型配置复现。

## 基准与基础检索

| 组件 | 来源与固定身份 |
|---|---|
| GroupMemBench | [固定源码](https://github.com/UCSB-NLP-Chang/GroupMemBench/tree/461f00c3e8a1a4a3a2ed5814b729014502c4702f)，父仓库固定子模块 |
| EverMemBench | [官方仓库](https://github.com/EverMind-AI/EverMemBench)，固定子模块；当前实验未使用该基准 |
| BM25 | [rank-bm25](https://github.com/dorianbrown/rank_bm25)，包版本 0.2.2 |
| E5 | [官方实现](https://github.com/microsoft/unilm/tree/master/e5)、[E5-small-v2](https://huggingface.co/intfloat/e5-small-v2/tree/ffb93f3bd4047442299a41ebb6fa998a38507c52) |
| QA / judge | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) |

## 记忆方法

| 方法 | 论文 | 源码或模型 |
|---|---|---|
| Dense X | [EMNLP 2024](https://aclanthology.org/2024.emnlp-main.845/) | [FactoidWiki](https://github.com/chentong0/factoid-wiki/tree/b066e8b435d9de2def0983179216ae7a480b02f2)；[参考 FLAN-T5 提取器](https://huggingface.co/chentong00/propositionizer-wiki-flan-t5-large/tree/aaa3ddeef7ac710cdbfa3ae306fa2c6fec21884a)；正式提取使用 Qwen |
| RAPTOR | [ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8a2acd174940dbca361a6398a4f9df91-Abstract-Conference.html) | [固定源码](https://github.com/parthsarthi03/raptor/tree/7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767) |
| LightMem | [论文 v4](https://arxiv.org/html/2510.18866v4) | [固定源码](https://github.com/zjunlp/LightMem/tree/80211869f55e9c2276a7e7f564356d6cb03b7d8c) |
| HippoRAG 2 | [ICML 2025](https://proceedings.mlr.press/v267/gutierrez25a.html) | [固定源码](https://github.com/OSU-NLP-Group/HippoRAG/tree/d5c8329422e0a0b834a15874545cb6a74b4f9b26) |

RAPTOR 与 LightMem 的最小上游补丁保存在各自方法目录中。HippoRAG 在不修改 checkout 的情况下由适配器注入模型与响应校验。上游代码的许可随其 checkout 保留；第三方实现不属于本项目原创。

LightMem 压缩器为 `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`，revision `5f0c82792b7ea14c6484e015b6a072009496b7f2`。模型权重不纳入本仓库，按对应模型许可部署。

GroupMemBench 数据与问题按其固定 README 的 CC BY 4.0 使用，代码许可见 [保留的上游 LICENSE](evidence/part12-full-20261105/GroupMemBench-LICENSE)。证据中的源消息摘录保持原文，配对标注和模型回答属于本项目分析。

环境文件分别为直接 QA 的 `requirements-local.txt`、额外记忆依赖 `requirements-memory.txt`，以及独立 HTTP 容器的 `requirements-docker.txt`。完整运行流程见 [部署文档](deployment.md)。
