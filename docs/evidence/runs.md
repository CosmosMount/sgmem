# 关键运行记录

本页摘录自保存的运行收据和账本。表中 UTC 为历史运行时间。文件路径用于定位原件，对应服务器需有访问权限。仓库内的项目证据汇总见 [实验证据索引](README.md)。

## 运行身份与冻结

| 项目 | 固定身份或设置 |
| --- | --- |
| 数据 | GroupMemBench `461f00c3e8a1a4a3a2ed5814b729014502c4702f` |
| 题目划分 | [固定划分](baselines/split.json)，dev 179 / test 536，seed 42，SHA256 `b72e50f858c09a3b9300f7456f18380a5984d1c07923cdacb143d74af3dbf835` |
| 回答与判分 | Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218` |
| 稠密编码 | E5-small-v2 `ffb93f3bd4047442299a41ebb6fa998a38507c52` |
| 正式对照配置 | top-10 原消息，seed 42，temperature 0.2，top-p 1.0，关闭 thinking；回答上限 512、判分上限 256 tokens |
| 基线执行环境 | NVIDIA RTX A6000，PyTorch 2.8.0，Transformers 4.57.1，Sentence Transformers 5.7.0 |
| 原生记忆对照 | 单独按 3,500 个 QA 证据增量 tokens 比较 |

| 基线分片 | 覆盖题数 | 执行提交 | 原始运行目录末级 |
| --- | --- | --- | --- |
| bm25 | 715 | `1948e642400006e9abf31a27750d8048be62e082` | `part1-full-20261105` |
| dense | 358 | `0c0ee203d297b75e8913923f0036ef4c5a73709e` | `dense-0` |
| dense | 357 | `0c0ee203d297b75e8913923f0036ef4c5a73709e` | `dense-1` |

基线运行完成于 `2026-11-05T11:34:32Z`，合并目录为 `/home/ai4s_group/XZG/NLP/sgmem/results/runs/part1-full-20261105-parallel/combined`。

| 比较 | 冻结时间 UTC | 代码或复核身份 | 保存的核验 |
| --- | --- | --- | --- |
| hybrid-meta / hybrid | `2026-11-21T20:11:20Z` | 执行提交 `3cbf1dbac1a2f4f745125380307bf14c9d4b72c9` | 两组各 536 题；CPU 重建并匹配 2144 个最终提示及输入 token 计数，模型调用 0 |
| Dense X 基础 / 元数据 | `2026-11-25T07:00:56Z` | 执行提交 `af207e0119cefdae99543606336f61155ae178af` | 较早冻结的 536 题对照；保存真实推理结果并复核，复核未新增判分 |
| HippoRAG 2 0.90 基础 / 元数据 | `2026-11-28T10:48:25Z` | 归档记录所复核的公开代码提交 `8c6e8fe428762dd62423f6c789d31575c9b46827` | 由 dev 配对成绩选出，test 共 1072 条评测；CPU 匹配 2144 个最终提示及输入 token 计数，模型调用 0 |

## 关键阶段日志摘录

| 开始 UTC | 阶段 | GPU 槽位 | 墙钟秒 | 退出码 |
| --- | --- | --- | --- | --- |
| 2026-11-21 15:19:00 | `retrieval-matrix` | 2 | 426.9 | 0 |
| 2026-11-21 15:26:07 | `qa-preflight` | 2 | 219.6 | 0 |
| 2026-11-21 15:31:44 | `dev-bm25-fields` | 2 | 1664.2 | 0 |
| 2026-11-21 15:59:28 | `dev-bm25-scope` | 2 | 1652.4 | 0 |
| 2026-11-21 16:27:00 | `dev-bm25-person` | 2 | 1663.2 | 0 |
| 2026-11-21 16:54:43 | `dev-bm25-time` | 2 | 1585.7 | 0 |
| 2026-11-21 17:21:09 | `dev-hybrid` | 2 | 1754.1 | 0 |
| 2026-11-21 17:50:23 | `dev-hybrid-meta` | 2 | 2075.0 | 0 |
| 2026-11-21 18:24:58 | `dev-bm25-scope-reply` | 2 | 3179.4 | 0 |
| 2026-11-21 19:17:58 | `dev-bm25-focus` | 2 | 3179.8 | 0 |
| 2026-11-21 20:11:22 | `test-hybrid-meta` | 2 | 7912.6 | 0 |
| 2026-11-21 22:23:15 | `test-hybrid` | 2 | 3467.5 | 124 |
| 2026-11-22 11:02:47 | `test-hybrid-resume` | 0 | 2842.3 | 0 |
| 2026-11-28 11:30:51 | `joint-qa-test-01` | 0 | 11969.6 | 0 |

hybrid test 首次执行超时，246 题已完成。续跑完成剩余 290 题。首次执行的完整 CPU 时间、建库时间和显存峰值缺失，续跑的 15.90 GiB 只覆盖有记录的会话。hybrid-meta test 的峰值分配为 15.95 GiB，两组方法内计时分别为 1.7502 和 2.1964 GPU-hours，外层账本计时见下表。

| 记忆方法事件 | 原始记录中的状态 |
| --- | --- |
| Dense X 全量建库 | 120,000 条源消息，A40，13,005.1 秒，退出码 0 |
| RAPTOR 首次 Healthcare 全域建库 | 30,000 条源消息，777.0 秒，333 次摘要调用中 5 次截断，阶段失败 |
| LightMem 续跑校验 | 40 条记录，Qdrant 向量、载荷及并列排名一致，恢复时未重新抽取 |
| HippoRAG Finance 超时 | 退出码 124；49,900 条缓存记录通过完整性检查，随后复用缓存继续 |
| HippoRAG 冻结 test | 两个条件各 536 题，QA 账本退出码 0 |

## 各 pipeline 的 GPU 记录

GPU-hours 采用单卡占用的墙钟时间，含有记录的加载、失败和续跑。「已归属」只统计账本中能直接归到该 pipeline 的阶段。结构化方法采用外层账本，故与[选型表](../results.md#选型与配对证据)中的进程内部 QA 计时略有差异。记忆方法的元数据、机制消融和原生上下文变体共用建库或 QA 阶段时，成本随所属 pipeline 记录。

| Pipeline | 已记录的阶段 | 已归属 GPU-hours |
| --- | --- | ---: |
| BM25 | 正式全量 1.6581，专属 smoke 0.0048 | 1.6629 |
| Dense | 正式全量两分片 1.9326，专属 smoke 0.0105 | 1.9430 |
| BM25 Reply | 正式 dev | 0.4303 |
| BM25 Reply Order | 正式 dev | 0.4376 |
| `bm25-fields` | dev 0.4623 | 0.4623 |
| `bm25-scope` | dev 0.4590 | 0.4590 |
| `bm25-person` | dev 0.4620 | 0.4620 |
| `bm25-time` | dev 0.4405 | 0.4405 |
| `bm25-scope-reply` | dev 0.8832 | 0.8832 |
| `bm25-focus` | dev 0.8833 | 0.8833 |
| `hybrid` | dev 0.4873，test 1.7527（含超时与续跑） | 2.2400 |
| `hybrid-meta` | dev 0.5764，test 2.1979 | 2.7743 |
| Dense X | 三次独立命题试跑 0.2889，四域建库 3.6125。后续 QA 在联合账本内 | 3.9015 |
| RAPTOR | 单卡联合试跑中的 RAPTOR 阶段 114.1 秒，首次 Healthcare 全域建库失败 777.0 秒。现有原账本缺少独立 GPU 占用条目 | 缺独立计量 |
| LightMem | 恢复前 12.5598，最终恢复 18.4061，联合运行中专属于 LightMem 的 dev 2.6697 | 33.6356 |
| HippoRAG 2 | 早期 Healthcare 3.1368，全域恢复及 dev 23.6138，冻结 test 排名 0.7039、QA 3.3249 | 30.7794 |

| 共用或无法单独归属的阶段 | 覆盖范围 | GPU-hours |
| --- | --- | ---: |
| 基线前置试跑 | Qwen3 试跑及回归 | 0.0909 |
| 结构化预检 | 共用检索矩阵与 QA 预检 | 0.1796 |
| 首轮记忆联合运行 | 四条记忆管线的共用服务、试跑及联合评测。已扣除表中可直接归属的 Dense X 和 HippoRAG 早期阶段 | 21.0331 |

RAPTOR 的两条阶段计时用于追溯运行，账本内的共用 GPU 时间未按比例分摊。首轮记忆成本可从 `memory-pilot-20261125.json`、`memory-scale-20261125.json` 和 `memory-final-20261128.json` 核对。基线、回复及结构化计时分别来自原始基线 provenance、两份 reply QA 收据和两份 structured budget 账本。

按非重叠收据核算的历史项目用量已经超过 Topic 12 的 **<50 GPU-hours** 要求。原始汇总及归属缺失的阶段见 [归档定位](#原始证据定位)。

## 原始证据定位

| 证据 | 历史归档位置 |
| --- | --- |
| 基线全量原始归档 | `/home/ai4s_group/XZG/NLP/sgmem/results/exports/part1-full-20261105-evidence.tar.gz` |
| 结构化分方法运行、重试和账本 | `/home/ai4s_group/XZG/NLP/sgmem-part3/results/runs/metadata-round-20261121/` |
| 较早的 Dense X 冻结 test | 历史 Git 中的 `docs/evidence/memory-results-20261126.json`，含 `frozen-test` 运行身份及文件摘要 |
| HippoRAG 最终 test | `/data/ai4s_group/XZG/NLP/memory-completion-20261126/joint/`，其中 `freeze.json`、`test-audit.json` 和 `qa-test/` 对应选型、复核和逐题运行 |
| 其他完整记忆运行及成本 | 历史 Git 中的 `docs/evidence/memory-final-20261128.json` 和相关 `memory-*.json`，内有收据路径及阶段计时 |

基线原归档为 `SGMem-Part1-full-evidence-20261105.tar.gz`，10,275,815 字节，SHA256 `792a534593ea1957b24ea86b87316e3736b694dadc38f0fdd6ee01711e3cd7b1`。历史 Git 的提取方法见 [证据索引](README.md#历史归档)。
