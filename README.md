# GroupMem Framework

GroupMem 是面向多人、多群组对话的记忆检索与问答框架。项目在 GroupMemBench 上实现 BM25、E5 Dense、回复扩展、元数据融合、Dense X、RAPTOR、LightMem 和 HippoRAG 2，并使用统一 QA 接口。

## 环境与运行

在 Linux 上使用 Python 3.11（与 Docker 镜像一致），先初始化固定版本的基准子模块：

```bash
git submodule update --init --recursive
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
python -m groupmem --help
```

`requirements.txt` 沿用 Docker HTTP 服务环境，也供 Dockerfile 使用。历史直接 QA 和记忆 worker 使用了不同版本，尚未验证可在该环境下复现；其依赖记录、模型、数据、上游源码、GPU 和运行命令见[部署与运行](docs/deployment.md)。

无需模型即可复算仓库中保存的基线统计：

```bash
python scripts/evaluation/verify_part12_evidence.py
python scripts/evaluation/replay_cases.py --list
```

初始化子模块后，可用 `python scripts/evaluation/verify_part12_evidence.py --benchmark external/GroupMemBench` 进一步核对基准源消息。统计复核不等于重新运行模型。当前仓库没有 `tests/` 自动测试集；完整原始推理日志未全部归档，重新运行还需要固定数据、模型和外部环境，不能仅凭依赖文件保证结果完全一致。评测范围和归档限制见[评测与结果复核](docs/evaluation.md)。

## 文档与代码

- [Part 1/2/3 与中文 code interview 导读](docs/code-interview.md)：评分要求、代码阅读顺序、结果追溯与失败追问。
- [系统框架与数据接口](docs/architecture.md)
- [方法组成、公式与算法](docs/methods/README.md)
- [实验结果](docs/results.md)
- [来源与依赖](docs/references.md)

核心代码位于 `src/groupmem/`，方法位于 `src/groupmem/methods/`；运行入口位于 `scripts/`，离线核验位于 `scripts/evaluation/`，结果证据位于 `docs/evidence/`。`external/` 包含固定提交的上游基准子模块。

| 课程部分 | 主要代码 | 面试时要讲清楚 |
|---|---|---|
| Part 1：基线与统一评测 | `data.py`、`methods/bm25/`、`methods/dense/`、`runner.py`、`qa.py` | 从公开消息检索十条原文，统一回答、判分并保存逐题证据 |
| Part 2：失败分析 | `analysis.py`、`scripts/evaluation/` 中的基线核验与诊断脚本 | 如何由失败记录回查原消息，区分结构错误、QA 错误与判分争议 |
| Part 3：改进与消融 | `methods/reply/`、`methods/structured/`、四个记忆方法目录及 `memory/` | 改了检索的哪一步、怎样公平对照、dev 选型与冻结 test 得到什么结论 |

文件内的中文注释标记这些职责和关键边界。`runner.py`、`qa.py` 等由多个 Part 共用；保留共用流程，便于沿同一题追溯整个项目。
