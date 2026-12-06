# SGMem Framework

SGMem 是面向多人、多群组对话的记忆检索与问答框架。项目在 GroupMemBench 上实现 BM25、E5 Dense、回复扩展、元数据融合、Dense X、RAPTOR、LightMem 和 HippoRAG 2，并使用统一 QA 接口。

## 环境与运行

在 Linux 上使用 Python 3.11，先初始化固定版本的基准子模块：

```bash
git submodule update --init --recursive
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
python -m sgmem --help
```

安装后也可直接使用 `sgmem` 命令。

`requirements.txt` 用于本地 Python 环境和 HTTP QA。历史直接 QA 和记忆 worker 使用了不同版本，尚未验证可在该环境下复现；其依赖记录、模型、数据、上游源码、GPU 和运行命令见[部署与运行](docs/deployment.md)。

可安装测试依赖并运行离线测试：

```bash
python -m pip install -e '.[test]'
python -m pytest
```

结果表、关键运行记录和案例见 [实验证据索引](docs/evidence/README.md)。重跑完整实验所需的数据、模型和环境见 [部署与运行](docs/deployment.md)。

## 文档与代码

- [Part 1/2/3 与中文 code interview 导读](docs/code-interview.md)：评分要求、代码阅读顺序、结果追溯与失败追问。
- [系统框架与数据接口](docs/architecture.md)
- [方法组成、公式与算法](docs/methods/README.md)
- [实验结果](docs/results.md)
- [来源与依赖](docs/references.md)

核心代码位于 `src/sgmem/`。共用模块放在 `core/`，检索实现放在 `methods/`，记忆接口放在 `memory/`，评测流程放在 `eval/`。数据准备、推理、分片合并和小规模运行检查位于 `scripts/`。`external/` 包含固定提交的上游基准子模块。

| 课程部分 | 主要代码 | 面试时要讲清楚 |
|---|---|---|
| Part 1：基线与统一评测 | `core/data.py`、`methods/bm25.py`、`methods/dense.py`、`eval/runner.py`、`eval/qa.py` | 从公开消息检索十条原文，统一回答、判分并保存逐题证据 |
| Part 2：失败分析 | `eval/analysis.py`、[基线失败诊断](docs/evidence/baselines/README.md#失败诊断) | 如何由失败记录回查原消息，区分结构错误、QA 错误与判分争议 |
| Part 3：改进与消融 | `methods/reply.py`、`methods/structured.py`、四个记忆方法目录及 `memory/` | 改了检索的哪一步、怎样公平对照、dev 选型与冻结 test 得到什么结论 |

文件内的中文注释标记这些职责和关键边界。`eval/runner.py`、`eval/qa.py` 等由多个 Part 共用；保留共用流程，便于沿同一题追溯整个项目。
