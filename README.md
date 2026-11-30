# SGMem

面向多人、多群组对话的记忆检索与问答。实现 BM25、E5 Dense、回复扩展、元数据融合、Dense X、RAPTOR、LightMem 和 HippoRAG 2，使用统一的 GroupMemBench 数据与 QA 接口。

- [部署与运行](docs/deployment.md)
- [系统框架与数据接口](docs/architecture.md)
- [方法组成、公式与算法](docs/methods/README.md)
- [评测与结果复核](docs/evaluation.md)
- [实验结果](docs/results.md)
- [来源与依赖](docs/references.md)

核心代码位于 `src/sgmem/`，各方法位于 `src/sgmem/methods/`；执行入口位于 `scripts/`，离线结果核验位于 `scripts/evaluation/`。固定上游基准位于 `external/`，测试位于 `tests/`，结果证据位于 `docs/evidence/`。
