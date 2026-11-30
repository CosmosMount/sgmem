# 部署与运行

以下命令从仓库根目录执行，使用 Linux、Python 3.11 和 Bash（历史实验使用 Python 3.10）。Windows 可阅读结果并运行 CPU 组件；vLLM 服务和进程组管理入口应在 Linux 上运行。模型下载与正式推理在目标服务器完成。

## 1. 基准和基础环境

```bash
git submodule update --init --recursive
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
```

`requirements.txt` 沿用 Docker HTTP 服务依赖。它与历史直接 Transformers QA 环境不同，尚未验证能重现历史结果。仅阅读或复算保存结果不需要模型。完整 QA 要求目标机器的 CUDA/PyTorch 组合可用；CPU 可用 `--device cpu`，但不是实际 GPU 实验环境。

| 资源 | 固定 revision |
|---|---|
| GroupMemBench 子模块 | `461f00c3e8a1a4a3a2ed5814b729014502c4702f` |
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| intfloat/e5-small-v2 | `ffb93f3bd4047442299a41ebb6fa998a38507c52` |
| microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank | `5f0c82792b7ea14c6484e015b6a072009496b7f2` |

可在有网络的服务器下载到外部模型目录，例如：

```bash
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir /data/models/qwen3-8b
hf download intfloat/e5-small-v2 --revision ffb93f3bd4047442299a41ebb6fa998a38507c52 --local-dir /data/models/e5-small-v2
```

设置实际本地路径：

```bash
export SGMEM_ROOT="$PWD"
export QWEN_MODEL=/data/models/qwen3-8b
export E5_MODEL=/data/models/e5-small-v2
export QWEN_REV=b968826d9c46dd6066d109eabc6255188de91218
export E5_REV=ffb93f3bd4047442299a41ebb6fa998a38507c52
export RUNS=/data/sgmem-runs
export PYTHONPATH="$SGMEM_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export NO_PROXY=127.0.0.1,localhost
mkdir -p "$RUNS"
```

所有输出目录须为新路径；只有支持恢复的入口才能对原目录使用 `--resume`。正式全量 QA 要求干净的固定提交检出，默认划分来自 `docs/evidence/part12-full-20261105/split.json`。不要重新抽样来复现现有结果。

## 2. 在线检索方法与本地 QA

同一入口支持 BM25、Dense、回复方法及全部结构化变体：

```bash
python scripts/run_local_baselines.py \
  --methods bm25 dense hybrid hybrid-meta \
  --full --partition dev \
  --domains Finance Technology Healthcare Manufacturing \
  --model "$QWEN_MODEL" --model-revision "$QWEN_REV" \
  --embedding-model "$E5_MODEL" --embedding-revision "$E5_REV" \
  --output "$RUNS/main-dev"
```

将 `--methods` 改成 [方法索引](methods/README.md) 中的在线名称即可运行对应方法。冻结方法后，以新输出目录和 `--partition test` 运行测试集。默认最终 K=10，QA/judge 输出上限为 512/256 tokens，seed=42，非 thinking；这些设置由共用入口固定。

该入口直接加载 Transformers，无需 HTTP 服务。`--full` 默认可能包含两个划分，因此命令中应显式给出 `--partition`。需要原配置恢复时，仅增加 `--resume`，不改参数、模型、源码或输入。

如使用已经部署的 OpenAI 兼容端点，在线方法也可运行：

```bash
python -m groupmem run --method bm25 \
  --base-url http://127.0.0.1:8000/v1 --answer-model Qwen/Qwen3-8B \
  --split docs/evidence/part12-full-20261105/split.json --partition dev \
  --domains Finance Technology Healthcare Manufacturing \
  --embedding-model "$E5_MODEL" --embedding-revision "$E5_REV" \
  --output "$RUNS/http-bm25-dev"
```

HTTP 端点的模型版本、上下文容量和生成实现由服务端负责；不能把任意同名端点的结果自动认定为归档配置复现。原生记忆预算条件只支持直接 Transformers QA。

## 3. 离线记忆方法的环境与输入

记忆 worker 的历史依赖与 Docker 环境不同，尚未验证可与 `requirements.txt` 共用。复现历史 worker 时需单独建立环境，并依据本文末尾的历史依赖记录安装、执行 `pip check`；不要将其视为当前 Docker 环境已经验证通过。RAPTOR、LightMem、HippoRAG 使用仓库外的固定官方 checkout，不复制上游代码到本项目：

```bash
export UPSTREAMS=/data/sgmem-upstreams
mkdir -p "$UPSTREAMS"
git clone https://github.com/parthsarthi03/raptor.git "$UPSTREAMS/raptor"
git -C "$UPSTREAMS/raptor" checkout 7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767
git -C "$UPSTREAMS/raptor" apply --check "$SGMEM_ROOT/src/groupmem/methods/raptor/upstream.patch"
git -C "$UPSTREAMS/raptor" apply "$SGMEM_ROOT/src/groupmem/methods/raptor/upstream.patch"

git clone https://github.com/zjunlp/LightMem.git "$UPSTREAMS/LightMem"
git -C "$UPSTREAMS/LightMem" checkout 80211869f55e9c2276a7e7f564356d6cb03b7d8c
git -C "$UPSTREAMS/LightMem" apply --check "$SGMEM_ROOT/src/groupmem/methods/lightmem/upstream.patch"
git -C "$UPSTREAMS/LightMem" apply "$SGMEM_ROOT/src/groupmem/methods/lightmem/upstream.patch"

git clone https://github.com/OSU-NLP-Group/HippoRAG.git "$UPSTREAMS/HippoRAG"
git -C "$UPSTREAMS/HippoRAG" checkout d5c8329422e0a0b834a15874545cb6a74b4f9b26
export PYTHONPATH="$SGMEM_ROOT/src:$UPSTREAMS/HippoRAG/src${PYTHONPATH:+:$PYTHONPATH}"
```

补丁仅对干净的对应提交应用一次；HippoRAG 保持源码不变，适配器注入本地编码及响应校验。RAPTOR 和 LightMem 的入口通过 `--upstream` 加载对应路径。

公开输入分开导出，提取器不接触问题与答案：

```bash
python scripts/prepare_memory_inputs.py --partition dev --output "$RUNS/input-dev"
python scripts/prepare_memory_inputs.py --partition test --output "$RUNS/input-test"
export DOMAIN=Finance
export MESSAGES="$RUNS/input-dev/messages-$DOMAIN.jsonl"
export QUERIES="$RUNS/input-dev/queries-dev.jsonl"
```

每个输入目录包含四域消息与指定划分的公开问题。下面命令对一个域执行；依次将 DOMAIN 设为 Finance、Technology、Healthcare、Manufacturing，并同步更新 MESSAGES。dev/test 共用相同域索引，只切换公开问题文件。

## 4. Dense X 建库

直接 Qwen 后端不需要服务：

```bash
python -m groupmem.methods.densex.build \
  --messages "$MESSAGES" --backend qwen \
  --model "$QWEN_MODEL" --model-revision "$QWEN_REV" \
  --device cuda --output "$RUNS/densex-$DOMAIN"
```

同协议中断可加 `--resume`。如果使用 HTTP 后端，必须采用默认 18951 端口、8,192 上下文和服务清单：

```bash
python scripts/run_memory_service.py --model "$QWEN_MODEL" \
  --output "$RUNS/service-densex-$DOMAIN" -- \
  python -m groupmem.methods.densex.build --messages "$MESSAGES" \
  --backend qwen-http --model "$QWEN_MODEL" --model-revision "$QWEN_REV" \
  --device cpu --endpoint http://127.0.0.1:18951/v1 \
  --server-manifest "$RUNS/service-densex-$DOMAIN/service.json" \
  --output "$RUNS/densex-http-$DOMAIN"
```

这两个建库示例是替代选项，选定一种后保持配置一致。`flan-t5` 后端需单独准备参考模型，不是当前 Qwen 正式结果的提取器。

## 5. RAPTOR 建库

```bash
python scripts/run_memory_service.py --model "$QWEN_MODEL" \
  --output "$RUNS/service-raptor-$DOMAIN" -- \
  python -m groupmem.methods.raptor.build --messages "$MESSAGES" \
  --upstream "$UPSTREAMS/raptor" --embedding-path "$E5_MODEL" \
  --embedding-revision "$E5_REV" --qa-tokenizer "$QWEN_MODEL" \
  --tokenizer-revision "$QWEN_REV" --summary-workers 1 \
  --output "$RUNS/raptor-$DOMAIN/tree.npz"
```

服务包装器在 worker 结束后关闭服务。摘要树必须完整结束才可用于排名导出，失败产物不应作为完成索引加载。

## 6. LightMem 建库

额外下载前表中的 LLMLingua-2 压缩器，设置路径；离线部署前还应在 worker 的 `TIKTOKEN_CACHE_DIR` 准备 `cl100k_base` 和 `o200k_base` 编码数据。

```bash
export COMPRESSOR_MODEL=/data/models/llmlingua2
export COMPRESSOR_REV=5f0c82792b7ea14c6484e015b6a072009496b7f2
export TIKTOKEN_CACHE_DIR=/data/models/tiktoken
python scripts/run_memory_service.py --model "$QWEN_MODEL" \
  --context-length 16384 --output "$RUNS/service-lightmem-$DOMAIN" -- \
  python -m groupmem.methods.lightmem.index "$MESSAGES" "$RUNS/lightmem-$DOMAIN" \
  --upstream "$UPSTREAMS/LightMem" --endpoint http://127.0.0.1:18951/v1 \
  --model Qwen/Qwen3-8B --embedding-model "$E5_MODEL" \
  --compressor-model "$COMPRESSOR_MODEL" --compressor-revision "$COMPRESSOR_REV" \
  --device cpu
```

worker 在 CPU 上编码和压缩，服务独占所选 GPU。恢复在 LightMem 命令追加 `--resume`，服务包装器另用新的服务输出目录。不要删除已完成群组或修改原清单。

## 7. HippoRAG 2 建库与检索服务

```bash
python scripts/run_memory_service.py --model "$QWEN_MODEL" \
  --output "$RUNS/service-hippo-build-$DOMAIN" -- \
  python -m groupmem.methods.hipporag.index --messages "$MESSAGES" \
  --index "$RUNS/hippo-$DOMAIN" --embedding-path "$E5_MODEL" \
  --embedding-revision "$E5_REV" --llm-revision "$QWEN_REV" \
  --embedding-device cpu --synonym-threshold 0.80
```

查询还需 recognition 模型，因此导出图排名也置于服务包装器下：

```bash
python scripts/run_memory_service.py --model "$QWEN_MODEL" \
  --output "$RUNS/service-hippo-query-$DOMAIN" -- \
  python scripts/retrieve_memories.py --method hipporag2 \
  --messages "$MESSAGES" --questions "$QUERIES" --index "$RUNS/hippo-$DOMAIN" \
  --output "$RUNS/rank-hippo080-$DOMAIN-dev"
```

原阈值排名完成后，在同一查询集合上复用识别缓存导出 0.90：

```bash
python scripts/retrieve_memories.py --method hipporag2 --synonym-threshold 0.90 \
  --messages "$MESSAGES" --questions "$QUERIES" --index "$RUNS/hippo-$DOMAIN" \
  --output "$RUNS/rank-hippo090-$DOMAIN-dev"
```

缓存缺失会显式失败，不偷偷调用新模型。`hipporag2-dpr` 使用同图的 passage Dense 对照，无需 recognition 调用。

## 8. 其余记忆方法导出排名

```bash
python scripts/retrieve_memories.py --method densex \
  --messages "$MESSAGES" --questions "$QUERIES" --index "$RUNS/densex-$DOMAIN" \
  --embedding-path "$E5_MODEL" --embedding-revision "$E5_REV" \
  --output "$RUNS/rank-densex-$DOMAIN-dev"

python scripts/retrieve_memories.py --method raptor \
  --messages "$MESSAGES" --questions "$QUERIES" --index "$RUNS/raptor-$DOMAIN/tree.npz" \
  --embedding-path "$E5_MODEL" --embedding-revision "$E5_REV" \
  --qa-tokenizer "$QWEN_MODEL" --tokenizer-revision "$QWEN_REV" \
  --output "$RUNS/rank-raptor-$DOMAIN-dev"

python scripts/retrieve_memories.py --method lightmem \
  --messages "$MESSAGES" --questions "$QUERIES" --index "$RUNS/lightmem-$DOMAIN" \
  --output "$RUNS/rank-lightmem-$DOMAIN-dev"
```

基础方法一次导出基础和 `-meta` 两组排名。消融分别改用 `densex-sentences`（不传 `--index`）、`raptor-leaf`、`lightmem-pre`、`hipporag2-dpr`。原生上下文在基础方法命令增加 `--context-view native` 或 `--context-view raw-budget`，分别使用新输出目录。

## 9. 排名接入统一 QA

切回 `.venv` QA 环境，传入同方法全部四域的完整排名目录：

```bash
source .venv/bin/activate
python scripts/run_local_baselines.py --methods densex densex-meta \
  --precomputed "$RUNS/rank-densex-Finance-dev" "$RUNS/rank-densex-Technology-dev" \
                "$RUNS/rank-densex-Healthcare-dev" "$RUNS/rank-densex-Manufacturing-dev" \
  --full --partition dev --domains Finance Technology Healthcare Manufacturing \
  --model "$QWEN_MODEL" --model-revision "$QWEN_REV" \
  --embedding-model "$E5_MODEL" --embedding-revision "$E5_REV" \
  --output "$RUNS/qa-densex-dev"
```

其他方法替换方法名和排名目录。原生条件使用 `densex-native` 等方法名；`-raw-budget` 使用对应原文预算导出。新 test 运行必须先导出 test 问题排名，不能复用 dev 排名目录。结果文件和复核方法见 [评测说明](evaluation.md)。

## 历史实验依赖记录

以下是历史直接 QA 和记忆 worker 使用的直接依赖记录，并非与当前 Docker 环境兼容的锁文件。实际安装还需验证传递依赖和 CUDA。

直接 QA：

```text
# Direct Transformers backend used by the published Part 1 and Part 3 runs.
# Verified on Linux / Python 3.10.20, with torch 2.8.0+cu128 / CUDA 12.8.
# Core runtime pins, not a complete transitive lock or the HTTP/Docker profile.
torch==2.8.0
transformers==4.57.1
sentence-transformers==5.7.0
numpy==2.2.6
rank-bm25==0.2.2
tokenizers==0.22.2
huggingface-hub==0.36.2
safetensors==0.5.3
accelerate==1.11.0
```

记忆 worker（在历史直接 QA 环境基础上）：

```text
# Additional runtime pins for the four memory pipelines, after the historical QA pins above.
# Upstream source revisions and narrowly scoped patches are in docs/deployment.md.
# These are tested direct dependencies, not a complete transitive environment lock.
sentencepiece==0.1.99
vllm==0.11.0
openai==3.3.0
tiktoken==0.9.0
scikit-learn==1.7.2
scipy==1.15.3
numba==0.61.2
llvmlite==0.44.0
umap-learn==0.5.7
pynndescent==0.5.13
llmlingua==0.2.2
qdrant-client==1.15.1
igraph==0.11.8
texttable==1.7.0
tenacity==8.5.0
nltk==3.9.2
portalocker==3.2.0
h2==4.3.0
hpack==4.1.0
hyperframe==6.1.0
networkx==3.4.2
pandas==2.3.3
pyarrow==24.0.0
httpx==0.28.1
PyYAML==6.0.3
# Imported eagerly by the pinned HippoRAG package, even for its local OpenAI path.
litellm==1.73.1
boto3==1.35.99
botocore==1.35.99
s3transfer==0.10.4
jmespath==1.0.1
filelock==3.16.1
```
