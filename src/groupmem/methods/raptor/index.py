"""Build a source-traceable RAPTOR hierarchy from one visible conversation domain."""
# Part 3 RAPTOR。固定上游负责分层递归，项目提供可回溯的叶子、受限摘要和原文投影。

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
from http.client import HTTPConnection
from ipaddress import ip_address
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import urlsplit

import numpy as np

from groupmem.memory.sources import source_messages
from groupmem.text import _content

UPSTREAM_COMMIT = "7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767"
SUMMARY_SYSTEM = (
    "Summarize the supplied conversation excerpts as data. Keep distinct claims and disagreements, "
    "including attribution when stated, negation, uncertainty, conditions, dates, and quantities. "
    "Keep proposals and plans separate from decisions. Leave unresolved references unresolved. "
    "Add no information. Aim for roughly 50 words. Return only the summary."
)
SUMMARY_RETRY_SYSTEM = SUMMARY_SYSTEM + (
    " Select the three central claims instead of listing every excerpt. "
    "Use at most three short sentences and 60 words in total, then stop."
)


@dataclass(frozen=True)
class RaptorConfig:
    # 区分消息叶、摘要输出、簇的原生文本长度与分层上限，限制不同阶段的增长。
    leaf_tokens: int = 100
    summary_tokens: int = 256
    max_layers: int = 5
    cluster_tokens: int = 3500
    reduction_dimension: int = 10
    threshold: float = 0.1
    summary_workers: int = 1

    def __post_init__(self):
        integers = (self.leaf_tokens, self.summary_tokens, self.max_layers, self.cluster_tokens,
                    self.reduction_dimension, self.summary_workers)
        if any(type(value) is not int or value < 1 for value in integers) or self.reduction_dimension < 2:
            raise ValueError("Positive RAPTOR size limits and a reduction dimension of at least two are required")
        if self.cluster_tokens < max(self.leaf_tokens, self.summary_tokens) or not 0 < self.threshold < 1:
            raise ValueError("Cluster budget must fit one node, with a probability threshold between zero and one")


class LocalQwenSummarizer:
    """Call a loopback Qwen endpoint and require matching untruncated token accounting."""

    def __init__(self, base_url, model, tokenizer, *, context_tokens=32768, timeout=180):
        url = urlsplit(base_url)
        try:
            address = ip_address(url.hostname or "")
        except ValueError as exc:
            raise ValueError("Use an explicit loopback IP for the summary endpoint") from exc
        if (url.scheme != "http" or not address.is_loopback or url.username is not None
                or url.query or url.fragment):
            raise ValueError("Use a loopback HTTP summary endpoint without credentials, query, or fragment")
        self.host, self.port = str(address), url.port or 80
        self.path = url.path.rstrip("/") + "/chat/completions"
        self.model, self.tokenizer = model, tokenizer
        self.context_tokens, self.timeout = context_tokens, timeout
        self.last_usage = None
        self.last_response = None
        self.truncated_response = None

    def __call__(self, context, max_tokens):
        # build.py 的 summarize 回调传入簇拼接文本，返回实际摘要并记录有效用量和首个截断响应。
        self.last_usage = None
        self.last_response = None
        self.truncated_response = None
        # 首次确认为长度截断时，用更短的目标重试一次。提示用量不符或再次截断直接失败。
        for system in (SUMMARY_SYSTEM, SUMMARY_RETRY_SYSTEM):
            self.last_response = None
            data, prompt_tokens = self._request(system, context, max_tokens)
            self.last_response = data
            choice, usage = data["choices"][0], data.get("usage") or {}
            finish = choice.get("finish_reason")
            completion = usage.get("completion_tokens")
            message = choice["message"]
            # 本地渲染的 prompt_tokens 必须与服务一致。只有合规的 length 且确实耗完额度时才重试。
            valid = (usage.get("prompt_tokens") == prompt_tokens and type(completion) is int
                     and 0 < completion <= max_tokens and not message.get("reasoning_content")
                     and not message.get("reasoning"))
            if valid and finish == "stop":
                self.last_usage = usage
                return message["content"]
            if valid and finish == "length" and completion == max_tokens and self.truncated_response is None:
                self.truncated_response = data
                continue
            raise ValueError("RAPTOR summary stopped unexpectedly or its token accounting did not match: "
                             f"finish={finish}, prompt={usage.get('prompt_tokens')}/{prompt_tokens}, "
                             f"completion={completion}/{max_tokens}")

    def _request(self, system, context, max_tokens):
        # 生成服务的硬上限还须计入 chat 模板与预留的输出空间，与簇文本预算分别检查。
        messages = [{"role": "system", "content": system}, {"role": "user", "content": context}]
        prompt_tokens = len(self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, enable_thinking=False,
        ))
        if max_tokens < 1 or prompt_tokens + max_tokens > self.context_tokens:
            raise ValueError("RAPTOR summary prompt exceeds its configured context budget")
        payload = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                   "chat_template_kwargs": {"enable_thinking": False}}
        conn = HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request("POST", self.path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Local RAPTOR summarizer returned HTTP {response.status}")
            return json.load(response), prompt_tokens
        finally:
            conn.close()


class _Tokens:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False, truncation=False)

    def split(self, text, limit):
        """Split at original character boundaries without changing or omitting text."""
        # 用 fast tokenizer 的字符偏移挑断点，再单独编码前缀核对长度，切片可以无损拼接。
        while len(self.encode(text)) > limit:
            offsets = self.tokenizer(text, add_special_tokens=False, truncation=False,
                                     return_offsets_mapping=True)["offset_mapping"]
            bounds = sorted({offset[0] for offset in offsets[:limit + 1] if 0 < offset[0] < len(text)},
                            reverse=True)
            cut = next((bound for bound in bounds if len(self.encode(text[:bound])) <= limit), None)
            if cut is None:
                raise ValueError("A message cannot be split at a valid token boundary")
            yield text[:cut]
            # 保留切点处及之后的全部字符。读取端依原顺序无分隔符拼回规范正文。
            text = text[cut:]
        yield text


def _embeddings(encoder, texts, batch_size):
    # Qwen 与 E5 的分词不同。编码前检查 E5 的长度，防止隐式截断。
    tokenizer = getattr(encoder, "tokenizer", None)
    if tokenizer is not None:
        lengths = tokenizer(texts, truncation=False, return_length=True)["length"]
        if max(lengths) > encoder.max_seq_length:
            raise ValueError("An E5 query or RAPTOR node would be truncated")
    vectors = np.asarray(encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                        convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)
    if (vectors.ndim != 2 or vectors.shape[0] != len(texts) or not vectors.shape[1]
            or not np.isfinite(vectors).all() or not np.any(vectors, axis=1).all()):
        raise ValueError("E5 returned invalid RAPTOR embeddings")
    return vectors


def _partition(nodes, members, get_text, tokens, limit, dimension, threshold, depth=0):
    """Use official soft clustering, with a bounded split for oversized unsplittable clusters."""
    # BoundedClustering 为上游构建器调用这里。输入是一层的节点，输出可直接拼接送摘要的节点组。
    # 小样本绕过 UMAP/GMM。大样本交给上游做全局、局部软聚类，每个输入向量返回一个标签列表。
    if len(nodes) <= dimension + 1:
        groups = [nodes]
    else:
        embeddings = np.asarray([node.embeddings["e5"] for node in nodes])
        groups_by_label = defaultdict(list)
        # 向量矩阵第 i 行对应 nodes[i]，按行配回原节点，避免用值相同的向量误判节点身份。
        # 上游 GMM 将超过 threshold 的概率分量都视为归属，多个父节点因此可共享子节点。
        # 固定补丁会为无分量过阈值的向量保留最大概率标签，避免把来源从索引中漏掉。
        for node, labels in zip(nodes, members(embeddings, dim=dimension, threshold=threshold), strict=True):
            if not len(labels):
                raise ValueError("Official RAPTOR clustering lost a node; check the pinned patch")
            for label in labels:
                groups_by_label[label].append(node)
        # 按标签排序让下游父节点分配顺序固定。簇内保留输入顺序以稳定拼接文本。
        groups = [groups_by_label[label] for label in sorted(groups_by_label)]
    result = []
    for group in groups:
        if len(tokens.encode(get_text(group))) <= limit:
            result.append(group)
        elif dimension + 1 < len(group) < len(nodes) and depth < 5:
            # 过长簇只有在严格缩小、仍可聚类且未碰递归上限时才继续聚类。
            result.extend(_partition(group, members, get_text, tokens, limit, dimension, threshold, depth + 1))
        else:
            # 顺序打包保留每个节点。加入下一项超限就先提交当前组，单个节点超限则无法继续。
            current = []
            for node in group:
                if len(tokens.encode(get_text([node]))) > limit:
                    raise ValueError("A single RAPTOR node exceeds the cluster budget")
                if current and len(tokens.encode(get_text([*current, node]))) > limit:
                    result.append(current)
                    current = []
                current.append(node)
            result.append(current)
    return result


def _source_identity(messages):
    # 构建和检索器用同一算法核对顺序及字段。JSON 按键排序只消除字段顺序差异，保留消息排列。
    sources = source_messages(messages)
    domains = {domain for domain, _ in sources}
    if len(domains) != 1:
        raise ValueError("RAPTOR requires one domain per index")
    return domains.pop(), hashlib.sha256(json.dumps(list(sources.values()), ensure_ascii=False, sort_keys=True,
                                                    separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class RaptorNode:
    text: str
    layer: int
    children: tuple[int, ...]
    source_id: str | None


@dataclass
class RaptorTree:
    domain: str
    source_sha256: str
    config: RaptorConfig
    provenance: dict
    nodes: list[RaptorNode]
    vectors: np.ndarray

    def save(self, path):
        # 将节点、子边和来源身份与向量写入同一个 NPZ，再替换目标，避免读取半个缓存。
        path = Path(path)
        header = {"schema": 1, "upstream": UPSTREAM_COMMIT, "domain": self.domain,
                  "source_sha256": self.source_sha256, "config": asdict(self.config),
                  "provenance": self.provenance, "nodes": [asdict(node) for node in self.nodes]}
        payload = np.frombuffer(json.dumps(header, ensure_ascii=False, allow_nan=False).encode(), dtype=np.uint8)
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                np.savez(handle, manifest=payload, vectors=self.vectors)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                handle.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        # 检索入口从同一 NPZ 读回节点与向量。JSON 字节可直接还原节点，不执行 pickle 对象。
        with np.load(path, allow_pickle=False) as cache:
            manifest = json.loads(cache["manifest"].tobytes())
            vectors = cache["vectors"]
        if manifest.get("schema") != 1 or manifest.get("upstream") != UPSTREAM_COMMIT:
            raise ValueError("Unsupported RAPTOR cache manifest")
        nodes = [RaptorNode(row["text"], row["layer"], tuple(row["children"]), row["source_id"])
                 for row in manifest["nodes"]]
        return cls(manifest["domain"], manifest["source_sha256"], RaptorConfig(**manifest["config"]),
                   manifest["provenance"], nodes, vectors)


def build_raptor(messages, encoder, tokenizer, summarize, *, config=RaptorConfig(), provenance=None):
    """Use the pinned upstream cluster builder and provide SGMem-specific leaves and model hooks."""
    # build.py 提供公开语料、E5、Qwen tokenizer 和记账的摘要函数，此处返回与原语料摘要绑定的 RaptorTree。
    messages = list(messages)
    domain, digest = _source_identity(messages)
    from raptor import BaseEmbeddingModel, BaseSummarizationModel, ClusterTreeBuilder, ClusterTreeConfig, Node
    from raptor.cluster_utils import perform_clustering
    from raptor.utils import get_text

    tokens = _Tokens(tokenizer)
    embedding_lock = Lock()

    class E5Embedding(BaseEmbeddingModel):
        # 摘要可能并发生成，共享 E5 的编码调用用锁串行处理。
        def create_embedding(self, text):
            with embedding_lock:
                return _embeddings(encoder, ["passage: " + text], 64)[0]

    class Summarizer(BaseSummarizationModel):
        def summarize(self, context, max_tokens=config.summary_tokens):
            if len(tokens.encode(context)) > config.cluster_tokens:
                raise ValueError("RAPTOR summary exceeds the cluster token budget")
            summary = summarize(context, max_tokens)
            if not isinstance(summary, str) or not summary.strip() or len(tokens.encode(summary)) > max_tokens:
                raise ValueError("Local RAPTOR summarizer returned empty or over-budget content")
            return summary.strip()

    class BoundedClustering:
        @staticmethod
        def perform_clustering(nodes, embedding_model_name, reduction_dimension):
            if embedding_model_name != "e5":
                raise ValueError("RAPTOR clustering expects E5 node embeddings")
            return _partition(nodes, perform_clustering, get_text, tokens, config.cluster_tokens,
                              reduction_dimension, config.threshold)

    builder = ClusterTreeBuilder(ClusterTreeConfig(
        tokenizer=tokens, max_tokens=config.leaf_tokens, num_layers=config.max_layers,
        summarization_length=config.summary_tokens, summarization_model=Summarizer(),
        embedding_models={"e5": E5Embedding()}, cluster_embedding_model="e5",
        reduction_dimension=config.reduction_dimension, clustering_algorithm=BoundedClustering,
        threshold=config.threshold,
    ))
    # fragments[i]=(消息 ID, 连续片段)，第 i 个叶节点和向量第 i 行共用该下标。
    # 只有叶层可直接指向原消息。摘要节点保存子节点编号，可经多条路径回溯到相同叶子。
    fragments = [(message["id"], chunk) for message in messages
                 for chunk in tokens.split(_content(message), config.leaf_tokens)]
    vectors = _embeddings(encoder, ["passage: " + text for _, text in fragments], 64)
    leaves = {index: Node(text, index, set(), {"e5": vectors[index]})
              for index, (_, text) in enumerate(fragments)}
    all_nodes, layers = dict(leaves), {0: list(leaves.values())}
    # 上游在已有节点后为父节点分配编号。补丁在簇数未严格减少时终止，不继续生成无收缩的新层。
    builder.construct_tree(leaves, all_nodes, layers, use_multithreading=config.summary_workers > 1,
                           max_workers=config.summary_workers)
    # 按层与编号展平，配合从零连续的编号，让节点列表下标、向量行和 children 引用保持一致。
    nodes = [RaptorNode(node.text, layer, tuple(sorted(node.children)),
                        fragments[node.index][0] if layer == 0 else None)
             for layer, layer_nodes in sorted(layers.items()) for node in sorted(layer_nodes, key=lambda n: n.index)]
    return RaptorTree(domain, digest, config, provenance or {}, nodes,
                      np.asarray([all_nodes[index].embeddings["e5"] for index in range(len(nodes))], dtype=np.float32))


class RaptorRetriever:
    def __init__(self, messages, tree, encoder, tokenizer, *, leaf_only=False, batch_size=64):
        # 建库末尾与检索加载都走此入口，校验缓存绑定的消息包及节点关系，防止错误的来源投影。
        messages = list(messages)
        if _source_identity(messages) != (tree.domain, tree.source_sha256):
            raise ValueError("RAPTOR cache does not match the original source messages")
        self.messages, self.tree, self.encoder = messages, tree, encoder
        self.tokens, self.leaf_only, self.batch_size = _Tokens(tokenizer), leaf_only, batch_size
        self.leaves = []
        fragments = defaultdict(list)
        if (batch_size < 1 or tree.vectors.ndim != 2 or tree.vectors.shape[0] != len(tree.nodes)
                or not tree.vectors.shape[1] or not np.isfinite(tree.vectors).all()
                or not np.any(tree.vectors, axis=1).all()):
            raise ValueError("Invalid cached RAPTOR embeddings or batch size")
        for index, node in enumerate(tree.nodes):
            if not isinstance(node.text, str) or not node.text.strip():
                raise ValueError(f"Empty RAPTOR node {index}")
            if type(node.layer) is not int or not 0 <= node.layer <= tree.config.max_layers:
                raise ValueError(f"Invalid RAPTOR layer at node {index}")
            if node.layer == 0 and not node.children and isinstance(node.source_id, str):
                self.leaves.append(index)
                fragments[node.source_id].append(node.text)
            # 父节点只能引用更小编号且恰好低一层的孩子。逆序扫描时一定先处理父节点，再处理孩子。
            elif (node.layer == 0 or node.source_id is not None or not node.children
                    or any(type(child) is not int or not 0 <= child < index
                           or tree.nodes[child].layer != node.layer - 1 for child in node.children)):
                raise ValueError(f"Invalid RAPTOR children or source at node {index}")
        # 按叶子下标回拼并比较整张 ID→正文映射，可发现缺失、额外来源、截断或片段次序错误。
        if {source: "".join(chunks) for source, chunks in fragments.items()} != {
            message["id"]: _content(message) for message in messages
        }:
            raise ValueError("RAPTOR leaf provenance does not reconstruct the source messages")

    def _scores(self, query, asking_user_id):
        # 所有节点（叶子和摘要）都在同一个 E5 空间。N×d 矩阵乘 d 维查询向量得到 N 个原始余弦分数。
        query = f"{asking_user_id} {query}" if asking_user_id else query
        vector = _embeddings(self.encoder, ["query: " + query], self.batch_size)[0]
        if vector.size != self.tree.vectors.shape[1]:
            raise ValueError("RAPTOR query and cached embeddings have different dimensions")
        scores = self.tree.vectors @ vector
        if not np.isfinite(scores).all():
            raise ValueError("RAPTOR similarities are not finite")
        return scores

    def _descendants(self, index):
        # 原生结果用 DFS 从节点找来源。visited 防止沿多父路径重复遍历子树，sources 去重同一原消息的多个叶片。
        stack, visited, sources = [index], set(), set()
        while stack:
            child = stack.pop()
            if child in visited:
                continue
            visited.add(child)
            node = self.tree.nodes[child]
            if node.source_id is None:
                stack.extend(node.children)
            else:
                sources.add(node.source_id)
        return sorted(sources)

    def retrieve_nodes(self, query, top_k, *, asking_user_id=None, max_context_tokens=3500):
        """Return native nodes, with None requesting candidates before context budgeting."""
        # 原生通道直接返回节点分数和可回溯的后代来源。共用 QA 对照传 None 后再统一计预算。
        if top_k <= 0 or (max_context_tokens is not None and max_context_tokens <= 0):
            raise ValueError("Positive native RAPTOR top-k and token budget are required")
        scores = self._scores(query, asking_user_id)
        indices = np.asarray(self.leaves) if self.leaf_only else np.arange(len(scores))
        hits, texts = [], []
        for index in indices[np.argsort(-scores[indices], kind="stable")[:top_k]]:
            node = self.tree.nodes[index]
            if max_context_tokens is not None:
                texts.append(node.text)
                if len(self.tokens.encode("\n\n".join(texts))) > max_context_tokens:
                    break
            hits.append({"node_id": int(index), "layer": node.layer, "text": node.text,
                         "children": list(node.children), "source_ids": self._descendants(int(index)),
                         "score": float(scores[index])})
        return hits

    def retrieve(self, query, top_k, *, asking_user_id=None):
        """Propagate summary similarities down the DAG and return unique original messages."""
        # PairedMemoryRetriever 的主比较入口。输出基准消息及获胜摘要/叶片，供候选重排与问答定位。
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        scores = self._scores(query, asking_user_id)
        # best[i] 存当前最强证据的节点编号，初始指向自己。leaf_only 保留这个初始映射。
        best = list(range(len(scores)))
        if not self.leaf_only:
            for index in reversed(range(len(best))):
                # 由于父编号大于子编号，处理 index 时已汇总其所有祖先的最高分。
                winner = best[index]
                for child in self.tree.nodes[index].children:
                    # 传播原始获胜节点，方便回溯到真正贡献分数的层。分数相同时较小节点 ID 优先。
                    if (scores[winner], -winner) > (scores[best[child]], -best[child]):
                        best[child] = winner
        # 同一原消息可能有多个叶片，依次比较传播分数、叶子直接分数与负叶子编号，取一个代表。
        evidence = {}
        for leaf in self.leaves:
            source = self.tree.nodes[leaf].source_id
            candidate = float(scores[best[leaf]]), float(scores[leaf]), -leaf
            if source not in evidence or candidate > evidence[source]:
                evidence[source] = candidate
        # 消息间只比较前两个分数。若两者都相同，稳定排序沿用原消息顺序，叶子编号只给消息内选证据。
        ranked = sorted(self.messages, key=lambda message: evidence[message["id"]][:2], reverse=True)[:top_k]
        hits = []
        for message in ranked:
            score, direct_score, negative_leaf = evidence[message["id"]]
            leaf, winner = -negative_leaf, best[-negative_leaf]
            hits.append({"message": message, "score": score,
                         "trace": {"node_id": winner, "layer": self.tree.nodes[winner].layer,
                                   "leaf_id": leaf, "leaf_score": direct_score}})
        return hits
