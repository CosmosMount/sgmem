"""Build and persist RAPTOR trees over original messages."""

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from sgmem.core.embeddings import E5Embedder, split_by_tokens
from sgmem.core.io import write_npz_atomic
from sgmem.core.text import content_text
from sgmem.memory.schema import source_messages

UPSTREAM_COMMIT = "7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767"


@dataclass(frozen=True)
class RaptorConfig:
    leaf_tokens: int = 100
    summary_tokens: int = 256
    max_layers: int = 5
    cluster_tokens: int = 3500
    reduction_dimension: int = 10
    threshold: float = 0.1
    summary_workers: int = 1

    def __post_init__(self):
        integers = (
            self.leaf_tokens,
            self.summary_tokens,
            self.max_layers,
            self.cluster_tokens,
            self.reduction_dimension,
            self.summary_workers,
        )
        if any(type(value) is not int or value < 1 for value in integers) or self.reduction_dimension < 2:
            raise ValueError(
                "Positive RAPTOR size limits and a reduction dimension of at least two are required"
            )
        if self.cluster_tokens < max(self.leaf_tokens, self.summary_tokens) or not 0 < self.threshold < 1:
            raise ValueError(
                "Cluster budget must fit one node, with a probability threshold between zero and one"
            )


def source_identity(messages):
    sources = source_messages(messages)
    domains = {domain for domain, _ in sources}
    if len(domains) != 1:
        raise ValueError("RAPTOR requires one domain per index")
    return domains.pop(), hashlib.sha256(
        json.dumps(list(sources.values()), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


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
        path = Path(path)
        header = {
            "schema": 1,
            "upstream": UPSTREAM_COMMIT,
            "domain": self.domain,
            "source_sha256": self.source_sha256,
            "config": asdict(self.config),
            "provenance": self.provenance,
            "nodes": [asdict(node) for node in self.nodes],
        }
        payload = np.frombuffer(
            json.dumps(header, ensure_ascii=False, allow_nan=False).encode(), dtype=np.uint8
        )
        write_npz_atomic(path, manifest=payload, vectors=self.vectors)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as cache:
            manifest = json.loads(cache["manifest"].tobytes())
            vectors = cache["vectors"]
        if manifest.get("schema") != 1 or manifest.get("upstream") != UPSTREAM_COMMIT:
            raise ValueError("Unsupported RAPTOR cache manifest")
        nodes = [
            RaptorNode(row["text"], row["layer"], tuple(row["children"]), row["source_id"])
            for row in manifest["nodes"]
        ]
        return cls(
            manifest["domain"],
            manifest["source_sha256"],
            RaptorConfig(**manifest["config"]),
            manifest["provenance"],
            nodes,
            vectors,
        )


class _Tokens:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False, truncation=False)

    def split(self, text, limit):
        return split_by_tokens(self.tokenizer, text, limit)


def _cluster_labels(embeddings, dimension, threshold):
    """Follow the pinned RAPTOR global/local UMAP and GMM clustering."""
    from sklearn.mixture import GaussianMixture
    from umap import UMAP

    def reduce(vectors, neighbors):
        return UMAP(
            n_neighbors=neighbors, n_components=dimension, metric="cosine", random_state=224
        ).fit_transform(vectors)

    def assign(vectors):
        candidates = range(1, min(50, len(vectors)))
        count = min(
            candidates,
            key=lambda n: GaussianMixture(n_components=n, random_state=224).fit(vectors).bic(vectors),
        )
        probabilities = (
            GaussianMixture(n_components=count, random_state=0).fit(vectors).predict_proba(vectors)
        )
        labels = []
        for row in probabilities:
            chosen = np.flatnonzero(row > threshold)
            labels.append(chosen if chosen.size else [int(np.argmax(row))])
        return labels, count

    global_labels, count = assign(reduce(embeddings, max(2, int((len(embeddings) - 1) ** 0.5))))
    labels = [[] for _ in embeddings]
    offset = 0
    for cluster in range(count):
        indices = np.flatnonzero([cluster in row for row in global_labels])
        if not indices.size:
            continue
        if indices.size <= dimension + 1:
            local_labels, local_count = [[0]] * len(indices), 1
        else:
            local_labels, local_count = assign(reduce(embeddings[indices], 10))
        for index, row in zip(indices, local_labels, strict=True):
            labels[index].extend(offset + label for label in row)
        offset += local_count
    return labels


def _cluster_text(nodes, indices):
    return "".join(" ".join(nodes[index].text.splitlines()) + "\n\n" for index in indices)


def _partition(indices, nodes, vectors, tokens, limit, dimension, threshold, depth=0):
    """Use official soft clustering, with a bounded split for oversized unsplittable clusters."""
    if len(indices) <= dimension + 1:
        groups = [indices]
    else:
        groups_by_label = defaultdict(list)
        for index, labels in zip(
            indices,
            _cluster_labels(np.asarray([vectors[i] for i in indices]), dimension, threshold),
            strict=True,
        ):
            for label in labels:
                groups_by_label[label].append(index)
        groups = [groups_by_label[label] for label in sorted(groups_by_label)]
    result = []
    for group in groups:
        if len(tokens.encode(_cluster_text(nodes, group))) <= limit:
            result.append(group)
        elif dimension + 1 < len(group) < len(indices) and depth < 5:
            # 过长簇只有在严格缩小、仍可聚类且未碰递归上限时才继续聚类。
            result.extend(_partition(group, nodes, vectors, tokens, limit, dimension, threshold, depth + 1))
        else:
            current = []
            for node in group:
                if len(tokens.encode(_cluster_text(nodes, [node]))) > limit:
                    raise ValueError("A single RAPTOR node exceeds the cluster budget")
                if current and len(tokens.encode(_cluster_text(nodes, [*current, node]))) > limit:
                    result.append(current)
                    current = []
                current.append(node)
            result.append(current)
    return result


def build_raptor(messages, encoder, tokenizer, summarize, *, config=RaptorConfig(), provenance=None):
    """Build a bounded RAPTOR tree whose leaves reconstruct the source messages."""
    messages = list(messages)
    domain, digest = source_identity(messages)
    tokens = _Tokens(tokenizer)
    embedder = E5Embedder(encoder, reject_truncation=True)
    embedding_lock = Lock()

    def summarize_cluster(cluster, layer):
        context = _cluster_text(nodes, cluster)
        summary = summarize(context, config.summary_tokens)
        if (
            not isinstance(summary, str)
            or not summary.strip()
            or len(tokens.encode(summary)) > config.summary_tokens
        ):
            raise ValueError("Local RAPTOR summarizer returned empty or over-budget content")
        summary = summary.strip()
        with embedding_lock:
            vector = embedder.passages([summary])[0]
        return RaptorNode(summary, layer, tuple(sorted(cluster)), None), vector

    fragments = [
        (message["id"], chunk)
        for message in messages
        for chunk in tokens.split(content_text(message), config.leaf_tokens)
    ]
    nodes = [RaptorNode(chunk, 0, (), source) for source, chunk in fragments]
    vectors = list(embedder.passages(chunk for _, chunk in fragments))
    current = list(range(len(nodes)))
    for layer in range(1, config.max_layers + 1):
        if len(current) <= config.reduction_dimension + 1:
            break
        clusters = _partition(
            current,
            nodes,
            vectors,
            tokens,
            config.cluster_tokens,
            config.reduction_dimension,
            config.threshold,
        )
        if not 0 < len(clusters) < len(current):
            break
        if config.summary_workers == 1:
            parents = [summarize_cluster(cluster, layer) for cluster in clusters]
        else:
            with ThreadPoolExecutor(max_workers=config.summary_workers) as pool:
                futures = {
                    pool.submit(summarize_cluster, cluster, layer): i for i, cluster in enumerate(clusters)
                }
                parents = [None] * len(clusters)
                try:
                    for future in as_completed(futures):
                        parents[futures[future]] = future.result()
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        current = list(range(len(nodes), len(nodes) + len(parents)))
        for node, vector in parents:
            nodes.append(node)
            vectors.append(vector)
    return RaptorTree(domain, digest, config, provenance or {}, nodes, np.asarray(vectors, dtype=np.float32))
