"""Retrieve RAPTOR nodes and project scores to source messages."""

from collections import defaultdict

import numpy as np

from sgmem.core.embeddings import E5Embedder, load_frozen_e5
from sgmem.core.io import (
    file_sha256,
    model_fingerprint,
    require_local_model,
)
from sgmem.core.text import content_text
from sgmem.methods.raptor.tree import RaptorTree, source_identity


class RaptorRetriever:
    def __init__(self, messages, tree, encoder, *, leaf_only=False, batch_size=64):
        messages = list(messages)
        if source_identity(messages) != (tree.domain, tree.source_sha256):
            raise ValueError("RAPTOR cache does not match the original source messages")
        self.messages, self.tree = messages, tree
        self.embedder = E5Embedder(encoder, batch_size, reject_truncation=True)
        self.leaf_only = leaf_only
        self.leaves = []
        fragments = defaultdict(list)
        if (
            batch_size < 1
            or tree.vectors.ndim != 2
            or tree.vectors.shape[0] != len(tree.nodes)
            or not tree.vectors.shape[1]
            or not np.isfinite(tree.vectors).all()
            or not np.any(tree.vectors, axis=1).all()
        ):
            raise ValueError("Invalid cached RAPTOR embeddings or batch size")
        for index, node in enumerate(tree.nodes):
            if not isinstance(node.text, str) or not node.text.strip():
                raise ValueError(f"Empty RAPTOR node {index}")
            if type(node.layer) is not int or not 0 <= node.layer <= tree.config.max_layers:
                raise ValueError(f"Invalid RAPTOR layer at node {index}")
            if node.layer == 0 and not node.children and isinstance(node.source_id, str):
                self.leaves.append(index)
                fragments[node.source_id].append(node.text)
            elif (
                node.layer == 0
                or node.source_id is not None
                or not node.children
                or any(
                    type(child) is not int
                    or not 0 <= child < index
                    or tree.nodes[child].layer != node.layer - 1
                    for child in node.children
                )
            ):
                raise ValueError(f"Invalid RAPTOR children or source at node {index}")
        if {source: "".join(chunks) for source, chunks in fragments.items()} != {
            message["id"]: content_text(message) for message in messages
        }:
            raise ValueError("RAPTOR leaf provenance does not reconstruct the source messages")

    def _scores(self, query, asking_user_id):
        vector = self.embedder.query(query, asking_user_id)
        if vector.size != self.tree.vectors.shape[1]:
            raise ValueError("RAPTOR query and cached embeddings have different dimensions")
        scores = self.tree.vectors @ vector
        if not np.isfinite(scores).all():
            raise ValueError("RAPTOR similarities are not finite")
        return scores

    def _descendants(self, index):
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

    def retrieve_native(self, query, top_k, *, asking_user_id=None):
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        scores = self._scores(query, asking_user_id)
        indices = np.asarray(self.leaves) if self.leaf_only else np.arange(len(scores))
        return [
            {
                "unit_id": int(index),
                "layer": self.tree.nodes[index].layer,
                "text": self.tree.nodes[index].text,
                "children": list(self.tree.nodes[index].children),
                "source_ids": self._descendants(int(index)),
                "score": float(scores[index]),
            }
            for index in indices[np.argsort(-scores[indices], kind="stable")[:top_k]]
        ]

    def retrieve(self, query, top_k, *, asking_user_id=None):
        """Propagate summary similarities down the DAG and return unique original messages."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        scores = self._scores(query, asking_user_id)
        best = list(range(len(scores)))
        if not self.leaf_only:
            for index in reversed(range(len(best))):
                winner = best[index]
                for child in self.tree.nodes[index].children:
                    if (scores[winner], -winner) > (scores[best[child]], -best[child]):
                        best[child] = winner
        evidence = {}
        for leaf in self.leaves:
            source = self.tree.nodes[leaf].source_id
            candidate = float(scores[best[leaf]]), float(scores[leaf]), -leaf
            if source not in evidence or candidate > evidence[source]:
                evidence[source] = candidate
        ranked = sorted(self.messages, key=lambda message: evidence[message["id"]][:2], reverse=True)[:top_k]
        hits = []
        for message in ranked:
            score, direct_score, negative_leaf = evidence[message["id"]]
            leaf, winner = -negative_leaf, best[-negative_leaf]
            hits.append(
                {
                    "message": message,
                    "score": score,
                    "trace": {
                        "node_id": winner,
                        "layer": self.tree.nodes[winner].layer,
                        "leaf_id": leaf,
                        "leaf_score": direct_score,
                    },
                }
            )
        return hits


def load_retriever(args, messages, index):
    origin = {"path": str(index)} if index is not None else {}
    encoder, embedding = load_frozen_e5(args.embedding_path, args.embedding_revision)
    models = {"embedding": embedding}
    embedding_files = embedding["files_sha256"]
    tokenizer_path = require_local_model(args.qa_tokenizer, args.tokenizer_revision, "Qwen tokenizer")
    tokenizer_files = model_fingerprint(tokenizer_path, {".json", ".model", ".txt", ".jinja"})
    if "tokenizer.json" not in tokenizer_files:
        raise ValueError(f"No Qwen fast tokenizer found: {tokenizer_path}")
    tree = RaptorTree.load(index)
    for name, value in (
        ("embedding_revision", args.embedding_revision),
        ("tokenizer_revision", args.tokenizer_revision),
        ("embedding_files_sha256", embedding_files),
        ("tokenizer_files_sha256", tokenizer_files),
    ):
        if tree.provenance.get(name) != value:
            raise ValueError(f"RAPTOR cache was built with a different or unspecified {name}")
    models["tokenizer"] = {
        "path": str(tokenizer_path),
        "revision": args.tokenizer_revision,
        "files_sha256": tokenizer_files,
    }
    leaf_only = args.method == "raptor-leaf"
    retriever = RaptorRetriever(messages, tree, encoder, leaf_only=leaf_only)
    return (
        retriever,
        {**origin, "sha256": file_sha256(index), "provenance": tree.provenance, "leaf_only": leaf_only},
        models,
    )
