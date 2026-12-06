"""Persist RAPTOR trees and their original-source identity."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sgmem.core.io import write_npz_atomic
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
