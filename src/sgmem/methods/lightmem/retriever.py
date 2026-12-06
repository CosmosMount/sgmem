"""Load completed LightMem snapshots and rank entries or source messages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from sgmem.core.io import (
    read_complete_manifest,
)
from sgmem.core.text import format_query
from sgmem.methods.lightmem.encoder import E5Encoder
from sgmem.methods.lightmem.snapshot import (
    DIMENSIONS,
    E5_LENGTH_POLICY,
    SLEEP_TIME_POLICY,
    STAGES,
    read_group,
    verify_e5,
)


class LightMemIndex:
    """Domain-wide cosine ranking over a complete LightMem memory snapshot."""

    def __init__(self, entries, vectors, messages, encoder):
        self.entries, self.vectors, self.messages, self.encoder = entries, vectors, messages, encoder
        if len({entry["id"] for entry in entries}) != len(entries):
            raise ValueError("Duplicate LightMem IDs in the domain snapshot")

    @classmethod
    def load(cls, path, domain, *, stage="post", encoder=None, device="cpu"):
        if stage not in STAGES:
            raise ValueError(f"Unknown LightMem snapshot: {stage}")
        path = Path(path)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            raise ValueError("LightMem index is incomplete")
        policy = manifest["protocol"]
        if (
            policy.get("e5_length_policy") != E5_LENGTH_POLICY
            or policy.get("sleep_time_policy") != SLEEP_TIME_POLICY
        ):
            raise ValueError("Rebuild this LightMem index with the current encoding and sleep time policies")
        source_bytes = (path / "sources.jsonl").read_bytes()
        if hashlib.sha256(source_bytes).hexdigest() != manifest["sources_sha256"]:
            raise ValueError("LightMem source sidecar changed")
        rows = [row for row in map(json.loads, source_bytes.splitlines()) if row["domain"] == domain]
        messages = {row["id"]: row for row in rows}
        entries = []
        vectors = []
        for item in manifest["groups"]:
            if item["domain"] != domain:
                continue
            group = item["group"]
            metadata, matrices = read_group(path / item["file"], domain, group)
            for entry in metadata[stage]:
                parent = messages.get(entry["anchor_dia_id"])
                if (
                    parent is None
                    or parent["group"] != group
                    or parent["timestamp"] != entry["time_stamp"]
                    or parent["speaker"] != entry["speaker_id"]
                    or entry["domain"] != domain
                    or not entry["source_ids"]
                    or entry["source_ids"][0] != parent["id"]
                    or len(set(entry["source_ids"])) != len(entry["source_ids"])
                    or any(messages.get(source, {}).get("group") != group for source in entry["source_ids"])
                ):
                    raise ValueError(f"Invalid projected LightMem source for {entry['id']}")
            entries.extend(metadata[stage])
            vectors.append(matrices[stage])
        if not messages or not vectors:
            raise ValueError(f"LightMem index has no channel for {domain}")
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            model_path = verify_e5(manifest["protocol"]["embedding_model"])
            encoder = E5Encoder(SentenceTransformer(str(model_path), device=device, local_files_only=True))
        return cls(entries, np.vstack(vectors), messages, encoder)

    def _rank(self, query, asking_user_id):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("A nonempty LightMem query is required")
        text = format_query(query, asking_user_id)
        vector = np.asarray(self.encoder.query(text), dtype=np.float32)
        if vector.shape != (DIMENSIONS,) or not np.isfinite(vector).all():
            raise ValueError("Invalid E5 query embedding")
        # M×384 的事实矩阵乘 384 维查询向量得到 M 个余弦分数，使用记忆 ID 打破完全同分。
        scores = self.vectors @ vector
        order = sorted(range(len(scores)), key=lambda pos: (-float(scores[pos]), self.entries[pos]["id"]))
        return scores, order

    def retrieve(self, query, top_k, *, asking_user_id=None):
        """Rank distinct original messages by their best scoring memory entry."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        scores, order = self._rank(query, asking_user_id)
        hits = []
        seen = set()
        for pos in order:
            entry = self.entries[pos]
            # 同一事实的多个来源继承相同分数，并按锚点、证据来源的顺序出榜。
            for source in entry["source_ids"]:
                if source in seen:
                    continue
                hits.append(
                    {
                        "message": self.messages[source],
                        "score": float(scores[pos]),
                        "unit_id": entry["id"],
                    }
                )
                seen.add(source)
                if len(hits) == top_k:
                    return hits
        raise ValueError(f"LightMem found {len(hits)} unique original messages, fewer than top_k={top_k}")

    def retrieve_native(self, query, top_k, *, asking_user_id=None):
        """Return factual entries and their source IDs for the native context track."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        scores, order = self._rank(query, asking_user_id)
        hits = []
        for position in order[:top_k]:
            entry = self.entries[position]
            hits.append(
                {
                    "unit_id": entry["id"],
                    "text": entry["text"],
                    "source_ids": list(entry["source_ids"]),
                    "anchor_dia_id": entry["anchor_dia_id"],
                    "score": float(scores[position]),
                }
            )
        return hits


def load_retriever(args, messages, index):
    origin = {"path": str(index)} if index is not None else {}
    domain = messages[0]["domain"]
    state, checksum = read_complete_manifest(index / "manifest.json")
    stage = "pre" if args.method == "lightmem-pre" else "post"
    retriever = LightMemIndex.load(index, domain, stage=stage, device="cpu")
    if retriever.messages != {message["id"]: message for message in messages}:
        raise ValueError("LightMem index source pack differs from the supplied domain corpus")
    return (
        retriever,
        {**origin, "manifest_sha256": checksum, "protocol": state["protocol"], "stage": stage},
        {},
    )
