"""Rank propositions and project hits to their original messages."""

import json
import re
from itertools import accumulate

import numpy as np

from sgmem.core.embeddings import E5Embedder, load_frozen_e5
from sgmem.core.io import read_complete_manifest, read_jsonl
from sgmem.core.text import content_text
from sgmem.memory.schema import source_digest, source_messages
from sgmem.methods.densex.extraction import index_records

SENTENCE_END = re.compile(r"[.!?]+[\"”'’)\]]*(?=\s|$)")
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "fig", "dept", "e.g", "i.e"}


def sentence_records(messages):
    """Produce deterministic sentence units with the same parent IDs as Dense X."""
    records = []
    for message in messages:
        text = content_text(message)
        start, units = 0, []
        for boundary in SENTENCE_END.finditer(text):
            stem = re.search(r"[a-zA-Z]+(?:\.[a-zA-Z]+)*$", text[start : boundary.start()])
            word = stem[0] if stem else ""
            if boundary[0] == "." and (
                word.lower() in ABBREVIATIONS or re.fullmatch(r"(?:[A-Z]\.)*[A-Z]", word)
            ):
                continue
            units.append(text[start : boundary.end()].strip())
            start = boundary.end()
        units.append(text[start:].strip())
        units = list(dict.fromkeys(unit for unit in units if unit))
        records.append(
            {
                "domain": message["domain"],
                "message_id": message["id"],
                "source_sha256": source_digest(message),
                "units": units,
                "status": "ok",
                "reason": None,
                "raw_output": json.dumps(units, ensure_ascii=False),
                "input_tokens": 0,
                "tokenized_input_tokens": 0,
                "output_tokens": 0,
                "seconds": 0,
            }
        )
    return records


class PropositionRetriever:
    """Rank each source by its best proposition similarity before taking top-k."""

    def __init__(self, messages, records, encoder, batch_size=64):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        sources = source_messages(messages)
        if len({domain for domain, _ in sources}) != 1:
            raise ValueError("Proposition retrieval requires one domain per index")
        indexed = index_records(sources, records)
        self.messages = list(sources.values())
        self.records = [indexed[key] for key in sources]
        self.offsets = np.asarray([0, *accumulate(len(record["units"]) for record in self.records)])
        self.embedder = E5Embedder(encoder, batch_size)
        self.vectors = self.embedder.passages(unit for record in self.records for unit in record["units"])

    def _scores(self, query, top_k, asking_user_id):
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        vector = self.embedder.query(query, asking_user_id)
        if vector.size != self.vectors.shape[1]:
            raise ValueError("Query and proposition embedding sizes differ")
        scores = self.vectors @ vector
        if not np.isfinite(scores).all():
            raise ValueError("Proposition similarities are not finite")
        return scores

    def retrieve(self, query, top_k, *, asking_user_id=None):
        scores = self._scores(query, top_k, asking_user_id)
        parent_scores = np.maximum.reduceat(scores, self.offsets[:-1])
        hits = []
        # 取负数后升排即降分排序。stable 使父消息同分时保持输入顺序。段内 argmax 同分取首个命题。
        for index in np.argsort(-parent_scores, kind="stable")[:top_k]:
            start, end = self.offsets[index : index + 2]
            ordinal = int(np.argmax(scores[start:end]))
            record = self.records[index]
            hits.append(
                {
                    "message": self.messages[index],
                    "score": float(parent_scores[index]),
                    "winning_unit": {
                        "ordinal": ordinal,
                        "text": record["units"][ordinal],
                        "status": record["status"],
                    },
                }
            )
        return hits

    def retrieve_native(self, query, top_k, *, asking_user_id=None):
        """Rank individual proposition units with their original-message provenance."""
        scores = self._scores(query, top_k, asking_user_id)
        hits = []
        for position in np.argsort(-scores, kind="stable")[:top_k]:
            parent = np.searchsorted(self.offsets, position, side="right") - 1
            ordinal = int(position - self.offsets[parent])
            message_id = self.messages[parent]["id"]
            hits.append(
                {
                    "unit_id": f"{message_id}:{ordinal}",
                    "text": self.records[parent]["units"][ordinal],
                    "score": float(scores[position]),
                    "source_ids": [message_id],
                }
            )
        return hits


def load_retriever(args, messages, index):
    origin = {"path": str(index)} if index is not None else {}
    domain = messages[0]["domain"]
    encoder, embedding = load_frozen_e5(args.embedding_path, args.embedding_revision)
    models = {"embedding": embedding}
    if args.method == "densex-sentences":
        local_records = sentence_records(messages)
        origin = {
            "units": "deterministic_sentences",
            "unit_count": sum(len(r["units"]) for r in local_records),
            "model_extraction_calls": 0,
        }
    else:
        state, checksum = read_complete_manifest(index / "manifest.json")
        records, rows_sha = read_jsonl(index / "propositions.jsonl", with_digest=True)
        local_records = [record for record in records if record["domain"] == domain]
        origin.update(manifest_sha256=checksum, rows_sha256=rows_sha, identity=state["identity"])
    return PropositionRetriever(messages, local_records, encoder), origin, models
