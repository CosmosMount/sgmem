"""Validate and serialize LightMem snapshots and their source lineage."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from sgmem.core.constants import E5_WEIGHTS
from sgmem.core.io import (
    file_sha256,
)

UPSTREAM_COMMIT = "80211869f55e9c2276a7e7f564356d6cb03b7d8c"
DIMENSIONS = 384
E5_MAX_TOKENS = 512
E5_LENGTH_POLICY = "lossless_passage_chunks_token_weighted_mean_512"
SLEEP_TIME_POLICY = "strictly_later_source_instant_utc"
SLEEP_RESPONSE_POLICY = "single_evidence_revision_retain_target_at_1024_chars"
SLEEP_MAX_SOURCES = 10
SOURCE_FIELDS = {
    "domain",
    "group",
    "id",
    "content",
    "speaker",
    "timestamp",
    "role",
    "reply_to",
    "phase_name",
    "topic",
}
STAGES = ("pre", "post")


def snapshot_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def source_instant(timestamp):
    # Interpret benchmark timestamps without a timezone as UTC.
    if timestamp.endswith("Z"):
        timestamp = timestamp[:-1] + "+00:00"
    instant = datetime.fromisoformat(timestamp)
    return (
        instant.replace(tzinfo=timezone.utc) if instant.tzinfo is None else instant.astimezone(timezone.utc)
    )


def normalize_sources(messages):
    rows = []
    seen = set()
    for row in messages:
        if not isinstance(row, dict) or set(row) != SOURCE_FIELDS:
            raise ValueError("LightMem input must be a normalized, label-free message pack")
        for key in ("domain", "group", "id", "content", "timestamp"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"Missing LightMem message field: {key}")
        try:
            source_instant(row["timestamp"])
        except ValueError as exc:
            raise ValueError(f"Invalid source timestamp for {row['id']}") from exc
        if any(
            value is not None and not isinstance(value, str)
            for key, value in row.items()
            if key in {"speaker", "role", "reply_to", "phase_name", "topic"}
        ):
            raise ValueError(f"Invalid source metadata for {row['id']}")
        key = row["domain"], row["id"]
        if key in seen:
            raise ValueError(f"Duplicate source ID: {key}")
        seen.add(key)
        rows.append(dict(row))
    if not rows:
        raise ValueError("LightMem requires source messages")
    return sorted(
        rows, key=lambda row: (row["domain"], row["group"], source_instant(row["timestamp"]), row["id"])
    )


def point_sources(point, channel):
    identity, payload = point.get("id"), point.get("payload", {})
    anchor = payload.get("anchor_dia_id")
    sources = payload.get("source_ids")
    if (
        not isinstance(identity, str)
        or not identity
        or not isinstance(anchor, str)
        or not isinstance(sources, list)
        or not sources
        or sources[0] != anchor
        or any(not isinstance(source, str) or source not in channel for source in sources)
        or len(sources) != len(set(sources))
    ):
        raise ValueError(f"Invalid LightMem source lineage for entry {identity}")
    memory = payload.get("memory")
    if not isinstance(memory, str) or not memory.strip():
        raise ValueError(f"Missing factual content in LightMem entry {identity}")
    return sources


def check_updates(pre, post, events):
    source = {row["id"]: row for row in pre}
    surviving = {row["id"]: row for row in post}
    by_target = {event["target"]: event for event in events}
    if (
        len(source) != len(pre)
        or len(surviving) != len(post)
        or len(by_target) != len(events)
        or not surviving.keys() <= source.keys()
        or not by_target.keys() <= source.keys()
    ):
        raise RuntimeError("Inconsistent LightMem update IDs")
    for identity, event in by_target.items():
        candidates = event["candidates"]
        if (
            event["action"] not in ("update", "delete", "ignore")
            or event["source_ids"] != source[identity]["source_ids"]
            or not candidates
            or identity in candidates
            or len(candidates) != len(set(candidates))
            or any(candidate not in source for candidate in candidates)
            or event["candidate_source_ids"] != [source[candidate]["source_ids"] for candidate in candidates]
        ):
            raise RuntimeError(f"Invalid LightMem update inputs for {identity}")
        if "selected_candidate" in event and event["selected_candidate"] not in candidates:
            raise RuntimeError(f"LightMem selected evidence is outside the candidates for {identity}")
        if "revision_rejected" in event and (
            event["revision_rejected"] != "length_limit"
            or event["action"] != "ignore"
            or event.get("relation") != "refinement"
            or event.get("selected_candidate") not in candidates
        ):
            raise RuntimeError(f"Invalid LightMem rejected revision for {identity}")
        target_time = source_instant(source[identity]["time_stamp"])
        if any(source_instant(source[candidate]["time_stamp"]) <= target_time for candidate in candidates):
            raise RuntimeError(f"LightMem sleep candidate is not strictly newer than {identity}")
    for identity, row in source.items():
        event = by_target.get(identity)
        actual = surviving.get(identity)
        if event is None or event["action"] == "ignore":
            if actual != row:
                raise RuntimeError(f"Unexpected change to LightMem entry {identity}")
            continue
        if event["action"] == "delete":
            if actual is not None:
                raise RuntimeError(f"LightMem deletion did not remove {identity}")
            continue
        evidence = (
            [source[event["selected_candidate"]]["source_ids"]]
            if "selected_candidate" in event
            else event["candidate_source_ids"]
        )
        expected = list(dict.fromkeys(item for items in [row["source_ids"], *evidence] for item in items))
        if actual is None or actual["source_ids"] != expected:
            raise RuntimeError(f"LightMem did not record update provenance for {identity}")


def read_group(path, domain, group):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        matrices = {stage: saved[f"{stage}_vectors"] for stage in STAGES}
    if (metadata["domain"], metadata["group"]) != (domain, group):
        raise ValueError(f"Wrong LightMem channel identity in {path}")
    for stage, matrix in matrices.items():
        if matrix.shape != (len(metadata[stage]), DIMENSIONS) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid LightMem {stage} array in {path}")
    check_updates(metadata["pre"], metadata["post"], metadata["updates"])
    return metadata, matrices


def local_model_path(path):
    path = Path(path).resolve()
    if not (path / "config.json").is_file():
        raise ValueError(f"Expected a local model directory: {path}")
    return path


def verify_e5(path):
    path = local_model_path(path)
    if file_sha256(path / "model.safetensors") != E5_WEIGHTS:
        raise ValueError("LightMem E5 weights differ from the frozen E5-small-v2 comparator")
    return path
