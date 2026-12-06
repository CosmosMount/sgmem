"""Build and apply LightMem's strictly time-ordered offline updates."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from sgmem.methods.lightmem.snapshot import SLEEP_MAX_SOURCES


def build_update_queues(store, *, top_k=20, keep_top_n=10, workers=5):
    """Find earlier neighbors and store each entry's queue before any update."""
    write_lock = Lock()

    def build_queue(entry):
        timestamp = entry["payload"].get("float_time_stamp")
        vector = entry.get("vector")
        if timestamp is None or vector is None:
            return
        hits = store.search(
            query_vector=vector,
            limit=top_k,
            filters={"float_time_stamp": {"lt": timestamp}},
        )
        neighbors = sorted(
            (hit for hit in hits if hit["id"] != entry["id"]),
            key=lambda hit: hit["score"],
            reverse=True,
        )[:keep_top_n]
        queue = [{"id": hit["id"], "score": hit["score"]} for hit in neighbors]
        with write_lock:
            store.update(
                vector_id=entry["id"], vector=vector, payload={**entry["payload"], "update_queue": queue}
            )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(build_queue, store.get_all()))


def apply_sleep_updates(memory, score_threshold, *, workers=5):
    store = memory.embedding_retriever
    entries = store.get_all()
    sources_by_target = defaultdict(list)
    for source in entries:
        for edge in source["payload"].get("update_queue", []) or []:
            if edge["score"] >= score_threshold:
                sources_by_target[edge["id"]].append((edge["score"], source))

    write_lock = Lock()

    def update(entry):
        ranked = sorted(
            sources_by_target.get(entry["id"], ()),
            key=lambda pair: (-pair[0], -pair[1]["payload"]["float_time_stamp"], pair[1]["id"]),
        )
        candidates = [source for _, source in ranked[:SLEEP_MAX_SOURCES]]
        if not candidates:
            return None
        result = memory.manager.review_update(entry, candidates)
        if result["action"] == "delete":
            with write_lock:
                store.delete(entry["id"])
        elif result["action"] == "update":
            selected = candidates[result["selected_candidate_index"]]
            sources = list(dict.fromkeys(entry["payload"]["source_ids"] + selected["payload"]["source_ids"]))
            text = result["new_memory"]
            payload = {**entry["payload"], "memory": text, "source_ids": sources}
            vector = memory.text_embedder.embed(text)
            with write_lock:
                store.update(vector_id=entry["id"], vector=vector, payload=payload)
        return result["usage"]

    totals = Counter()
    token_fields = ("prompt_tokens", "completion_tokens", "total_tokens")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for usage in pool.map(update, entries):
            if usage is not None:
                totals.update({field: usage.get(field, 0) for field in token_fields})
                totals["calls"] += 1
    for field in ("calls", *token_fields):
        memory.token_stats[f"update_{field}"] += totals[field]
