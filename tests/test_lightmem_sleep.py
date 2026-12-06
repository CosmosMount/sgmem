from copy import deepcopy
from types import SimpleNamespace

import pytest

from sgmem.methods.lightmem.sleep import apply_sleep_updates, build_update_queues


class MemoryStore:
    def __init__(self):
        self.entries = {
            name: {
                "id": name,
                "vector": [1.0, 0.0],
                "payload": {"memory": name, "source_ids": [name], "float_time_stamp": timestamp},
            }
            for name, timestamp in (("old", 1), ("middle", 2), ("b", 3), ("a", 3))
        }

    def get_all(self):
        return deepcopy(list(self.entries.values()))

    def search(self, *, query_vector, limit, filters):
        timestamp = filters["float_time_stamp"]["lt"]
        return [
            {"id": entry["id"], "score": 0.95}
            for entry in self.entries.values()
            if entry["payload"]["float_time_stamp"] < timestamp
        ][:limit]

    def update(self, *, vector_id, vector, payload):
        self.entries[vector_id] = {"id": vector_id, "vector": vector, "payload": payload}

    def delete(self, identifier):
        del self.entries[identifier]


def test_sleep_uses_strict_time_order_and_keeps_selected_source():
    store = MemoryStore()
    build_update_queues(store, workers=2)
    assert [row["id"] for row in store.entries["a"]["payload"]["update_queue"]] == ["old", "middle"]
    assert not store.entries["old"]["payload"]["update_queue"]

    candidates_by_target = {}

    def review(target, candidates):
        name = target["id"]
        candidates_by_target[name] = [row["id"] for row in candidates]
        usage = {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
        if name == "old":
            return {
                "action": "update",
                "new_memory": "refined",
                "selected_candidate_index": 0,
                "usage": usage,
            }
        return {"action": "delete", "usage": usage}

    fields = ("calls", "prompt_tokens", "completion_tokens", "total_tokens")
    memory = SimpleNamespace(
        embedding_retriever=store,
        manager=SimpleNamespace(review_update=review),
        text_embedder=SimpleNamespace(embed=lambda text: [0.0, 1.0]),
        token_stats=dict.fromkeys((f"update_{field}" for field in fields), 0),
    )
    apply_sleep_updates(memory, 0.9, workers=2)
    assert candidates_by_target == {"old": ["a", "b", "middle"], "middle": ["a", "b"]}
    assert store.entries["old"]["payload"]["source_ids"] == ["old", "a"]
    assert store.entries["old"]["payload"]["memory"] == "refined"
    assert store.entries["old"]["vector"] == [0.0, 1.0]
    assert "middle" not in store.entries
    assert memory.token_stats == {f"update_{field}": value for field, value in zip(fields, [2, 8, 4, 12])}


def test_sleep_propagates_parallel_queue_errors(monkeypatch):
    store = MemoryStore()

    def failed_search(**kwargs):
        raise RuntimeError("search failed")

    monkeypatch.setattr(store, "search", failed_search)
    with pytest.raises(RuntimeError, match="search failed"):
        build_update_queues(store, workers=2)
