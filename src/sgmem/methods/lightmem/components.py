"""Component overrides for the pinned LightMem worker."""
# LightMem portions are distributed under the MIT notice in LICENSE.lightmem.

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from types import SimpleNamespace
from typing import Any

import httpx
from lightmem.factory.memory_buffer.sensory_memory import SenMemBufferManager
from lightmem.factory.memory_manager.openai import (
    OpenaiManager,
    model_name_context_windows,
)
from lightmem.factory.pre_compressor.llmlingua_2 import LlmLingua2Compressor
from lightmem.factory.retriever.embeddingretriever.qdrant import Qdrant
from lightmem.factory.topic_segmenter.llmlingua_2 import LlmLingua2Segmenter
from lightmem.memory.lightmem import LightMemory
from lightmem.memory.utils import clean_response
from openai import OpenAI
from qdrant_client.models import FieldCondition, Filter, MatchValue, Range
from transformers import PreTrainedTokenizerBase

from sgmem.methods.lightmem.snapshot import point_sources, snapshot_json

SLEEP_SELECTION_PROMPT = """
Compare the target with each later candidate independently. Select one candidate that
explicitly addresses the same subject, project, and specific event or state. Sharing a
team, vocabulary, or deadline does not establish that the events match.

Prefer the first applicable relation in this order.
- contradiction: the same fact is explicitly replaced by a different value or state.
  A changed date for the same scheduled event is a contradiction.
- refinement: the same fact gains a compatible detail. Every unaffected target fact
  still holds, and the additional detail is explicit in the candidate.
- equivalent: the candidate repeats the same fact or paraphrases it without new information.
- unrelated: none of the candidates establishes any of the above relations.

If several candidates have the same relation, choose the first one listed. Return only
the relation and the selected candidate_index. Use candidate_index -1 for unrelated.
"""

SLEEP_REWRITE_PROMPT = """
Revise the target using the one later evidence record. Retain target details that still
hold and incorporate only the explicit new detail about the same event or state.
Keep other subjects, projects and events out of the revision. Use at most two short
sentences. Return only a JSON object containing the revised string as new_memory.
"""


def complete_response(create, params):
    """Retry a truncated response once; count both attempts in token usage."""
    totals = Counter()
    for attempt in range(2):
        response = create(**dict(params, max_tokens=params["max_tokens"] * (attempt + 1)))
        if not response.choices or response.usage is None:
            raise ValueError(
                "LightMem response has no choice or token usage, "
                f"request_messages={snapshot_json(params.get('messages'))}"
            )
        choice = response.choices[0]
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            totals[key] += getattr(response.usage, key)
        if choice.finish_reason == "stop":
            for key, value in totals.items():
                setattr(response.usage, key, value)
            return response
        if choice.finish_reason != "length" or attempt:
            raise ValueError(
                f"Incomplete LightMem generation: finish_reason={choice.finish_reason}, "
                f"attempts={attempt + 1}, usage={dict(totals)}, "
                f"response_tail={(choice.message.content or '')[-300:]!r}, "
                f"request_messages={snapshot_json(params.get('messages'))}"
            )


class GroupMemOpenaiManager(OpenaiManager):
    def __init__(self, config):
        self.config = config
        self.context_windows = model_name_context_windows.get(
            config.model, model_name_context_windows["DEFAULT"]
        )
        self.client = OpenAI(
            api_key=config.api_key, base_url=config.openai_base_url, http_client=httpx.Client(trust_env=False)
        )
        self.extracted_ids = []
        self.events = []
        self.channel = {}
        self.event_lock = Lock()

    def generate_response(
        self,
        messages: list[dict[str, str]],
        response_format: dict | None = None,
        tools: list[dict] | None = None,
        tool_choice: str = "auto",
    ) -> tuple[str | dict, dict[str, int]]:
        params = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "top_p": self.config.top_p,
        }

        if response_format:
            params["response_format"] = response_format
        if tools:  # TODO: Remove tools if no issues found with new memory addition logic
            params["tools"] = tools
            params["tool_choice"] = tool_choice

        if self.config.extra_body is not None:
            params["extra_body"] = self.config.extra_body
            params["seed"] = self.config.seed
        response = complete_response(self.client.chat.completions.create, params)
        usage_info = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
        parsed_response = self._parse_response(response, tools)

        return parsed_response, usage_info

    def _extract_with_prompt(
        self,
        system_prompt: str,
        extract_list: list[list[list[dict]]],
        messages_use: str,
        topic_id_mapping: list[list[int]] | None,
        entry_type: str = "factual",
    ) -> list[dict | None]:
        def concatenate_messages(segment: list[dict], messages_use: str) -> str:
            """Concatenate messages based on usage strategy"""
            role_filter = {
                "user_only": {"user"},
                "assistant_only": {"assistant"},
                "hybrid": {"user", "assistant"},
            }

            if messages_use not in role_filter:
                raise ValueError(f"Invalid messages_use value: {messages_use}")

            allowed_roles = role_filter[messages_use]
            message_lines = []

            for mes in segment:
                if mes.get("role") in allowed_roles:
                    sequence_id = mes["sequence_number"]
                    role = mes["role"]
                    content = mes.get("content", "")
                    speaker_name = mes.get("speaker_name", "")
                    time_stamp = mes.get("time_stamp", "")
                    weekday = mes.get("weekday", "")

                    time_prefix = ""
                    if time_stamp and weekday:
                        time_prefix = f"[{time_stamp}, {weekday}] "

                    if speaker_name:
                        message_lines.append(f"{time_prefix}{sequence_id // 2}.{speaker_name}: {content}")
                    else:
                        message_lines.append(f"{time_prefix}{sequence_id // 2}.{role}: {content}")

            return "\n".join(message_lines)

        self.extracted_ids.extend(
            message["dia_id"]
            for batch in extract_list
            for segment in batch
            for message in segment
            if message["role"] == "user"
        )
        max_workers = min(len(extract_list), 5)

        def process_segment_wrapper(args):
            api_call_idx, api_call_segments = args
            try:
                user_prompt_parts: list[str] = []

                global_topic_ids: list[int] = []
                if topic_id_mapping and api_call_idx < len(topic_id_mapping):
                    global_topic_ids = topic_id_mapping[api_call_idx]

                for topic_idx, topic_segment in enumerate(api_call_segments):
                    if topic_idx < len(global_topic_ids):
                        global_topic_id = global_topic_ids[topic_idx]
                    else:
                        global_topic_id = topic_idx + 1

                    topic_text = concatenate_messages(topic_segment, messages_use)
                    user_prompt_parts.append(f"--- Topic {global_topic_id} ---\n{topic_text}")

                user_prompt = "\n".join(user_prompt_parts)

                metadata_messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]

                raw_response, usage_info = self.generate_response(
                    messages=metadata_messages,
                    response_format={"type": "json_object"},
                )
                parsed = json.loads(raw_response)
                if not isinstance(parsed, dict) or not isinstance(parsed.get("data"), list):
                    raise ValueError("LightMem extraction must return an object with a data array")
                metadata_facts = clean_response(raw_response)
                if any(
                    not isinstance(fact, dict)
                    or type(fact.get("source_id")) is not int
                    or not isinstance(fact.get("fact"), str)
                    or not fact["fact"].strip()
                    for fact in metadata_facts
                ):
                    raise ValueError("LightMem extraction returned an invalid fact")

                # The upstream converters map sources to user turns within this batch.
                valid_ids = {
                    message["sequence_number"] // 2
                    for segment in api_call_segments
                    for message in segment
                    if message["role"] == "user"
                }
                for entry in metadata_facts:
                    if entry["source_id"] not in valid_ids:
                        raise ValueError(f"Invalid LightMem source_id {entry['source_id']!r}")
                    entry["entry_type"] = entry_type

                return {
                    "input_prompt": metadata_messages,
                    "output_prompt": raw_response,
                    "cleaned_result": metadata_facts,
                    "usage": usage_info,
                    "entry_type": entry_type,
                }

            except Exception as e:
                raise RuntimeError(f"LightMem extraction batch {api_call_idx} failed: {e}") from e

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(process_segment_wrapper, enumerate(extract_list)))

        return results

    def _select_update(self, target_entry, candidate_sources):
        target = target_entry["payload"]["memory"]
        candidates = [source["payload"]["memory"] for source in candidate_sources]
        if not 1 <= len(candidates) <= 10:
            raise ValueError("LightMem sleep requires one to ten candidates")

        usage = dict.fromkeys(("prompt_tokens", "completion_tokens", "total_tokens"), 0)

        def request(name, prompt, records, properties):
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(records, ensure_ascii=False)},
            ]
            response, consumed = self.generate_response(
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": name,
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": properties,
                            "required": list(properties),
                            "additionalProperties": False,
                        },
                    },
                },
            )
            result = json.loads(response)
            if not isinstance(result, dict) or result.keys() != properties.keys():
                raise ValueError(f"Invalid LightMem sleep output fields for {name}")
            for key in usage:
                usage[key] += consumed[key]
            return result

        relations = ["unrelated", "equivalent", "refinement", "contradiction"]
        selection = request(
            "lightmem_sleep_selection",
            SLEEP_SELECTION_PROMPT,
            {
                "target": target,
                "later_candidates": [
                    {"candidate_index": index, "memory": text} for index, text in enumerate(candidates)
                ],
            },
            {
                "relation": {"type": "string", "enum": relations},
                "candidate_index": {"type": "integer", "enum": list(range(-1, 10))},
            },
        )
        relation, index = selection["relation"], selection["candidate_index"]
        if (
            relation not in relations
            or type(index) is not int
            or (index != -1 if relation == "unrelated" else not 0 <= index < len(candidates))
        ):
            raise ValueError(f"Invalid LightMem sleep selection {relation!r} at index {index!r}")
        result = {"relation": relation, "usage": usage}
        if relation in ("unrelated", "equivalent"):
            return {**result, "action": "ignore"}

        result["selected_candidate_index"] = index
        if relation == "contradiction":
            return {**result, "action": "delete"}

        limit = 1024
        revision = request(
            "lightmem_sleep_revision",
            SLEEP_REWRITE_PROMPT,
            {"target": target, "later_evidence": candidates[index]},
            {"new_memory": {"type": "string", "minLength": 1, "maxLength": limit}},
        )
        memory = revision["new_memory"]
        if not isinstance(memory, str) or not memory.strip():
            raise ValueError("LightMem sleep revision requires a nonempty memory string")
        if len(memory) > limit:
            raise ValueError(f"LightMem sleep revision exceeds the {limit}-character schema limit")
        if len(memory) == limit:
            # The decoder may have closed a repetitive revision at the schema boundary.
            return {**result, "action": "ignore", "revision_rejected": "length_limit"}
        if memory.strip() == target.strip():
            return {**result, "action": "ignore", "unchanged_revision": True}
        return {**result, "action": "update", "new_memory": memory}

    def review_update(self, target, candidates):
        channel = self.channel
        target_sources = point_sources(target, channel)
        candidate_sources = [point_sources(point, channel) for point in candidates]
        result = self._select_update(target, candidates)
        event = {
            "target": target["id"],
            "source_ids": target_sources,
            "candidates": [point["id"] for point in candidates],
            "candidate_source_ids": candidate_sources,
            "action": result["action"],
            "usage": result["usage"],
            **{
                key: result[key]
                for key in ("relation", "unchanged_revision", "revision_rejected")
                if key in result
            },
        }
        if "selected_candidate_index" in result:
            event["selected_candidate"] = candidates[result["selected_candidate_index"]]["id"]
        with self.event_lock:
            self.events.append(event)
        return result


class StrictLlmLingua2Compressor(LlmLingua2Compressor):
    def __init__(self, config):
        super().__init__(config)
        self.counts = Counter()
        if self.inner_compressor.model.config.model_type != "bert":
            raise ValueError("This LightMem profile requires the pinned LLMLingua-2 BERT compressor")
        # LLMLingua uses the model name for WordPiece rules, including for local snapshots.
        self.inner_compressor.model_name = "bert-base-multilingual-cased"

    def compress(self, messages, tokenizer=None):
        before = [message["content"] for message in messages if message["role"] == "user"]
        self.counts["input_turns"] += len(before)
        if tokenizer is not None:
            self.counts["input_tokens"] += sum(len(tokenizer.encode(text)) for text in before)
        compressed = self._compress(messages, tokenizer)
        after = [message["content"] for message in compressed if message["role"] == "user"]
        if tokenizer is not None:
            self.counts["compressed_tokens"] += sum(len(tokenizer.encode(text)) for text in after)
        self.counts["changed_turns"] += sum(old != new for old, new in zip(before, after, strict=True))
        return compressed

    def _compress(
        self,
        messages: list[dict[str, str]],
        tokenizer: PreTrainedTokenizerBase | Any | None,
    ) -> list[dict[str, str]]:
        for mes in messages:
            content = mes.get("content", "")
            if not content or not content.strip():
                continue

            compress_config = {"context": [content], **self.config.compress_config}

            comp_content = self._compressor.compress_prompt(**compress_config)["compressed_prompt"]

            if tokenizer is not None:
                length = len(tokenizer.encode(comp_content))
                while length >= 512 and comp_content.strip():
                    new_compress_config = {**self.config.compress_config, "context": [comp_content]}
                    new_content = self._compressor.compress_prompt(**new_compress_config)["compressed_prompt"]
                    new_length = len(tokenizer.encode(new_content))
                    if new_length >= length:
                        raise RuntimeError("LLMLingua-2 cannot fit a LightMem message in its buffer")
                    comp_content, length = new_content, new_length

            if comp_content.strip():
                mes["content"] = comp_content.strip()

        return messages


class GroupMemQdrant(Qdrant):
    def __init__(self, config):
        super().__init__(config)
        self.insertions = []

    def insert(self, vectors, payloads=None, ids=None):
        original = [(identity, list(vector)) for identity, vector in zip(ids, vectors, strict=True)]
        result = super().insert(vectors=vectors, payloads=payloads, ids=ids)
        self.insertions.extend(original)
        return result

    def _create_filter(self, filters: dict) -> Filter:
        conditions = []
        for key, value in filters.items():
            if isinstance(value, dict):
                gte = value.get("gte", None)
                lte = value.get("lte", None)
                conditions.append(FieldCondition(key=key, range=Range(gte=gte, lte=lte, lt=value.get("lt"))))
            else:
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
        return Filter(must=conditions) if conditions else None


class CountedSegmenter(LlmLingua2Segmenter):
    def __init__(self, config, shared, compressor):
        super().__init__(config, shared, compressor)
        self.counts = Counter()

    def propose_cut(self, texts):
        self.counts["segmentation_calls"] += 1
        cuts = super().propose_cut(texts)
        self.counts["coarse_boundaries"] += len(cuts)
        return cuts


class TurnBuffer(SenMemBufferManager):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.counts = Counter()

    def cut_with_segmenter(self, segmenter, text_embedder, force_segment=False):
        turns = SimpleNamespace(embed=text_embedder.embed_turn)
        segments = super().cut_with_segmenter(segmenter, turns, force_segment)
        self.counts["released_segments"] += len(segments)
        return segments


class GroupMemLightMemory(LightMemory):
    compressor_factory = staticmethod(lambda config: StrictLlmLingua2Compressor(config.configs))
    segmenter_factory = staticmethod(
        lambda config, shared, compressor: CountedSegmenter(config.configs, shared, compressor)
    )
    buffer_factory = TurnBuffer
    manager_factory = staticmethod(lambda config: GroupMemOpenaiManager(config.configs))
    retriever_factory = staticmethod(lambda config: GroupMemQdrant(config.configs))

    def __init__(self, config):
        super().__init__(config)
        self._groupmem_insert_index = 0
        self._groupmem_topic_index = 0
