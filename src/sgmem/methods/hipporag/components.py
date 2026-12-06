"""Checked OpenIE, E5 and recognition adapters for the pinned HippoRAG engine."""

import difflib
import json
from threading import Lock

import numpy as np
from hipporag import HippoRAG
from hipporag.embedding_model import BaseEmbeddingModel
from hipporag.information_extraction.openie_openai import OpenIE
from hipporag.rerank import DSPyFilter
from hipporag.utils.misc_utils import NerRawOutput, TripleRawOutput, text_processing

from sgmem.core.embeddings import QUERY_PREFIX, E5Embedder
from sgmem.methods.hipporag.protocol import (
    OpenIEError,
    RecognitionError,
    _entity_mentioned,
    _openie_profile,
    _parse_filter,
    _validate_openie_json,
)


class SchemaOpenIE(OpenIE):
    def __init__(self, engine, cache_dir):
        original = engine.openie
        super().__init__(
            original.llm_model,
            max_workers=original.max_workers,
            ner_max_tokens=original.ner_max_tokens,
            triple_max_tokens=original.triple_max_tokens,
        )
        self.engine = engine
        self.cache_dir = cache_dir
        self.trace_lock = Lock()
        self.failure_lock = Lock()
        self.failure = None

    def _extract(self, stage, chunk_key, max_tokens, **template_values):
        with self.failure_lock:
            if self.failure is not None:
                raise OpenIEError(self.failure)
        response, usage = "", {}
        try:
            messages = self.prompt_template_manager.render(name=stage, **template_values)
            profile = _openie_profile()[stage]
            system = messages[0]
            system = {**system, "content": f"{system['content']}\n\n{profile['instruction']}"}
            response, metadata, cache_hit = self.llm_model.infer(
                messages=[system, *messages[1:]],
                max_new_tokens=max_tokens,
                response_format=profile["response_format"],
                frequency_penalty=profile["frequency_penalty"],
            )
            usage = dict(metadata, cache_hit=cache_hit)
            if not isinstance(response, str) or usage.get("finish_reason") != "stop":
                raise ValueError(f"finish reason {usage.get('finish_reason')!r} or invalid response")
            values, dropped = _validate_openie_json(stage, response)
            if dropped:
                usage["dropped_blank_triples"] = dropped
            return response, usage, values
        except Exception as exc:
            source_ids = self.engine.chunk_metadata.get(chunk_key, {}).get("message_ids", [])
            with self.failure_lock:
                if self.failure is None:
                    self.failure = {
                        "stage": stage,
                        "chunk_id": chunk_key,
                        "message_ids": source_ids,
                        "raw_output": response,
                        "metadata": usage,
                        "error": f"OpenIE {stage} failed for chunk {chunk_key} (messages {source_ids}): {exc}",
                    }
            raise OpenIEError(self.failure) from exc

    def ner(self, chunk_key, passage):
        response, usage, entities = self._extract("ner", chunk_key, self.ner_max_tokens, passage=passage)
        accepted = list(dict.fromkeys(entity for entity in entities if _entity_mentioned(entity, passage)))
        unmatched = list(
            dict.fromkeys(entity for entity in entities if not _entity_mentioned(entity, passage))
        )
        if unmatched:
            record = {"chunk_id": chunk_key, "accepted": accepted, "unmatched": unmatched}
            with (
                self.trace_lock,
                (self.cache_dir / "ner-grounding.jsonl").open("a", encoding="utf-8") as handle,
            ):
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return NerRawOutput(chunk_id=chunk_key, response=response, metadata=usage, unique_entities=accepted)

    def triple_extraction(self, chunk_key, passage, named_entities):
        response, usage, triples = self._extract(
            "triple_extraction",
            chunk_key,
            self.triple_max_tokens,
            passage=passage,
            named_entity_json=json.dumps({"named_entities": named_entities}),
        )
        if usage.get("dropped_blank_triples"):
            record = {
                "chunk_id": chunk_key,
                "raw_output": response,
                "dropped_blank_triples": usage["dropped_blank_triples"],
            }
            with (
                self.trace_lock,
                (self.cache_dir / "openie-blank-triples.jsonl").open("a", encoding="utf-8") as handle,
            ):
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        unique = dict.fromkeys(tuple(triple) for triple in triples)
        return TripleRawOutput(
            chunk_id=chunk_key, response=response, metadata=usage, triples=[list(triple) for triple in unique]
        )


class E5Adapter(BaseEmbeddingModel):
    query_instruction_mode = "shared"
    embedding_dim = 384

    def __init__(self, config, indexed_prefix, encoder):
        super().__init__(config)
        self.indexed_prefix = indexed_prefix
        self.embedder = E5Embedder(encoder, config.embedding_batch_size)

    def batch_encode(self, texts, *, instruction=None, norm=True):
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        prefix = QUERY_PREFIX if instruction is not None else self.indexed_prefix
        vectors = self.embedder.encode([prefix + text for text in texts], normalize=norm)
        if vectors.shape[1] != self.embedding_dim:
            raise ValueError("E5 returned the wrong HippoRAG embedding dimension")
        return vectors


class CheckedFilter(DSPyFilter):
    def llm_call(self, question, fact_before_filter):
        messages = [
            *self.message_template,
            {
                "role": "user",
                "content": self.one_input_template.format(
                    question=question, fact_before_filter=fact_before_filter
                ),
            },
        ]
        response, usage, cache_hit = self.llm_infer_fn(messages=messages, **self.default_gen_kwargs)
        self.trace.update(raw_output=response, usage=usage, cache_hit=cache_hit)
        if usage.get("finish_reason") != "stop":
            raise ValueError(f"Recognition finish reason: {usage.get('finish_reason')!r}")
        return response

    def rerank(self, query, candidate_items, candidate_indices, len_after_rerank=None):
        self.trace = {"candidate_triples": candidate_items, "remapped_triples": []}
        try:
            fact_input = json.dumps({"fact": [list(item) for item in candidate_items]})
            triples = _parse_filter(self.llm_call(query, fact_input))
            self.trace["parsed_triples"] = triples
            # Indexed triples are already normalized using this same upstream function.
            candidates = {
                tuple(item): (index, item)
                for index, item in zip(candidate_indices, candidate_items, strict=True)
            }
            selected, seen = [], set()
            for triple in triples:
                normalized = tuple(text_processing(triple))
                if normalized not in candidates:
                    texts = [str(item) for item in candidate_items]
                    matched = difflib.get_close_matches(str(triple), texts, n=1, cutoff=0.0)[0]
                    normalized = tuple(candidate_items[texts.index(matched)])
                    self.trace["remapped_triples"].append(
                        {
                            "generated": triple,
                            "candidate": list(normalized),
                            "string_similarity": difflib.SequenceMatcher(None, matched, str(triple)).ratio(),
                        }
                    )
                if normalized not in seen:
                    selected.append(candidates[normalized])
                    seen.add(normalized)
            self.trace["all_selected_triples_projected"] = bool(triples) and len(
                self.trace["remapped_triples"]
            ) == len(triples)
            selected = selected[:len_after_rerank]
            return [index for index, _ in selected], [item for _, item in selected], {"confidence": None}
        except Exception as exc:
            raise RuntimeError(f"HippoRAG recognition failed: {exc}") from exc


class TracedHippoRAG(HippoRAG):
    def rerank_facts(self, query, query_fact_scores):
        self.rerank_filter.trace = {}
        indices, triples, trace = super().rerank_facts(query, query_fact_scores)
        if "error" in trace:
            raise RecognitionError(
                {
                    **self.rerank_filter.trace,
                    "mode": "error",
                    "error": f"HippoRAG fact selection failed: {trace['error']}",
                }
            )
        before = trace["facts_before_rerank"]
        mode = "ppr" if triples else "dense_valid_empty" if before else "dense_no_facts"
        self.recognition = {
            **self.rerank_filter.trace,
            "mode": mode,
            "candidate_triples": before,
            "selected_triples": triples,
        }
        return indices, triples, trace
