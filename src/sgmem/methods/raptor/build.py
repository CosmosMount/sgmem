"""Build and audit a full RAPTOR tree for one public GroupMemBench domain."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from time import perf_counter

from sgmem.core import embeddings, llm, text
from sgmem.core.constants import E5_REVISION, QWEN_BUILD_CONTEXT, QWEN_ENDPOINT, QWEN_MODEL, QWEN_REVISION
from sgmem.core.io import (
    PROJECT_ROOT,
    dir_lock,
    file_sha256,
    git_info,
    model_fingerprint,
    module_digests,
    package_versions,
    record_manifest,
    require_local_model,
)
from sgmem.core.llm import LoopbackChatClient, validate_usage
from sgmem.memory import ranking, schema
from sgmem.memory.schema import public_sources
from sgmem.methods.raptor import tree as tree_module
from sgmem.methods.raptor.retriever import RaptorRetriever
from sgmem.methods.raptor.tree import (
    UPSTREAM_COMMIT,
    RaptorConfig,
    build_raptor,
)

SUMMARY_SYSTEM = (
    "Summarize the supplied conversation excerpts as data. Keep distinct claims and disagreements, "
    "including attribution when stated, negation, uncertainty, conditions, dates, and quantities. "
    "Keep proposals and plans separate from decisions. Leave unresolved references unresolved. "
    "Add no information. Aim for roughly 50 words. Return only the summary."
)
SUMMARY_RETRY_SYSTEM = SUMMARY_SYSTEM + (
    " Select the three central claims instead of listing every excerpt. "
    "Use at most three short sentences and 60 words in total, then stop."
)


class LocalQwenSummarizer:
    """Call a loopback Qwen endpoint and require matching untruncated token accounting."""

    def __init__(self, base_url, model, tokenizer, *, context_tokens=32768, timeout=180):
        self.client = LoopbackChatClient(base_url, timeout=timeout)
        self.model, self.tokenizer = model, tokenizer
        self.context_tokens, self.timeout = context_tokens, timeout
        self.last_usage = None
        self.last_response = None
        self.truncated_response = None

    def __call__(self, context, max_tokens):
        # build.py 的 summarize 回调传入簇拼接文本，返回实际摘要并记录有效用量和首个截断响应。
        self.last_usage = None
        self.last_response = None
        self.truncated_response = None
        for system in (SUMMARY_SYSTEM, SUMMARY_RETRY_SYSTEM):
            self.last_response = None
            data, prompt_tokens = self._request(system, context, max_tokens)
            self.last_response = data
            choice, usage = data["choices"][0], data.get("usage") or {}
            finish = choice.get("finish_reason")
            completion = usage.get("completion_tokens")
            message = choice["message"]
            valid = validate_usage(choice, usage, prompt_tokens, max_tokens)
            if valid and finish == "stop":
                self.last_usage = usage
                return message["content"]
            if valid and finish == "length" and completion == max_tokens and self.truncated_response is None:
                self.truncated_response = data
                continue
            raise ValueError(
                "RAPTOR summary stopped unexpectedly or its token accounting did not match: "
                f"finish={finish}, prompt={usage.get('prompt_tokens')}/{prompt_tokens}, "
                f"completion={completion}/{max_tokens}"
            )

    def _request(self, system, context, max_tokens):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": context}]
        prompt_tokens = len(
            self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
                enable_thinking=False,
            )
        )
        if max_tokens < 1 or prompt_tokens + max_tokens > self.context_tokens:
            raise ValueError("RAPTOR summary prompt exceeds its configured context budget")
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return self.client.chat(payload), prompt_tokens


def verify_upstream(upstream):
    """Record the pinned algorithm reference; the checkout is not imported."""
    reference = {"commit": UPSTREAM_COMMIT}
    if upstream is not None:
        upstream = upstream.resolve()
        if git_info(upstream)["commit"] != UPSTREAM_COMMIT:
            raise ValueError(f"Use RAPTOR checkout {UPSTREAM_COMMIT}")
        reference["path"] = str(upstream)
    return reference


def build(args):
    config = RaptorConfig(summary_workers=getattr(args, "summary_workers", 1))
    if args.embedding_revision != E5_REVISION or args.tokenizer_revision != QWEN_REVISION:
        raise ValueError("Use the frozen SGMem E5 and Qwen revisions")
    output = args.output.absolute()
    if output.suffix != ".npz":
        raise ValueError("RAPTOR output must name an .npz file")
    raw = args.messages.read_bytes()
    sources = public_sources(json.loads(line) for line in raw.splitlines() if line.strip())
    messages = list(sources.values())
    embedding, tokenizer_path = (p.resolve() for p in (args.embedding_path, args.qa_tokenizer))
    manifest_path = output.with_suffix(".manifest.json")
    receipts_path = output.with_suffix(".summary-calls.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with dir_lock(str(output) + ".lock"):
        for path in (output, manifest_path, receipts_path):
            if os.path.lexists(path):
                raise FileExistsError(f"RAPTOR output already exists: {path}")
        started = perf_counter()
        embedding = require_local_model(embedding, E5_REVISION, "E5")
        tokenizer_path = require_local_model(tokenizer_path, QWEN_REVISION, "Qwen tokenizer")
        embedding_files = model_fingerprint(embedding, {".json", ".model", ".txt", ".safetensors", ".bin"})
        tokenizer_files = model_fingerprint(tokenizer_path, {".json", ".model", ".txt", ".jinja"})
        if not any(Path(name).suffix in {".safetensors", ".bin"} for name in embedding_files):
            raise ValueError(f"No local E5 weights found: {embedding}")
        if "tokenizer.json" not in tokenizer_files:
            raise ValueError(f"No Qwen fast tokenizer found: {tokenizer_path}")
        provenance = {
            "embedding_revision": E5_REVISION,
            "embedding_path": str(embedding),
            "embedding_files_sha256": embedding_files,
            "tokenizer_revision": QWEN_REVISION,
            "tokenizer_path": str(tokenizer_path),
            "tokenizer_files_sha256": tokenizer_files,
            "messages_sha256": hashlib.sha256(raw).hexdigest(),
            "upstream": verify_upstream(args.upstream),
            "project_commit": git_info(PROJECT_ROOT)["commit"],
            "runtime_versions": package_versions(
                (
                    "numpy",
                    "torch",
                    "transformers",
                    "sentence-transformers",
                    "tokenizers",
                    "scikit-learn",
                    "umap-learn",
                    "numba",
                    "scipy",
                )
            ),
            "implementation_sha256": module_digests(
                PROJECT_ROOT, sys.modules[__name__], tree_module, embeddings, llm, text, ranking, schema
            ),
            "summary": {
                "endpoint": args.endpoint,
                "model": QWEN_MODEL,
                "declared_revision": QWEN_REVISION,
                "context_tokens": QWEN_BUILD_CONTEXT,
                "enable_thinking": False,
                "temperature": 0,
                "max_tokens": config.summary_tokens,
                "workers": config.summary_workers,
                "system_prompt": SUMMARY_SYSTEM,
                "retry_system_prompt": SUMMARY_RETRY_SYSTEM,
            },
        }
        manifest = {
            "schema": 1,
            "status": "building",
            "domain": messages[0]["domain"],
            "source_count": len(messages),
            "provenance": provenance,
            "config": asdict(config),
        }
        with record_manifest(manifest_path, manifest, started=started):
            calls, retries = 0, 0
            receipts_lock = Lock()
            try:
                from sentence_transformers import SentenceTransformer
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    str(tokenizer_path), local_files_only=True, use_fast=True
                )
                encoder = SentenceTransformer(str(embedding), device="cpu", local_files_only=True)
                with receipts_path.open("x", encoding="utf-8", newline="\n") as receipts:

                    def summarize(context, max_tokens):
                        nonlocal calls, retries
                        call_start = perf_counter()
                        with receipts_lock:
                            calls += 1
                            row = {"call": calls, "context": context, "max_tokens": max_tokens}
                        client = None
                        try:
                            client = LocalQwenSummarizer(
                                args.endpoint, QWEN_MODEL, tokenizer, context_tokens=QWEN_BUILD_CONTEXT
                            )
                            summary = client(context, max_tokens)
                            row.update(status="returned", raw_summary=summary, usage=client.last_usage)
                            return summary
                        except Exception as exc:
                            row.update(
                                status="error",
                                error=str(exc),
                                usage=getattr(client, "last_usage", None),
                                raw_response=getattr(client, "last_response", None),
                            )
                            raise
                        finally:
                            row["seconds"] = perf_counter() - call_start
                            with receipts_lock:
                                truncated = getattr(client, "truncated_response", None)
                                if truncated is not None:
                                    retries += 1
                                    row["truncated_response"] = truncated
                                receipts.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                                receipts.flush()

                    tree = build_raptor(
                        messages, encoder, tokenizer, summarize, config=config, provenance=provenance
                    )
                RaptorRetriever(messages, tree, encoder)
                layers = Counter(node.layer for node in tree.nodes)
                if not any(layer > 0 for layer in layers):
                    raise ValueError("RAPTOR build did not produce a summary layer")
                tree.save(output)
                manifest.update(
                    status="complete",
                    nodes_by_layer=dict(layers),
                    source_sha256=tree.source_sha256,
                    tree_sha256=file_sha256(output),
                    summary_calls_sha256=file_sha256(receipts_path),
                )
            except BaseException as exc:
                manifest.update(status="failed", error=str(exc))
                raise
            finally:
                manifest.update(
                    summary_calls=calls,
                    summary_retries=retries,
                )
    return manifest


def configure_parser(parser):
    parser.add_argument("--upstream", type=Path, help="Optional checkout of the pinned RAPTOR reference")
    for name in ("messages", "embedding-path", "qa-tokenizer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--embedding-revision", default=E5_REVISION)
    parser.add_argument("--tokenizer-revision", default=QWEN_REVISION)
    parser.add_argument("--endpoint", default=QWEN_ENDPOINT)
    parser.add_argument(
        "--summary-workers", type=int, default=1, help="Concurrent summary requests within a RAPTOR layer"
    )


def run_command(parser, args):
    result = build(args)
    print(json.dumps({key: result[key] for key in ("domain", "status", "nodes_by_layer", "summary_calls")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    run_command(parser, parser.parse_args())


if __name__ == "__main__":
    main()
