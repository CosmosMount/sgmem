"""Build and audit a full RAPTOR tree for one public GroupMemBench domain."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

from sgmem.core.constants import E5_REVISION, QWEN_BUILD_CONTEXT, QWEN_ENDPOINT, QWEN_MODEL, QWEN_REVISION
from sgmem.core.embeddings import E5Embedder, split_by_tokens
from sgmem.core.io import (
    dir_lock,
    file_sha256,
    git_info,
    model_fingerprint,
    package_versions,
    write_json_atomic,
)
from sgmem.core.llm import LoopbackChatClient, validate_usage
from sgmem.core.text import content_text
from sgmem.memory.schema import public_sources
from sgmem.methods.raptor.retriever import RaptorRetriever
from sgmem.methods.raptor.tree import (
    UPSTREAM_COMMIT,
    RaptorConfig,
    RaptorNode,
    RaptorTree,
    source_identity,
)

ROOT = Path(__file__).resolve().parents[4]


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


class _Tokens:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False, truncation=False)

    def split(self, text, limit):
        return split_by_tokens(self.tokenizer, text, limit)


def _cluster_labels(embeddings, dimension, threshold):
    """Follow the pinned RAPTOR global/local UMAP and GMM clustering."""
    from sklearn.mixture import GaussianMixture
    from umap import UMAP

    def reduce(vectors, neighbors):
        return UMAP(
            n_neighbors=neighbors, n_components=dimension, metric="cosine", random_state=224
        ).fit_transform(vectors)

    def assign(vectors):
        candidates = range(1, min(50, len(vectors)))
        count = min(
            candidates,
            key=lambda n: GaussianMixture(n_components=n, random_state=224).fit(vectors).bic(vectors),
        )
        probabilities = (
            GaussianMixture(n_components=count, random_state=0).fit(vectors).predict_proba(vectors)
        )
        labels = []
        for row in probabilities:
            chosen = np.flatnonzero(row > threshold)
            labels.append(chosen if chosen.size else [int(np.argmax(row))])
        return labels, count

    global_labels, count = assign(reduce(embeddings, max(2, int((len(embeddings) - 1) ** 0.5))))
    labels = [[] for _ in embeddings]
    offset = 0
    for cluster in range(count):
        indices = np.flatnonzero([cluster in row for row in global_labels])
        if not indices.size:
            continue
        if indices.size <= dimension + 1:
            local_labels, local_count = [[0]] * len(indices), 1
        else:
            local_labels, local_count = assign(reduce(embeddings[indices], 10))
        for index, row in zip(indices, local_labels, strict=True):
            labels[index].extend(offset + label for label in row)
        offset += local_count
    return labels


def _cluster_text(nodes, indices):
    return "".join(" ".join(nodes[index].text.splitlines()) + "\n\n" for index in indices)


def _partition(indices, nodes, vectors, tokens, limit, dimension, threshold, depth=0):
    """Use official soft clustering, with a bounded split for oversized unsplittable clusters."""
    if len(indices) <= dimension + 1:
        groups = [indices]
    else:
        groups_by_label = defaultdict(list)
        for index, labels in zip(
            indices,
            _cluster_labels(np.asarray([vectors[i] for i in indices]), dimension, threshold),
            strict=True,
        ):
            for label in labels:
                groups_by_label[label].append(index)
        groups = [groups_by_label[label] for label in sorted(groups_by_label)]
    result = []
    for group in groups:
        if len(tokens.encode(_cluster_text(nodes, group))) <= limit:
            result.append(group)
        elif dimension + 1 < len(group) < len(indices) and depth < 5:
            # 过长簇只有在严格缩小、仍可聚类且未碰递归上限时才继续聚类。
            result.extend(_partition(group, nodes, vectors, tokens, limit, dimension, threshold, depth + 1))
        else:
            current = []
            for node in group:
                if len(tokens.encode(_cluster_text(nodes, [node]))) > limit:
                    raise ValueError("A single RAPTOR node exceeds the cluster budget")
                if current and len(tokens.encode(_cluster_text(nodes, [*current, node]))) > limit:
                    result.append(current)
                    current = []
                current.append(node)
            result.append(current)
    return result


def build_raptor(messages, encoder, tokenizer, summarize, *, config=RaptorConfig(), provenance=None):
    """Build a bounded RAPTOR tree whose leaves reconstruct the source messages."""
    messages = list(messages)
    domain, digest = source_identity(messages)
    tokens = _Tokens(tokenizer)
    embedder = E5Embedder(encoder, reject_truncation=True)
    embedding_lock = Lock()

    def summarize_cluster(cluster, layer):
        context = _cluster_text(nodes, cluster)
        summary = summarize(context, config.summary_tokens)
        if (
            not isinstance(summary, str)
            or not summary.strip()
            or len(tokens.encode(summary)) > config.summary_tokens
        ):
            raise ValueError("Local RAPTOR summarizer returned empty or over-budget content")
        summary = summary.strip()
        with embedding_lock:
            vector = embedder.passages([summary])[0]
        return RaptorNode(summary, layer, tuple(sorted(cluster)), None), vector

    fragments = [
        (message["id"], chunk)
        for message in messages
        for chunk in tokens.split(content_text(message), config.leaf_tokens)
    ]
    nodes = [RaptorNode(chunk, 0, (), source) for source, chunk in fragments]
    vectors = list(embedder.passages(chunk for _, chunk in fragments))
    current = list(range(len(nodes)))
    for layer in range(1, config.max_layers + 1):
        if len(current) <= config.reduction_dimension + 1:
            break
        clusters = _partition(
            current,
            nodes,
            vectors,
            tokens,
            config.cluster_tokens,
            config.reduction_dimension,
            config.threshold,
        )
        if not 0 < len(clusters) < len(current):
            break
        if config.summary_workers == 1:
            parents = [summarize_cluster(cluster, layer) for cluster in clusters]
        else:
            with ThreadPoolExecutor(max_workers=config.summary_workers) as pool:
                futures = {
                    pool.submit(summarize_cluster, cluster, layer): i for i, cluster in enumerate(clusters)
                }
                parents = [None] * len(clusters)
                try:
                    for future in as_completed(futures):
                        parents[futures[future]] = future.result()
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        current = list(range(len(nodes), len(nodes) + len(parents)))
        for node, vector in parents:
            nodes.append(node)
            vectors.append(vector)
    return RaptorTree(domain, digest, config, provenance or {}, nodes, np.asarray(vectors, dtype=np.float32))


def verify_upstream(upstream):
    """Record the pinned algorithm reference; the checkout is not imported."""
    reference = {"commit": UPSTREAM_COMMIT}
    if upstream is not None:
        upstream = upstream.resolve()
        if git_info(upstream)["commit"] != UPSTREAM_COMMIT:
            raise ValueError(f"Use RAPTOR checkout {UPSTREAM_COMMIT}")
        reference["path"] = str(upstream)
    return reference


def _model_files(path, *, weights):
    if not (path / "config.json").is_file():
        raise ValueError(f"Expected a local model snapshot containing config.json: {path}")
    suffixes = (
        {".json", ".model", ".txt", ".safetensors", ".bin"}
        if weights
        else {
            ".json",
            ".model",
            ".txt",
            ".jinja",
        }
    )
    files = model_fingerprint(path, suffixes)
    if weights and not any(Path(name).suffix in {".safetensors", ".bin"} for name in files):
        raise ValueError(f"No local E5 weights found: {path}")
    if not weights and "tokenizer.json" not in files:
        raise ValueError(f"No Qwen fast tokenizer found: {path}")
    return files


def _versions():
    return package_versions(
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
    )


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
        provenance = {
            "embedding_revision": E5_REVISION,
            "embedding_path": str(embedding),
            "embedding_files_sha256": _model_files(embedding, weights=True),
            "tokenizer_revision": QWEN_REVISION,
            "tokenizer_path": str(tokenizer_path),
            "tokenizer_files_sha256": _model_files(tokenizer_path, weights=False),
            "messages_sha256": hashlib.sha256(raw).hexdigest(),
            "upstream": verify_upstream(args.upstream),
            "project_commit": git_info(ROOT)["commit"],
            "runtime_versions": _versions(),
            "implementation_sha256": {
                p.relative_to(ROOT).as_posix(): file_sha256(p)
                for p in (
                    Path(__file__).resolve(),
                    Path(__file__).with_name("tree.py"),
                    ROOT / "src/sgmem/core/embeddings.py",
                    ROOT / "src/sgmem/core/llm.py",
                    ROOT / "src/sgmem/core/text.py",
                    ROOT / "src/sgmem/memory/ranking.py",
                )
            },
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
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json_atomic(manifest_path, manifest)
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
                wall_seconds=perf_counter() - started,
                ended_at_utc=datetime.now(timezone.utc).isoformat(),
            )
            write_json_atomic(manifest_path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="Optional checkout of the pinned RAPTOR reference")
    for name in ("messages", "embedding-path", "qa-tokenizer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--embedding-revision", default=E5_REVISION)
    parser.add_argument("--tokenizer-revision", default=QWEN_REVISION)
    parser.add_argument("--endpoint", default=QWEN_ENDPOINT)
    parser.add_argument(
        "--summary-workers", type=int, default=1, help="Concurrent summary requests within a RAPTOR layer"
    )
    result = build(parser.parse_args())
    print(json.dumps({key: result[key] for key in ("domain", "status", "nodes_by_layer", "summary_calls")}))


if __name__ == "__main__":
    main()
