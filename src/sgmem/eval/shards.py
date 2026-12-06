"""Disjoint question selection and strict aggregation of local baseline runs."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from pathlib import Path

from sgmem.core.data import load_questions, question_file
from sgmem.core.io import read_jsonl, write_json_atomic
from sgmem.eval.qa import summarize
from sgmem.memory.precomputed import PRECOMPUTED_METHODS
from sgmem.methods import METHODS

PUBLISHED_SPLIT = Path("docs/evidence/baselines/split.json")


def row_key(row):
    return row["domain"], row["category"], row.get("question_id", row.get("id"))


def partition_map(split):
    result = {}
    for partition in ("dev", "test"):
        for row in split[partition]:
            key = row_key(row)
            if key in result:
                raise ValueError("Duplicate question or overlapping dev/test split")
            result[key] = partition
    return result


def load_frozen_split(path, benchmark, domains, categories):
    """Select complete cells from a published split, keeping their original labels."""
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    cells = {(domain, category) for domain in domains for category in categories}
    published = {key for key in partition_map(split) if key[:2] in cells}
    expected = {
        (domain, category, q["id"])
        for domain, category in cells
        for q in load_questions(question_file(benchmark, domain, category), domain, category)
    }
    if not expected or published != expected:
        raise ValueError(
            f"Frozen split and benchmark disagree in selected cells: "
            f"{len(expected - published)} missing, {len(published - expected)} unknown question IDs"
        )
    return {
        **split,
        **{part: [row for row in split[part] if row_key(row) in published] for part in ("dev", "test")},
    }


def shard_split(split, index, count):
    """Filter a frozen split; never reshuffle or reassign dev/test membership."""
    if count < 1 or not 0 <= index < count:
        raise ValueError("Invalid shard index/count")
    keys = sorted(partition_map(split))
    selected = set(keys[index::count])
    return {**split, **{p: [r for r in split[p] if row_key(r) in selected] for p in ("dev", "test")}}


def implementation_signature(root, commit):
    """Allow orchestration-only commits while checking the executed core code."""

    def content(path):
        return subprocess.check_output(["git", "-C", str(root), "show", f"{commit}:{path}"])

    files = subprocess.check_output(
        ["git", "-C", str(root), "ls-tree", "-r", "--name-only", commit, "--", "src/sgmem", "src/groupmem"],
        text=True,
    ).splitlines()
    if "src/sgmem/retrieval.py" in files:
        selected = ["src/sgmem/data.py", "src/sgmem/retrieval.py", "src/sgmem/qa.py", "src/sgmem/runner.py"]
        selected += [
            path for path in ("src/sgmem/query_metadata.py", "src/sgmem/structured.py") if path in files
        ]
    else:
        selected = [path for path in files if path.endswith(".py")]
    signature = {path: hashlib.sha256(content(path)).hexdigest() for path in selected}
    if {"src/sgmem/core/llm.py", "src/sgmem/llm.py", "src/groupmem/llm.py"}.intersection(files):
        return signature

    # Historical submissions kept the generator and loader inside the script.
    tree = ast.parse(content("scripts/run_local_baselines.py"))
    nodes = [
        node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "DirectClient"
    ]
    nodes += [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id in ("model", "tokenizer", "dtype", "eos_ids")
            for target in node.targets
        )
    ]
    if not any(isinstance(node, ast.ClassDef) for node in nodes):
        raise ValueError("Cannot verify local generation implementation")
    signature["local_generation_ast"] = hashlib.sha256(
        "\n".join(ast.dump(node, include_attributes=False) for node in nodes).encode()
    ).hexdigest()
    return signature


def merge_runs(parts, split_path, output, project_root, *, methods=("bm25", "dense"), partition="all"):
    """Merge completed method directories, refusing missing IDs or mixed protocols."""
    output, split_path = Path(output), Path(split_path)
    if output.exists():
        raise ValueError("Aggregate output already exists")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    partition_map(split)  # Validate the full reference before restricting its scope.
    if partition not in ("dev", "test", "all"):
        raise ValueError("Invalid aggregation partition")
    if not methods or len(set(methods)) != len(methods) or set(methods) - {*METHODS, *PRECOMPUTED_METHODS}:
        raise ValueError("Invalid aggregation methods")
    if partition != "all":
        split["test" if partition == "dev" else "dev"] = []
    expected = partition_map(split)
    if not expected:
        raise ValueError("Empty reference split")
    records = {method: {} for method in methods}
    provenance, resource_runs = [], {}
    ranking_fingerprints = {}
    reference_protocol = reference_runtime = reference_implementation = None
    for raw_part in parts:
        part = Path(raw_part).resolve()
        manifest = json.loads((part / "manifest.json").read_text(encoding="utf-8"))
        config = manifest["config"]
        method = config["method"]
        if method not in records or manifest["status"] != "complete":
            raise ValueError(f"Incomplete or unknown method: {part}")
        if config["partition"] != partition or config["limit"] is not None:
            raise ValueError("Aggregated shards must cover the requested partition without a limit")
        protocol = {
            k: v
            for k, v in config.items()
            if k not in {"method", "output", "project_root", "benchmark", "split", "resume", "precomputed"}
        }
        protocol["benchmark_commit"] = manifest["benchmark_git"]["commit"]
        protocol["inputs"] = {k: v for k, v in manifest["input_sha256"].items() if k != "split"}
        run = json.loads((part.parent / "run-config.json").read_text(encoding="utf-8"))
        runtime = {
            k: run[k]
            for k in (
                "packages",
                "model_files",
                "enable_thinking",
                "temperature",
                "top_p",
                "top_k",
                "answer_max_tokens",
                "judge_max_tokens",
                "seed_per_call",
            )
        }
        if manifest["project_git"]["status"] or manifest["benchmark_git"]["status"]:
            raise ValueError("Cannot merge uncommitted source")
        signature = implementation_signature(project_root, manifest["project_git"]["commit"])
        if reference_protocol is None:
            reference_protocol, reference_runtime, reference_implementation = protocol, runtime, signature
        elif (
            protocol != reference_protocol
            or runtime != reference_runtime
            or signature != reference_implementation
        ):
            raise ValueError("Shards differ in protocol, runtime, model, input, or core implementation")
        subset = partition_map(json.loads((part.parent / "split.json").read_text(encoding="utf-8")))
        if any(key not in expected or expected[key] != value for key, value in subset.items()):
            raise ValueError("Shard changes the frozen dev/test membership")
        if method in PRECOMPUTED_METHODS:
            rankings = manifest.get("precomputed", {})
            domains = {key[0] for key in subset}
            if set(rankings) != domains:
                raise ValueError("Precomputed ranking provenance does not cover the shard domains")
            fingerprints = ranking_fingerprints.setdefault(method, {})
            for domain, artifact in rankings.items():
                identity = {
                    name: artifact[name]
                    for name in ("manifest_sha256", "ranking_sha256", "source_pack_sha256")
                }
                if fingerprints.setdefault(domain, identity) != identity:
                    raise ValueError(f"Shards use different completed rankings for {method}/{domain}")
        part_records = read_jsonl(part / "predictions.jsonl")
        if len(part_records) != manifest["expected_questions"] or len(part_records) != len(subset):
            raise ValueError("Shard record count disagrees with manifest or split")
        # 一道题既不能在分片内部重复，也不能在同一方法的不同分片间重复。
        seen = set()
        for record in part_records:
            key = row_key(record)
            if record["status"] != "ok" or record["method"] != method:
                raise ValueError("Failed record or wrong method")
            if key not in subset or record.get("partition") != expected.get(key):
                raise ValueError("Question missing from split or incorrect partition")
            if key in seen or key in records[method]:
                raise ValueError("Duplicate result across shards")
            seen.add(key)
            records[method][key] = record
        if seen != set(subset):
            raise ValueError("Incomplete shard coverage")
        provenance.append(
            {
                "path": str(part),
                "commit": manifest["project_git"]["commit"],
                "method": method,
                "questions": len(part_records),
                "sha256": {
                    name: hashlib.sha256((part / name).read_bytes()).hexdigest()
                    for name in ("manifest.json", "predictions.jsonl", "metrics.json")
                },
            }
        )
        resource_runs[str(part.parent)] = {
            "gpu_hours": run.get("gpu_hours"),
            "wall_seconds": run.get("wall_seconds"),
            "gpu": run.get("CUDA_VISIBLE_DEVICES"),
        }
    if any(set(rows) != set(expected) for rows in records.values()):
        raise ValueError("Requested methods do not cover the entire frozen selection")
    output.mkdir(parents=True)
    summary = {}
    for method, rows in records.items():
        method_output = output / method
        method_output.mkdir()
        ordered = [rows[key] for key in sorted(expected)]
        (method_output / "predictions.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered), encoding="utf-8"
        )
        metrics = summarize(ordered)
        metrics.update(complete=True, expected_questions=len(expected))
        write_json_atomic(method_output / "metrics.json", metrics)
        summary[method] = metrics
    write_json_atomic(output / "split.json", split)
    write_json_atomic(output / "benchmark-summary.json", summary)
    costs = [r["gpu_hours"] for r in resource_runs.values()]
    write_json_atomic(
        output / "aggregation.json",
        {
            "complete": True,
            "parts": provenance,
            "implementation": reference_implementation,
            "protocol": reference_protocol,
            "runtime": reference_runtime,
            "resource_runs": resource_runs,
            **({"ranking_fingerprints": ranking_fingerprints} if ranking_fingerprints else {}),
            "gpu_hours": sum(costs) if all(cost is not None for cost in costs) else None,
            "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
            "merged_split_sha256": hashlib.sha256((output / "split.json").read_bytes()).hexdigest(),
        },
    )
    return summary
