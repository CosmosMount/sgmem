"""Build a resumable, source-traceable proposition index."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from sgmem.core.constants import QWEN_BUILD_CONTEXT, QWEN_ENDPOINT, QWEN_MODEL, QWEN_REVISION
from sgmem.core.io import (
    dir_lock,
    git_info,
    model_fingerprint,
    package_versions,
    read_checkpoint,
    read_matching_manifest,
    write_json_atomic,
)
from sgmem.core.llm import validate_loopback_v1
from sgmem.memory.schema import source_messages
from sgmem.methods.densex import extraction
from sgmem.methods.densex.extraction import (
    HttpPropositionizer,
    LocalPropositionizer,
    index_records,
)

ROOT = Path(__file__).resolve().parents[4]


def _model_identity(path):
    if not (path / "config.json").is_file():
        raise ValueError(f"Expected a local model directory containing config.json: {path}")
    return {
        "path": str(path),
        "configuration_sha256": model_fingerprint(
            path, {".json", ".txt", ".model", ".jinja"}, recursive=False
        ),
        "weight_sha256": model_fingerprint(path, {".safetensors", ".bin"}, recursive=False),
    }


def _http_service(args, model_path):
    if (
        not args.endpoint
        or not args.server_manifest
        or args.device != "cpu"
        or args.max_new_tokens != 512
        or args.model_revision != QWEN_REVISION
        or (model_path.parent.name == "snapshots" and model_path.name != args.model_revision)
    ):
        raise ValueError(
            "Qwen HTTP requires its pinned snapshot, CPU worker, 512 tokens, and the local service manifest"
        )
    manifest = json.loads(args.server_manifest.read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("Expected a vLLM service manifest object")
    command, versions = manifest.get("server_command"), manifest.get("runtime_versions")
    if (
        manifest.get("status") != "ready"
        or not isinstance(command, list)
        or not all(isinstance(argument, str) for argument in command)
        or command[1:3] != ["-m", "vllm.entrypoints.openai.api_server"]
        or not isinstance(versions, dict)
        or not all(
            isinstance(versions.get(name), str) and versions[name].strip()
            for name in ("torch", "transformers", "vllm")
        )
    ):
        raise ValueError("Expected the ready pinned vLLM service manifest with runtime versions")

    def option(flag):
        if command.count(flag) != 1 or command.index(flag) + 1 == len(command):
            raise ValueError(f"Invalid vLLM manifest option {flag}")
        return command[command.index(flag) + 1]

    endpoint = validate_loopback_v1(args.endpoint)
    required = {
        "--served-model-name": QWEN_MODEL,
        "--host": endpoint.hostname,
        "--port": str(endpoint.port or 80),
        "--max-model-len": str(QWEN_BUILD_CONTEXT),
    }
    if Path(option("--model")).resolve() != model_path or any(
        option(flag) != value for flag, value in required.items()
    ):
        raise ValueError("vLLM model path, name, endpoint, or context differs from the fixed Qwen profile")
    extractor = HttpPropositionizer(model_path, args.endpoint)
    template = Path(option("--chat-template")).read_text(encoding="utf-8")
    digest = hashlib.sha256(template.encode()).hexdigest()
    if digest != manifest.get("chat_template_sha256") or digest != extractor.chat_template_sha256:
        raise ValueError("vLLM chat template differs from the pinned non-thinking Qwen tokenizer")
    if extractor.server_version() != versions["vllm"]:
        raise ValueError("Running vLLM version differs from the service manifest")
    command[command.index("--chat-template") + 1] = digest
    command[command.index("--model") + 1] = str(model_path)
    return extractor, {
        "endpoint": args.endpoint,
        "server_command": command,
        "chat_template_sha256": digest,
        "runtime_versions": {name: versions[name] for name in ("torch", "transformers", "vllm")},
    }


def build(args):
    if min(args.max_new_tokens, args.batch_size) <= 0 or not args.model_revision.strip():
        raise ValueError("Provide positive token and batch limits and the local model revision")
    model_path = args.model.resolve()
    output = args.output.resolve()
    source = args.messages.read_bytes()
    sources = source_messages(json.loads(line) for line in source.splitlines() if line.strip())
    http = args.backend == "qwen-http"
    extractor, service = None, None
    if http:
        http_started = perf_counter()
        http_started_at = datetime.now(timezone.utc).isoformat()
        extractor, service = _http_service(args, model_path)
    elif getattr(args, "endpoint", None) is not None or getattr(args, "server_manifest", None) is not None:
        raise ValueError("--endpoint and --server-manifest apply only to qwen-http")
    identity = {
        "schema": 1,
        "input_sha256": hashlib.sha256(source).hexdigest(),
        "backend": args.backend,
        "device": args.device,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "project_commit": git_info(ROOT)["commit"],
        "runtime_versions": package_versions(("torch", "transformers", "tokenizers", "sentencepiece")),
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "extractor_sha256": hashlib.sha256(Path(extraction.__file__).read_bytes()).hexdigest(),
        "model": {**_model_identity(model_path), "declared_revision": args.model_revision},
    }
    if http:
        identity["http_service"] = service
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
    manifest_path = output / "manifest.json"
    rows_path = output / "propositions.jsonl"
    if args.resume and not manifest_path.is_file():
        raise ValueError(f"No proposition manifest to resume: {manifest_path}")
    with dir_lock(output / ".build.lock"):
        if args.resume:
            manifest = read_matching_manifest(
                manifest_path,
                {"identity": identity},
                error="Resume rejected: source, extractor, model, or generation settings changed",
            )
            for session in manifest.get("sessions", []):
                if session["status"] == "running":
                    session.update(status="interrupted", wall_seconds=None)
            if manifest["status"] == "complete":
                with rows_path.open(encoding="utf-8") as file:
                    index_records(sources, (json.loads(line) for line in file))
                return rows_path
            if manifest["status"] != "incomplete":
                raise ValueError("Resume rejected: invalid manifest status")
        else:
            manifest = {"identity": identity, "status": "incomplete", "source_count": len(sources)}
            write_json_atomic(manifest_path, manifest)

        records = index_records(sources, read_checkpoint(rows_path), partial=True)
        source_rows = list(sources.items())
        if list(records) != [key for key, _ in source_rows[: len(records)]]:
            raise ValueError("Completed propositions must follow the ordered source prefix")
        if len(records) < len(source_rows):
            session = {
                "status": "running",
                "records_before": len(records),
                "started_at_utc": http_started_at if http else datetime.now(timezone.utc).isoformat(),
            }
            manifest.setdefault("sessions", []).append(session)
            write_json_atomic(manifest_path, manifest)
            started = http_started if http else perf_counter()
            try:
                if extractor is None:
                    extractor = LocalPropositionizer(
                        model_path, args.backend, args.device, args.max_new_tokens
                    )
                first_batch = len(records) // args.batch_size * args.batch_size
                with rows_path.open("a", encoding="utf-8", newline="\n") as handle:
                    for offset in range(first_batch, len(source_rows), args.batch_size):
                        batch = dict(source_rows[offset : offset + args.batch_size])
                        batch_started = perf_counter()
                        extracted = extractor.extract_many(batch.values())
                        batch_seconds = perf_counter() - batch_started
                        indexed = index_records(batch, extracted)
                        if list(indexed) != list(batch):
                            raise ValueError("Proposition batch results do not follow the source order")
                        batch_audit = {
                            "batch_start_index": offset,
                            "batch_source_rows": len(batch),
                            "batch_generated_rows": sum(r["reason"] != "input_too_long" for r in extracted),
                            "batch_wall_seconds": batch_seconds,
                        }
                        for key, record in indexed.items():
                            if key in records:
                                continue
                            # Record batch totals once on the first appended row to avoid double-counting.
                            record.update(batch_audit)
                            batch_audit = {}
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                            handle.flush()
                            os.fsync(handle.fileno())
                            records[key] = record
            finally:
                session.update(
                    status="complete" if len(records) == len(sources) else "interrupted",
                    wall_seconds=perf_counter() - started,
                    records_after=len(records),
                    ended_at_utc=datetime.now(timezone.utc).isoformat(),
                )
                write_json_atomic(manifest_path, manifest)
        manifest.update(
            status="complete",
            record_count=len(records),
            fallback_count=sum(row["status"] == "fallback" for row in records.values()),
            timing_complete=bool(manifest.get("sessions"))
            and all(session.get("wall_seconds") is not None for session in manifest["sessions"]),
        )
        write_json_atomic(manifest_path, manifest)
    return rows_path


def configure_parser(parser):
    parser.add_argument("--messages", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--model-revision", required=True, help="Declared revision of the local model snapshot"
    )
    parser.add_argument("--backend", choices=("flan-t5", "qwen", "qwen-http"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Number of source messages per generation batch"
    )
    parser.add_argument("--endpoint", default=QWEN_ENDPOINT, help="Loopback Qwen API base URL for qwen-http")
    parser.add_argument("--server-manifest", type=Path, help="Ready local vLLM service.json for qwen-http")
    parser.add_argument("--resume", action="store_true")


def run_command(parser, args):
    print(build(args))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    run_command(parser, parser.parse_args())


if __name__ == "__main__":
    main()
