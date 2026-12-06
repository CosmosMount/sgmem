"""Artifact I/O and reproducibility helpers shared by experiment entry points."""

import hashlib
import json
import os
import subprocess
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path, *, with_digest=False):
    if with_digest:
        data = Path(path).read_bytes()
        return [json.loads(line) for line in data.splitlines() if line.strip()], hashlib.sha256(
            data
        ).hexdigest()
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@contextmanager
def _atomic_file(path, mode, **options):
    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode, dir=path.parent, prefix=f".{path.name}.", delete=False, **options
        ) as handle:
            temporary = Path(handle.name)
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json_atomic(path, value, **options):
    settings = {"indent": 2, "ensure_ascii": False, **options}
    with _atomic_file(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, **settings)
        handle.write("\n")


def write_npz_atomic(path, **arrays):
    import numpy as np

    with _atomic_file(path, "wb") as handle:
        np.savez(handle, **arrays)


def dir_lock(path, *, timeout=0):
    return FileLock(str(path), timeout=timeout)


def package_versions(packages):
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def model_fingerprint(path, suffixes, *, recursive=True):
    path = Path(path)
    files = path.rglob("*") if recursive else path.iterdir()
    return {
        item.relative_to(path).as_posix(): file_sha256(item)
        for item in sorted(files)
        if item.is_file() and item.suffix in suffixes
    }


def git_info(path: Path) -> dict:
    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "-C", str(path), *args], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--porcelain")}


def read_checkpoint(path: Path) -> list[dict]:
    """Recover only an incomplete final write, preserving the discarded bytes."""
    # 不负责判定题号/方法是否属于当前实验，语义身份由 run 随后验证。
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    records = []
    offset = 0
    for i, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if i != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError(f"Corrupt checkpoint at line {i + 1}: {path}")
            tail = path.with_name(f"interrupted-tail-{time.time_ns()}.bin")
            tail.write_bytes(line)
            with path.open("r+b") as handle:
                handle.truncate(offset)
            break
        offset += len(line)
    else:
        if raw and not raw.endswith(b"\n"):
            with path.open("ab") as handle:
                handle.write(b"\n")
    return records


@contextmanager
def import_path(path):
    """Make a checked upstream importable during adapter initialization."""
    import sys

    entry = str(path)
    sys.path.insert(0, entry)
    try:
        yield
    finally:
        sys.path.remove(entry)


def read_complete_manifest(path):
    data = Path(path).read_bytes()
    manifest = json.loads(data)
    if not isinstance(manifest, dict) or manifest.get("status") != "complete":
        raise ValueError(f"Index is incomplete: {path}")
    return manifest, hashlib.sha256(data).hexdigest()


def require_local_model(path, revision, name):
    if not path or not revision or not (Path(path) / "config.json").is_file():
        raise ValueError(f"Provide a local {name} directory and its pinned revision")
    return Path(path).resolve()


def write_jsonl_atomic(path, rows):
    with _atomic_file(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
