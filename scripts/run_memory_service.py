"""Run a local non-thinking Qwen service only for the lifetime of one worker command."""

# Part 3 建库阶段使用的本机 Qwen 服务封装。与正式 QA 的
# run_local_baselines.py 分属两个运行入口，依赖版本与耗时各自记录。
# 生命周期为校验模板 -> 启服务 -> 等健康检查 -> 跑 worker -> 释放服务进程组。

import argparse
import hashlib
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

from sgmem.core.constants import QWEN_MODEL, QWEN_PORT
from sgmem.core.io import write_json_atomic


def _signal_group(group, signum):
    try:
        os.killpg(group, signum)
    except ProcessLookupError:
        return False
    return True


def _stop_server(process):
    """Stop the server session, including any workers that outlive its leader."""
    # 先 TERM 给工作进程退出机会，再 KILL 清理残留。仅看主 PID 已退出
    # 不能证明 vLLM 的其他进程已经释放显存，因此检查整个进程组。
    deadline = time.monotonic() + 6
    if _signal_group(process.pid, signal.SIGTERM):
        while True:
            process.poll()  # Reap an exited leader while checking for its surviving workers.
            remaining = deadline - time.monotonic()
            if not _signal_group(process.pid, 0):
                break
            if remaining <= 0:
                _signal_group(process.pid, signal.SIGKILL)
                break
            time.sleep(min(0.1, remaining))
    process.wait(timeout=max(0, deadline - time.monotonic()) + 1)


def run(args):
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if (
        not command
        or not 0 < args.memory_fraction <= 1
        or min(args.max_sequences, args.max_batched_tokens, args.context_length) < 1
    ):
        raise ValueError("Provide a worker command, valid GPU memory fraction and positive batch limits")
    # 提前确认端口可绑定，避免先建输出目录、加载模型后才发现端口冲突。
    with socket.socket() as probe:
        # Match the HTTP server: closed connections must not block the next stage.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))
    args.output.mkdir(parents=True, exist_ok=False)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    template = "{%- set enable_thinking = false -%}" + tokenizer.chat_template
    example = [
        {"role": "system", "content": "Read the supplied data."},
        {"role": "user", "content": "A question is not a fact."},
    ]
    # 给 vLLM 的模板固定非思考模式，并用 tokenizer 对样例核对实际 token 一致性。
    expected = tokenizer.apply_chat_template(example, enable_thinking=False, add_generation_prompt=True)
    actual = tokenizer.apply_chat_template(example, chat_template=template, add_generation_prompt=True)
    if actual != expected:
        raise ValueError("Service template differs from the frozen non-thinking tokenizer")
    template_path = args.output / "chat-template.jinja"
    template_path.write_text(template, encoding="utf-8")
    server_command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(args.model),
        "--served-model-name",
        QWEN_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(args.context_length),
        "--gpu-memory-utilization",
        str(args.memory_fraction),
        "--max-num-seqs",
        str(args.max_sequences),
        "--max-num-batched-tokens",
        str(args.max_batched_tokens),
        "--generation-config",
        "vllm",
        "--chat-template",
        str(template_path),
        "--disable-log-requests",
    ]
    if not args.cuda_graphs:
        server_command.append("--enforce-eager")
    # 服务命令、worker 命令、可见卡、依赖与模板哈希构成这次建库的运行身份。
    manifest = {
        "server_command": server_command,
        "worker_command": command,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "runtime_versions": {name: version(name) for name in ("torch", "transformers", "vllm")},
        "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "starting",
    }
    record = args.output / "service.json"
    write_json_atomic(record, manifest, ensure_ascii=True)
    process = None
    started = time.monotonic()
    launching, closing, interrupted = False, False, None

    def stop(signum, frame):
        # 在创建子进程的短窗口先记下信号，取得句柄后再退出，确保 finally 能清理它。
        nonlocal interrupted
        if closing or interrupted is not None:
            return
        interrupted = signum
        if not launching:
            raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        with (args.output / "server.log").open("x") as log:
            launching = True
            process = subprocess.Popen(
                server_command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            launching = False
            if interrupted is not None:
                raise SystemExit(128 + interrupted)
            # HTTP 健康检查通过才交给 worker；模型加载失败和超时均留下显式状态。
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"Qwen server exited {process.returncode}; see {args.output / 'server.log'}"
                    )
                try:
                    with urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(2)
            else:
                raise TimeoutError("Qwen did not become ready within ten minutes")
            manifest.update(status="ready", loading_seconds=time.monotonic() - started)
            write_json_atomic(record, manifest, ensure_ascii=True)
            # Index workers use CPU embeddings/compression; the service alone owns the GPU.
            # worker 通过本机 HTTP 调用 Qwen；其向量编码和压缩使用 CPU。
            environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            result = subprocess.run(command, env=environment, check=False)
            manifest.update(
                status="complete" if result.returncode == 0 else "failed", worker_exit_code=result.returncode
            )
            return result.returncode
    finally:
        # worker 退出后执行服务回收，并记录包含加载与失败的总墙钟时间。
        closing = True
        try:
            if process is not None:
                _stop_server(process)
        except Exception:
            manifest["status"] = "cleanup_failed"
            raise
        finally:
            if manifest["status"] in ("starting", "ready"):
                manifest["status"] = "interrupted_or_failed"
            manifest.update(
                total_seconds=time.monotonic() - started, ended_at_utc=datetime.now(timezone.utc).isoformat()
            )
            write_json_atomic(record, manifest, ensure_ascii=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=QWEN_PORT)
    parser.add_argument("--memory-fraction", type=float, default=0.38)
    parser.add_argument("--max-sequences", type=int, default=8)
    parser.add_argument("--max-batched-tokens", type=int, default=4096)
    parser.add_argument(
        "--context-length",
        type=int,
        default=8192,
        help="Server input plus output token limit; use 16384 for LightMem sleep",
    )
    parser.add_argument(
        "--cuda-graphs",
        action="store_true",
        help="Allow vLLM compilation and CUDA graphs when a full card has sufficient memory",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    raise SystemExit(run(parser.parse_args()))
