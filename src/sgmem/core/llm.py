"""Chat clients and validation for local model services."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from http.client import HTTPConnection
from ipaddress import ip_address
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def validate_loopback_v1(url, *, require_port=False):
    parsed = urlsplit(url)
    try:
        loopback = parsed.hostname == "localhost" or ip_address(parsed.hostname or "").is_loopback
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Use a loopback OpenAI-compatible HTTP endpoint ending in /v1") from exc
    if (
        parsed.scheme != "http"
        or not loopback
        or parsed.path.rstrip("/") != "/v1"
        or (require_port and not port)
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Use a loopback OpenAI-compatible HTTP endpoint ending in /v1")
    return parsed


class LoopbackChatClient:
    """Use a direct connection so proxy or redirect settings cannot change the service."""

    def __init__(self, endpoint, *, timeout=180):
        self.endpoint = validate_loopback_v1(endpoint)
        self.timeout = timeout

    def request(self, path, payload=None, *, api_key=None):
        conn = HTTPConnection(self.endpoint.hostname, self.endpoint.port or 80, timeout=self.timeout)
        try:
            if payload is None:
                conn.request("GET", path)
            else:
                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                conn.request("POST", path, json.dumps(payload).encode(), headers)
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"Local model service returned HTTP {response.status} on {path}")
                return json.load(response)
        finally:
            conn.close()

    def chat(self, payload, *, api_key=None):
        return self.request(self.endpoint.path.rstrip("/") + "/chat/completions", payload, api_key=api_key)


def validate_usage(choice, usage, prompt_tokens, max_tokens):
    completion = usage.get("completion_tokens")
    message = choice["message"]
    return (
        type(usage.get("prompt_tokens")) is int
        and usage["prompt_tokens"] == prompt_tokens
        and type(completion) is int
        and 0 < completion <= max_tokens
        and not message.get("reasoning_content")
        and not message.get("reasoning")
    )


@dataclass(frozen=True)
class CompletionResult:
    text: str
    usage: dict | None = None
    finish_reason: str | None = None


class ChatClient(Protocol):
    def complete(
        self, system_prompt: str, user_prompt: str, max_tokens: int, *, context: dict | None = None
    ) -> CompletionResult: ...


class LocalClient:
    """Minimal client for a locally hosted chat-completions endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 120,
        temperature: float = 0.2,
        api_key: str | None = None,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.api_key = api_key
        try:
            self.loopback = LoopbackChatClient(base_url, timeout=timeout)
        except ValueError:
            self.loopback = None

    def complete(
        self, system_prompt: str, user_prompt: str, max_tokens: int, *, context: dict | None = None
    ) -> CompletionResult:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }
        if self.loopback is not None:
            data = self.loopback.chat(payload, api_key=self.api_key)
        else:
            data = self._request(payload)
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Chat completion response has no message content") from exc
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Chat completion response has empty message content")
        usage = data.get("usage")
        finish_reason = choice.get("finish_reason")
        if (usage is not None and not isinstance(usage, dict)) or (
            finish_reason is not None and not isinstance(finish_reason, str)
        ):
            raise ValueError("Chat completion response has invalid usage or finish reason")
        return CompletionResult(content, usage, finish_reason)

    def _request(self, payload):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"Chat completion failed with HTTP status {exc.code}") from exc
        except URLError as exc:
            raise RuntimeError(f"Chat completion connection failed: {exc.reason}") from exc


class DirectClient:
    """Generate QA responses and record the prompt and token usage per stage."""

    def __init__(self, model, tokenizer, *, stage, device, seed, audit_path):
        self.model = model
        self.tokenizer = tokenizer
        self.stage = stage
        self.device = device
        self.seed = seed
        self.audit_path = audit_path
        eos_ids = model.generation_config.eos_token_id
        self.eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])

    def complete(
        self, system_prompt: str, user_prompt: str, max_tokens: int, *, context: dict | None = None
    ) -> CompletionResult:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        batch = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        n_input = batch.input_ids.shape[1]
        if n_input + max_tokens > self.model.config.max_position_embeddings:
            raise ValueError("Prompt exceeds model context; no silent truncation")
        torch.manual_seed(self.seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        call_started = time.perf_counter()
        with torch.inference_mode():
            result = self.model.generate(
                **batch,
                do_sample=True,
                temperature=0.2,
                top_p=1.0,
                top_k=0,
                max_new_tokens=max_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = result[0, n_input:]
        if not len(generated):
            raise ValueError("The local model returned no generated tokens")
        ended = int(generated[-1]) in self.eos_ids
        finish_reason = "stop" if ended else "length"
        usage = {
            "prompt_tokens": n_input,
            "completion_tokens": len(generated),
            "total_tokens": int(result.shape[1]),
        }
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "question": context,
                        "stage": self.stage,
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "max_tokens": max_tokens,
                        "output_tokens": len(generated),
                        "seconds": time.perf_counter() - call_started,
                        "finish_reason": finish_reason,
                        "usage": usage,
                    }
                )
                + "\n"
            )
        return CompletionResult(
            self.tokenizer.decode(generated, skip_special_tokens=True), usage, finish_reason
        )


def load_direct_model(path, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    return model, tokenizer
