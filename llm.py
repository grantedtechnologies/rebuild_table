"""One LLM interface for the table builder. Backend is chosen by env only.

LLM_BACKEND=ollama  local Ollama at OLLAMA_URL (default http://127.0.0.1:11434)
LLM_BACKEND=runpod  RunPod Qwen; needs RUNPOD_ENDPOINT_URL and RUNPOD_API_KEY
                    (existing names runpods_llm_endpoint / runpods_llm_api_key
                    also work, so switching stays an env change)
LLM_BACKEND=none    refuse every generate() call; used by no-LLM experiments

Both backends use the same model name (qwen3:8b), temperature 0.7, JSON
output, and thinking mode turned off. Switching later is only an env change.
Credentials are read from the environment and never logged.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

logger = logging.getLogger("rebuild_table.llm")

MODEL = "qwen3:8b"
TEMPERATURE = 0.7
TIMEOUT_S = 180  # RunPod queue + cold start can exceed two minutes
RETRIES = 2  # extra tries after the first failure
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

# Filled by generate(); the experiment report prints these at the end.
CALLS = 0
TOTAL_S = 0.0
_COUNTER_LOCK = threading.Lock()
_SLOT_LOCK = threading.Lock()
_SLOTS = None


def _call_slots():
    """Cap in-flight LLM calls so word-level threads share one Ollama budget."""
    global _SLOTS
    with _SLOT_LOCK:
        if _SLOTS is None:
            _SLOTS = threading.Semaphore(concurrency())
        return _SLOTS


def require_ollama():
    """This experiment is local-only. Stop before any RunPod call."""
    if backend() != "ollama":
        raise SystemExit('LLM_BACKEND must be "ollama" for this experiment')


def backend() -> str:
    name = (os.getenv("LLM_BACKEND") or "ollama").strip().lower()
    if name not in ("ollama", "runpod", "none"):
        raise RuntimeError('LLM_BACKEND must be "ollama", "runpod", or "none"')
    return name


def ollama_url() -> str:
    return (os.getenv("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")


def concurrency() -> int:
    """How many Ollama/RunPod calls to run at once. Override with LLM_CONCURRENCY."""
    raw = (os.getenv("LLM_CONCURRENCY") or "").strip()
    if raw:
        return max(1, int(raw))
    return 8


def _first_env(*names: str) -> str:
    for name in names:
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return ""


def _runpod_url() -> str:
    url = _first_env(
        "RUNPOD_ENDPOINT_URL",
        "runpods_llm_endpoint",
        "runpods-llm-endpoint",
        "RUNPOD_LLM_ENDPOINT",
    ).rstrip("/")
    if not url:
        raise RuntimeError("RUNPOD_ENDPOINT_URL is not set")
    # Accept a bare endpoint id as well as a full URL.
    if not url.startswith(("http://", "https://")):
        url = f"https://api.runpod.ai/v2/{url}"
    for suffix in ("/runsync", "/run", "/openai/v1"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    return url


def _runpod_key() -> str:
    key = _first_env(
        "RUNPOD_API_KEY",
        "runpods_llm_api_key",
        "runpods-llm-api-key",
        "RUNPOD_LLM_API_KEY",
        "runpod-api-key",
    )
    if not key:
        raise RuntimeError("RUNPOD_API_KEY is not set")
    return key


def _strip_thinking(text: str) -> str:
    text = _THINK_RE.sub("", text or "").strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    return text


def parse_json(text: str):
    """Parse a JSON object or array from model text, ignoring think tags."""
    cleaned = _strip_thinking(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start_obj, end_obj = cleaned.find("{"), cleaned.rfind("}")
        start_arr, end_arr = cleaned.find("["), cleaned.rfind("]")
        if start_arr != -1 and (start_obj == -1 or start_arr < start_obj) and end_arr > start_arr:
            return json.loads(cleaned[start_arr : end_arr + 1])
        if start_obj != -1 and end_obj > start_obj:
            return json.loads(cleaned[start_obj : end_obj + 1])
        raise


def _ollama_chat(prompt: str, system: str | None) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = requests.post(
        f"{ollama_url()}/api/chat",
        json={
            "model": MODEL,
            "stream": False,
            "think": False,  # Qwen3 thinking mode off
            "options": {"temperature": TEMPERATURE},
            "messages": messages,
        },
        timeout=TIMEOUT_S,
    )
    response.raise_for_status()
    return ((response.json().get("message") or {}).get("content")) or ""


def _runpod_headers() -> dict:
    return {
        "Authorization": f"Bearer {_runpod_key()}",
        "Content-Type": "application/json",
    }


def _extract_runpod_text(output) -> str:
    """Pull assistant text out of the RunPod vLLM payload."""
    if isinstance(output, list) and output:
        return _extract_runpod_text(output[0])
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        choices = output.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    return msg["content"]
                tokens = first.get("tokens")
                if isinstance(tokens, list) and tokens:
                    return "".join(str(t) for t in tokens)
                if isinstance(first.get("text"), str):
                    return first["text"]
        if isinstance(output.get("text"), str):
            return output["text"]
    raise RuntimeError(f"unexpected RunPod output shape: {str(output)[:200]}")


def _poll_runpod(job_id: str, deadline: float) -> dict:
    sleep_s = 0.4
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("RunPod LLM job timed out")
        time.sleep(min(sleep_s, remaining))
        sleep_s = min(sleep_s * 1.4, 2.0)
        response = requests.get(
            f"{_runpod_url()}/status/{job_id}",
            headers=_runpod_headers(),
            timeout=min(30.0, max(5.0, remaining)),
        )
        response.raise_for_status()
        data = response.json()
        if data.get("status") in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            return data


def _runpod_chat(prompt: str, system: str | None) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    # This worker speaks RunPod serverless vLLM (/runsync), not the OpenAI path.
    body = {
        "input": {
            "messages": messages,
            "sampling_params": {
                "temperature": TEMPERATURE,
                "max_tokens": 512,
            },
            # Qwen3 thinking off, same as Ollama's think:false.
            "chat_template_kwargs": {"enable_thinking": False},
        }
    }
    deadline = time.perf_counter() + TIMEOUT_S
    response = requests.post(
        f"{_runpod_url()}/runsync",
        headers=_runpod_headers(),
        json=body,
        timeout=TIMEOUT_S,
    )
    response.raise_for_status()
    data = response.json()
    status = data.get("status")
    if status not in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
        job_id = data.get("id")
        if not job_id:
            raise RuntimeError(f"RunPod returned status {status!r} without a job id")
        data = _poll_runpod(job_id, deadline)
        status = data.get("status")
    if status != "COMPLETED":
        raise RuntimeError(f"RunPod LLM status={status}: {str(data.get('error') or data)[:200]}")
    return _extract_runpod_text(data.get("output"))


def generate(prompt: str, *, system: str | None = None, word: str = "", sense: str = "") -> str:
    """One completion. Retries twice, then raises. Failures name the word/sense."""
    # Check on every call, not only at startup, so a mid-run env change cannot
    # sneak a request through after a no-LLM experiment has started.
    if backend() == "none":
        raise RuntimeError('LLM_BACKEND is "none"; generate() is disabled')
    last_error = None
    # Same prompt on both backends. /no_think is Qwen3's switch for thinking off;
    # this RunPod worker ignored chat_template_kwargs and still emitted <think>.
    prompt = f"{prompt.rstrip()}\n/no_think"
    started = time.perf_counter()
    global CALLS, TOTAL_S
    with _call_slots():
        for attempt in range(1, RETRIES + 2):
            try:
                # Recheck before every attempt in case the env changed mid-call.
                if backend() == "none":
                    raise RuntimeError('LLM_BACKEND is "none"; generate() is disabled')
                with _COUNTER_LOCK:
                    CALLS += 1
                if backend() == "runpod":
                    text = _runpod_chat(prompt, system)
                else:
                    text = _ollama_chat(prompt, system)
                if not (text or "").strip():
                    raise RuntimeError("empty LLM response")
                with _COUNTER_LOCK:
                    TOTAL_S += time.perf_counter() - started
                return _strip_thinking(text)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "LLM failure word=%s sense=%s attempt=%s/%s: %s",
                    word or "-",
                    sense or "-",
                    attempt,
                    RETRIES + 1,
                    exc,
                )
                if attempt <= RETRIES:
                    time.sleep(min(2 ** attempt, 8))
        with _COUNTER_LOCK:
            TOTAL_S += time.perf_counter() - started
        raise RuntimeError(
            f"LLM failed for word={word or '-'} sense={sense or '-'}: {last_error}"
        )


def generate_json(prompt: str, *, system: str | None = None, word: str = "", sense: str = ""):
    """generate(), then parse JSON with the shared parser."""
    return parse_json(generate(prompt, system=system, word=word, sense=sense))


def generate_many(jobs: list[dict], *, max_workers: int | None = None) -> list[dict]:
    """Run generate() concurrently.

    Each job is {prompt, system?, word?, sense?}. Each result is the job plus
    text or error. One failure does not cancel the others.
    """
    if not jobs:
        return []
    workers = max_workers or concurrency()
    results = [None] * len(jobs)

    def _one(index, job):
        try:
            text = generate(
                job["prompt"],
                system=job.get("system"),
                word=job.get("word") or "",
                sense=job.get("sense") or "",
            )
            return index, {**job, "text": text, "error": None}
        except Exception as exc:
            return index, {**job, "text": None, "error": str(exc)}

    with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = [pool.submit(_one, i, job) for i, job in enumerate(jobs)]
        for future in as_completed(futures):
            index, row = future.result()
            results[index] = row
    return results


def ping() -> bool:
    """True when the chosen backend answers."""
    try:
        if backend() == "none":
            return False
        if backend() == "runpod":
            response = requests.get(
                f"{_runpod_url()}/health",
                headers={"Authorization": f"Bearer {_runpod_key()}"},
                timeout=10,
            )
            return response.status_code < 500
        response = requests.get(f"{ollama_url()}/api/tags", timeout=5)
        response.raise_for_status()
        names = [m.get("name") or "" for m in response.json().get("models") or []]
        return any(name == MODEL or name.startswith(MODEL) for name in names)
    except Exception:
        return False
