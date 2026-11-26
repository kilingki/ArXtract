"""OpenAI-compatible local LLM client targeting InferSwap / Qwen3.8-27B."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import httpx

from arxtract.config import AppConfig
from arxtract.schemas import LLMCallRecord

logger = logging.getLogger(__name__)
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL | re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
T = TypeVar("T")
S = TypeVar("S")
R = TypeVar("R")


class LLMError(Exception):
    """Base error raised for LLM client failures."""


class LLMConnectionError(LLMError):
    """Raised when connecting to or reading from the LLM endpoint fails."""


class LLMHTTPError(LLMError):
    """Raised when the LLM or InferSwap endpoint returns a non-200 HTTP status."""

    def __init__(self, status_code: int, message: str, *, code: str | None = None, body: str = "") -> None:
        self.status_code = status_code
        self.code = code
        self.body = body
        super().__init__(message)


class LLMResponseTruncatedError(LLMError):
    """Raised when generation stops due to max_tokens (finish_reason == 'length')."""


class LLMProtocolError(LLMError):
    """Raised when the response structure or JSON payload violates contract."""


class LLMValidationError(LLMError):
    """Raised when structured output fails schema or invariant validation."""


@dataclass(frozen=True)
class LLMResponse:
    """Parsed response metadata and content from a single chat completion call."""

    content: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    duration_sec: float
    raw_response: dict[str, Any]


class LLMClient(Protocol):
    """Minimal protocol implemented by the live HTTP client and test doubles."""

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = True,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        enable_thinking: bool | None = None,
        stage: str = "",
        label: str = "",
        prompt_version: str = "",
    ) -> LLMResponse: ...

    def drain_records(self) -> list[LLMCallRecord]: ...


def find_cjk_leakage(text: str, *, allow_from_source: str = "") -> list[str]:
    """Return unique CJK Unified Ideograph runs in text absent from allow_from_source."""
    runs = _CJK_RUN_RE.findall(text)
    if not runs:
        return []
    leaked = [run for run in runs if not allow_from_source or run not in allow_from_source]
    return list(dict.fromkeys(leaked))


def parse_json_response(content: str) -> dict[str, Any]:
    """Strictly parse a JSON object from LLM text, stripping outer markdown fences only."""
    text = content.strip()
    match = _FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        snippet = text[:240].replace("\n", "\\n")
        raise LLMProtocolError(f"Expected JSON object from LLM, got invalid JSON: {exc}. Snippet: {snippet!r}") from exc
    if not isinstance(parsed, dict):
        raise LLMProtocolError(f"Expected top-level JSON object (dict), got {type(parsed).__name__}")
    return parsed


def _optional_int(mapping: dict[str, Any], key: str) -> int | None:
    value = mapping.get(key)
    if type(value) is int:
        return value
    return None


def _format_http_error(status_code: int, body_text: str) -> tuple[str | None, str]:
    try:
        parsed = json.loads(body_text) if body_text else {}
    except json.JSONDecodeError:
        parsed = {}
    if isinstance(parsed, dict):
        if parsed.get("src") == "inferswap":
            code = parsed.get("code")
            err = parsed.get("error")
            return (str(code) if code is not None else None), f"InferSwap HTTP {status_code} ({code}): {err}"
        if "detail" in parsed:
            return None, f"LLM HTTP {status_code}: {parsed['detail']}"
        err_obj = parsed.get("error")
        if isinstance(err_obj, dict):
            code = err_obj.get("code")
            msg = err_obj.get("message") or err_obj
            return (str(code) if code is not None else None), f"LLM HTTP {status_code}: {msg}"
        if err_obj is not None:
            return None, f"LLM HTTP {status_code}: {err_obj}"
    snippet = body_text[:300].strip()
    return None, f"LLM HTTP {status_code}: {snippet or 'empty error response'}"


class OpenAICompatibleLLMClient:
    """Synchronous OpenAI-compatible HTTP client tested against InferSwap + vLLM."""

    def __init__(self, config: AppConfig, *, http_client: httpx.Client | None = None) -> None:
        self._config = config
        self._owns_client = http_client is None
        limits = httpx.Limits(
            max_connections=max(8, config.llm_concurrency * 2),
            max_keepalive_connections=max(4, config.llm_concurrency),
        )
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(
                config.llm_timeout_sec,
                connect=min(10.0, config.llm_timeout_sec),
            ),
            limits=limits,
        )
        self._records: list[LLMCallRecord] = []
        self._records_lock = threading.Lock()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def drain_records(self) -> list[LLMCallRecord]:
        with self._records_lock:
            drained = list(self._records)
            self._records.clear()
        return drained

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = True,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        enable_thinking: bool | None = None,
        stage: str = "",
        label: str = "",
        prompt_version: str = "",
    ) -> LLMResponse:
        effective_max_tokens = self._config.llm_max_tokens if max_tokens is None else max_tokens
        if not (1 <= effective_max_tokens <= 4096):
            raise ValueError(
                f"max_tokens must be in 1..4096 for local runtime, got {effective_max_tokens}"
            )
        effective_temp = self._config.llm_temperature if temperature is None else temperature
        effective_thinking = (
            self._config.llm_enable_thinking if enable_thinking is None else enable_thinking
        )

        payload: dict[str, Any] = {
            "model": self._config.llm_model,
            "messages": messages,
            "max_tokens": effective_max_tokens,
            "temperature": effective_temp,
            "chat_template_kwargs": {"enable_thinking": effective_thinking},
        }
        if json_mode:
            if json_schema is not None and self._config.llm_use_json_schema:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": json_schema,
                        "strict": True,
                    },
                }
            elif self._config.llm_use_json_mode:
                payload["response_format"] = {"type": "json_object"}

        started = time.perf_counter()
        try:
            response = self._client.post(self._config.llm_url, json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise LLMConnectionError(f"Failed calling {self._config.llm_url}: {exc}") from exc
        duration = round(time.perf_counter() - started, 3)

        if response.status_code != 200:
            code, msg = _format_http_error(response.status_code, response.text)
            raise LLMHTTPError(response.status_code, msg, code=code, body=response.text)

        try:
            raw = response.json()
        except ValueError as exc:
            raise LLMProtocolError(f"LLM endpoint returned non-JSON body: {response.text[:240]!r}") from exc

        if not isinstance(raw, dict):
            raise LLMProtocolError(f"Expected JSON object response, got {type(raw).__name__}")

        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LLMProtocolError("LLM response missing non-empty 'choices' list")

        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            finish_reason = str(finish_reason)

        message = choice.get("message")
        if not isinstance(message, dict):
            raise LLMProtocolError("LLM choice[0] missing 'message' object")

        usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
        prompt_tokens = _optional_int(usage, "prompt_tokens")
        completion_tokens = _optional_int(usage, "completion_tokens")
        total_tokens = _optional_int(usage, "total_tokens")

        with self._records_lock:
            self._records.append(
                LLMCallRecord(
                    stage=stage,
                    label=label,
                    prompt_version=prompt_version,
                    model=self._config.llm_model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    duration_sec=duration,
                    finish_reason=finish_reason,
                )
            )

        if finish_reason == "length":
            raise LLMResponseTruncatedError(
                f"LLM response truncated at max_tokens={effective_max_tokens} "
                f"(stage={stage!r}, label={label!r})"
            )

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            hint = " (reasoning_content was present)" if isinstance(reasoning, str) and reasoning.strip() else ""
            raise LLMProtocolError(
                f"LLM returned empty message.content{hint} (stage={stage!r}, label={label!r})"
            )

        return LLMResponse(
            content=content,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            duration_sec=duration,
            raw_response=raw,
        )


def run_bounded(
    items: Sequence[S],
    worker: Callable[[S], R],
    *,
    max_workers: int,
) -> list[R]:
    """Run worker over items with bounded thread concurrency while preserving input order."""
    if max_workers <= 1 or len(items) <= 1:
        return [worker(item) for item in items]

    results: list[R | None] = [None] * len(items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as executor:
        future_to_idx = {executor.submit(worker, item): idx for idx, item in enumerate(items)}
        try:
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()
        except Exception:
            for fut in future_to_idx:
                fut.cancel()
            raise
    return [res for res in results]  # type: ignore[misc]


def _truncate_for_feedback(text: str, *, head: int = 600, tail: int = 1000) -> str:
    if len(text) <= head + tail:
        return text
    return f"{text[:head]}\n... (middle omitted) ...\n{text[-tail:]}"


def complete_with_retry(
    llm: LLMClient,
    messages: list[dict[str, str]],
    validator: Callable[[LLMResponse], T],
    *,
    config: AppConfig,
    json_mode: bool = True,
    json_schema: dict[str, Any] | None = None,
    schema_name: str = "response",
    enable_thinking: bool | None = None,
    stage: str = "",
    label: str = "",
    prompt_version: str = "",
    allow_cjk_source: str = "",
    check_cjk: bool = True,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> tuple[LLMResponse, T]:
    """Call llm.complete with bounded self-healing retries on protocol/validation/CJK errors."""
    working_messages = list(messages)
    current_thinking = enable_thinking
    for attempt in range(config.llm_max_retries + 1):
        call_label = label if attempt == 0 else f"{label}:retry{attempt}"
        resp: LLMResponse | None = None
        call_kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "json_mode": json_mode,
            "stage": stage,
            "label": call_label,
            "prompt_version": prompt_version,
        }
        if current_thinking is not None:
            call_kwargs["enable_thinking"] = current_thinking
        if json_schema is not None and config.llm_use_json_schema:
            call_kwargs["json_schema"] = json_schema
            call_kwargs["schema_name"] = schema_name

        try:
            resp = llm.complete(working_messages, **call_kwargs)
            result = validator(resp)
        except (LLMProtocolError, LLMValidationError, LLMResponseTruncatedError) as exc:
            if attempt >= config.llm_max_retries:
                raise
            effective_thinking = (
                config.llm_enable_thinking if current_thinking is None else current_thinking
            )
            if effective_thinking and (
                isinstance(exc, LLMResponseTruncatedError)
                or (isinstance(exc, LLMProtocolError) and "reasoning_content" in str(exc))
            ):
                current_thinking = False
            working_messages = list(messages)
            if isinstance(exc, LLMResponseTruncatedError):
                working_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous response was truncated at max_tokens ({exc}). "
                            "Return a more concise, complete, and valid response."
                        ),
                    }
                )
            else:
                if resp is not None and resp.content.strip():
                    working_messages.append(
                        {"role": "assistant", "content": _truncate_for_feedback(resp.content)}
                    )
                working_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed validation: {exc}\n"
                            "Fix this error and return the complete, valid output."
                        ),
                    }
                )
            continue

        if check_cjk and config.llm_detect_cjk_leakage and config.output_language == "ko":
            leaked = find_cjk_leakage(resp.content, allow_from_source=allow_cjk_source)
            if leaked:
                if attempt < config.llm_max_retries:
                    working_messages = list(messages)
                    working_messages.append(
                        {"role": "assistant", "content": _truncate_for_feedback(resp.content)}
                    )
                    working_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous output contained unexpected Chinese/Hanzi characters "
                                f"({', '.join(leaked[:5])}). Rewrite the complete output strictly in "
                                "natural Korean and English technical terms with zero Chinese/Hanzi characters."
                            ),
                        }
                    )
                    continue
                logger.warning(
                    "CJK leakage detected on final attempt (stage=%r, label=%r): %s",
                    stage,
                    call_label,
                    leaked[:5],
                )

        return resp, result

    raise AssertionError("Unreachable retry loop exit")


def run_bounded(
    items: Sequence[S],
    worker: Callable[[S], R],
    *,
    max_workers: int,
) -> list[R]:
    """Execute worker over items with bounded concurrency, preserving exact input order."""
    if max_workers <= 1 or len(items) <= 1:
        return [worker(item) for item in items]

    results: list[R | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        future_to_idx = {pool.submit(worker, item): idx for idx, item in enumerate(items)}
        try:
            for fut in as_completed(future_to_idx):
                results[future_to_idx[fut]] = fut.result()
        except Exception:
            for fut in future_to_idx:
                fut.cancel()
            raise
    return results  # type: ignore[return-value]
