"""OpenAI-compatible local LLM client targeting InferSwap / Qwen3.8-27B."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from arxtract.config import AppConfig
from arxtract.schemas import LLMCallRecord

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL | re.IGNORECASE)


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
        stage: str = "",
        label: str = "",
        prompt_version: str = "",
    ) -> LLMResponse: ...

    def drain_records(self) -> list[LLMCallRecord]: ...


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
        self._client = http_client or httpx.Client(timeout=httpx.Timeout(config.llm_timeout_sec))
        self._records: list[LLMCallRecord] = []

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def drain_records(self) -> list[LLMCallRecord]:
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

        payload: dict[str, Any] = {
            "model": self._config.llm_model,
            "messages": messages,
            "max_tokens": effective_max_tokens,
            "temperature": effective_temp,
            "chat_template_kwargs": {"enable_thinking": self._config.llm_enable_thinking},
        }
        if json_mode and self._config.llm_use_json_mode:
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
