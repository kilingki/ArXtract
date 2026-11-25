"""Runtime configuration loaded explicitly from environment variables."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def _parse_bool(raw: str, name: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _parse_int(raw: str, name: str) -> int:
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer value for {name}: {raw!r}") from exc


def _parse_float(raw: str, name: str) -> float:
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float value for {name}: {raw!r}") from exc


@dataclass(frozen=True)
class AppConfig:
    """Explicit runtime settings for ArXtract."""

    data_dir: Path = Path("data")
    llm_url: str = "http://127.0.0.1:8095/infer?model=qwen-vlm"
    llm_model: str = "qwen3.8-27b"
    llm_timeout_sec: float = 900.0
    llm_max_tokens: int = 4096
    llm_temperature: float = 0.1
    llm_enable_thinking: bool = False
    llm_review_enable_thinking: bool = False
    llm_use_json_mode: bool = True
    llm_use_json_schema: bool = False
    llm_max_retries: int = 2
    llm_detect_cjk_leakage: bool = True
    llm_concurrency: int = 1
    enable_stage_cache: bool = True
    output_language: str = "ko"
    chunk_max_chars: int = 7500
    integrate_batch_max_units: int = 12
    integrate_batch_max_chars: int = 9000
    integrate_split_threshold: int = 45
    plan_split_threshold: int = 40

    def __post_init__(self) -> None:
        if not self.llm_url.strip():
            raise ValueError("llm_url must be non-empty")
        if not self.llm_model.strip():
            raise ValueError("llm_model must be non-empty")
        if self.llm_timeout_sec <= 0:
            raise ValueError(f"llm_timeout_sec must be positive, got {self.llm_timeout_sec}")
        if not (1 <= self.llm_max_tokens <= 4096):
            raise ValueError(
                f"llm_max_tokens must be in 1..4096 for local runtime, got {self.llm_max_tokens}"
            )
        if not (0.0 <= self.llm_temperature <= 2.0):
            raise ValueError(f"llm_temperature must be in 0.0..2.0, got {self.llm_temperature}")
        if not (0 <= self.llm_max_retries <= 5):
            raise ValueError(
                f"llm_max_retries must be in 0..5, got {self.llm_max_retries}"
            )
        if not (1 <= self.llm_concurrency <= 8):
            raise ValueError(
                f"llm_concurrency must be in 1..8, got {self.llm_concurrency}"
            )
        if self.output_language not in {"ko", "en"}:
            raise ValueError(f"output_language must be 'ko' or 'en', got {self.output_language!r}")
        if self.chunk_max_chars < 500:
            raise ValueError(f"chunk_max_chars must be >= 500, got {self.chunk_max_chars}")
        if self.integrate_batch_max_units < 2:
            raise ValueError(
                f"integrate_batch_max_units must be >= 2, got {self.integrate_batch_max_units}"
            )
        if self.integrate_batch_max_chars < 1000:
            raise ValueError(
                f"integrate_batch_max_chars must be >= 1000, got {self.integrate_batch_max_chars}"
            )
        if self.integrate_split_threshold < 5:
            raise ValueError(
                f"integrate_split_threshold must be >= 5, got {self.integrate_split_threshold}"
            )
        if self.plan_split_threshold < 5:
            raise ValueError(
                f"plan_split_threshold must be >= 5, got {self.plan_split_threshold}"
            )

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> AppConfig:
        """Build configuration from process environment (no implicit .env file loading)."""
        src = os.environ if env is None else env
        kwargs: dict[str, Any] = {}
        if "ARXTRACT_DATA_DIR" in src:
            kwargs["data_dir"] = Path(src["ARXTRACT_DATA_DIR"])
        if "ARXTRACT_LLM_URL" in src:
            kwargs["llm_url"] = src["ARXTRACT_LLM_URL"]
        if "ARXTRACT_LLM_MODEL" in src:
            kwargs["llm_model"] = src["ARXTRACT_LLM_MODEL"]
        if "ARXTRACT_LLM_TIMEOUT_SEC" in src:
            kwargs["llm_timeout_sec"] = _parse_float(
                src["ARXTRACT_LLM_TIMEOUT_SEC"], "ARXTRACT_LLM_TIMEOUT_SEC"
            )
        if "ARXTRACT_LLM_MAX_TOKENS" in src:
            kwargs["llm_max_tokens"] = _parse_int(
                src["ARXTRACT_LLM_MAX_TOKENS"], "ARXTRACT_LLM_MAX_TOKENS"
            )
        if "ARXTRACT_LLM_TEMPERATURE" in src:
            kwargs["llm_temperature"] = _parse_float(
                src["ARXTRACT_LLM_TEMPERATURE"], "ARXTRACT_LLM_TEMPERATURE"
            )
        if "ARXTRACT_LLM_ENABLE_THINKING" in src:
            kwargs["llm_enable_thinking"] = _parse_bool(
                src["ARXTRACT_LLM_ENABLE_THINKING"], "ARXTRACT_LLM_ENABLE_THINKING"
            )
        if "ARXTRACT_LLM_REVIEW_ENABLE_THINKING" in src:
            kwargs["llm_review_enable_thinking"] = _parse_bool(
                src["ARXTRACT_LLM_REVIEW_ENABLE_THINKING"], "ARXTRACT_LLM_REVIEW_ENABLE_THINKING"
            )
        if "ARXTRACT_LLM_USE_JSON_MODE" in src:
            kwargs["llm_use_json_mode"] = _parse_bool(
                src["ARXTRACT_LLM_USE_JSON_MODE"], "ARXTRACT_LLM_USE_JSON_MODE"
            )
        if "ARXTRACT_LLM_USE_JSON_SCHEMA" in src:
            kwargs["llm_use_json_schema"] = _parse_bool(
                src["ARXTRACT_LLM_USE_JSON_SCHEMA"], "ARXTRACT_LLM_USE_JSON_SCHEMA"
            )
        if "ARXTRACT_LLM_MAX_RETRIES" in src:
            kwargs["llm_max_retries"] = _parse_int(
                src["ARXTRACT_LLM_MAX_RETRIES"], "ARXTRACT_LLM_MAX_RETRIES"
            )
        if "ARXTRACT_LLM_DETECT_CJK_LEAKAGE" in src:
            kwargs["llm_detect_cjk_leakage"] = _parse_bool(
                src["ARXTRACT_LLM_DETECT_CJK_LEAKAGE"], "ARXTRACT_LLM_DETECT_CJK_LEAKAGE"
            )
        if "ARXTRACT_LLM_CONCURRENCY" in src:
            kwargs["llm_concurrency"] = _parse_int(
                src["ARXTRACT_LLM_CONCURRENCY"], "ARXTRACT_LLM_CONCURRENCY"
            )
        if "ARXTRACT_ENABLE_STAGE_CACHE" in src:
            kwargs["enable_stage_cache"] = _parse_bool(
                src["ARXTRACT_ENABLE_STAGE_CACHE"], "ARXTRACT_ENABLE_STAGE_CACHE"
            )
        if "ARXTRACT_OUTPUT_LANGUAGE" in src:
            kwargs["output_language"] = src["ARXTRACT_OUTPUT_LANGUAGE"].strip()
        if "ARXTRACT_CHUNK_MAX_CHARS" in src:
            kwargs["chunk_max_chars"] = _parse_int(
                src["ARXTRACT_CHUNK_MAX_CHARS"], "ARXTRACT_CHUNK_MAX_CHARS"
            )
        if "ARXTRACT_INTEGRATE_BATCH_MAX_UNITS" in src:
            kwargs["integrate_batch_max_units"] = _parse_int(
                src["ARXTRACT_INTEGRATE_BATCH_MAX_UNITS"], "ARXTRACT_INTEGRATE_BATCH_MAX_UNITS"
            )
        if "ARXTRACT_INTEGRATE_BATCH_MAX_CHARS" in src:
            kwargs["integrate_batch_max_chars"] = _parse_int(
                src["ARXTRACT_INTEGRATE_BATCH_MAX_CHARS"], "ARXTRACT_INTEGRATE_BATCH_MAX_CHARS"
            )
        if "ARXTRACT_INTEGRATE_SPLIT_THRESHOLD" in src:
            kwargs["integrate_split_threshold"] = _parse_int(
                src["ARXTRACT_INTEGRATE_SPLIT_THRESHOLD"], "ARXTRACT_INTEGRATE_SPLIT_THRESHOLD"
            )
        if "ARXTRACT_PLAN_SPLIT_THRESHOLD" in src:
            kwargs["plan_split_threshold"] = _parse_int(
                src["ARXTRACT_PLAN_SPLIT_THRESHOLD"], "ARXTRACT_PLAN_SPLIT_THRESHOLD"
            )
        return cls(**kwargs)

    def model_fingerprint(self) -> dict[str, Any]:
        """Return non-secret model/inference configuration snapshot for stage manifests."""
        raw = asdict(self)
        return {
            "llm_url": raw["llm_url"],
            "llm_model": raw["llm_model"],
            "llm_max_tokens": raw["llm_max_tokens"],
            "llm_temperature": raw["llm_temperature"],
            "llm_enable_thinking": raw["llm_enable_thinking"],
            "llm_use_json_mode": raw["llm_use_json_mode"],
            "output_language": raw["output_language"],
        }
