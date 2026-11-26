"""Contract tests for OpenAICompatibleLLMClient against a loopback HTTP server."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from arxtract.config import AppConfig
from arxtract.llm import (
    LLMHTTPError,
    LLMProtocolError,
    LLMResponseTruncatedError,
    LLMValidationError,
    OpenAICompatibleLLMClient,
    complete_with_retry,
    find_cjk_leakage,
    parse_json_response,
    run_bounded,
)


class _StubServer:
    def __init__(self, handler_fn) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.requests.append((self.path, body))
                status, resp_body = handler_fn(self.path, body)
                raw = json.dumps(resp_body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}/infer?model=qwen-vlm"

    def __enter__(self) -> _StubServer:
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._server.shutdown()
        self._server.server_close()


class TestLLMClient(unittest.TestCase):
    def test_sends_inferswap_and_vllm_contract_fields(self) -> None:
        def handler(path: str, body: dict[str, Any]):
            return 200, {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            }

        with _StubServer(handler) as srv:
            cfg = AppConfig(llm_url=srv.base_url, llm_model="qwen3.8-27b", llm_max_tokens=2048)
            client = OpenAICompatibleLLMClient(cfg)
            try:
                resp = client.complete(
                    [{"role": "user", "content": "hi"}],
                    stage="extract",
                    label="S1#1",
                    prompt_version="extract-v1",
                )
            finally:
                client.close()

            self.assertEqual(len(srv.requests), 1)
            req_path, req_body = srv.requests[0]
            self.assertEqual(req_path, "/infer?model=qwen-vlm")
            self.assertEqual(req_body["model"], "qwen3.8-27b")
            self.assertEqual(req_body["max_tokens"], 2048)
            self.assertEqual(req_body["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(req_body["response_format"], {"type": "json_object"})
            self.assertEqual(parse_json_response(resp.content), {"ok": True})
            records = client.drain_records()
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].total_tokens, 16)

    def test_inferswap_error_and_truncation_and_empty_content(self) -> None:
        def err_handler(path: str, body: dict[str, Any]):
            return 503, {"error": "gpu budget is not available", "src": "inferswap", "code": "RESOURCES"}

        with _StubServer(err_handler) as srv:
            client = OpenAICompatibleLLMClient(AppConfig(llm_url=srv.base_url))
            try:
                with self.assertRaises(LLMHTTPError) as ctx:
                    client.complete([{"role": "user", "content": "hi"}])
                self.assertEqual(ctx.exception.status_code, 503)
                self.assertEqual(ctx.exception.code, "RESOURCES")
            finally:
                client.close()

        def trunc_handler(path: str, body: dict[str, Any]):
            return 200, {
                "choices": [{"finish_reason": "length", "message": {"content": '{"partial": 1'}}],
            }

        with _StubServer(trunc_handler) as srv:
            client = OpenAICompatibleLLMClient(AppConfig(llm_url=srv.base_url))
            try:
                with self.assertRaises(LLMResponseTruncatedError):
                    client.complete([{"role": "user", "content": "hi"}])
            finally:
                client.close()

        def empty_handler(path: str, body: dict[str, Any]):
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "", "reasoning_content": "thinking only"},
                    }
                ],
            }

        with _StubServer(empty_handler) as srv:
            client = OpenAICompatibleLLMClient(AppConfig(llm_url=srv.base_url))
            try:
                with self.assertRaises(LLMProtocolError) as ctx:
                    client.complete([{"role": "user", "content": "hi"}])
                self.assertIn("reasoning_content", str(ctx.exception))
            finally:
                client.close()

    def test_parse_json_response_strips_fence_and_rejects_bad_json(self) -> None:
        self.assertEqual(parse_json_response("```json\n{\"a\": 1}\n```"), {"a": 1})
        with self.assertRaises(LLMProtocolError):
            parse_json_response("[1, 2, 3]")
        with self.assertRaises(LLMProtocolError):
            parse_json_response("{not json")

    def test_sends_json_schema_when_enabled(self) -> None:
        def handler(path: str, body: dict[str, Any]):
            return 200, {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"units": []}'}}],
            }

        schema = {"type": "object", "properties": {"units": {"type": "array"}}, "required": ["units"]}
        with _StubServer(handler) as srv:
            cfg = AppConfig(llm_url=srv.base_url, llm_use_json_schema=True)
            client = OpenAICompatibleLLMClient(cfg)
            try:
                client.complete(
                    [{"role": "user", "content": "hi"}],
                    json_schema=schema,
                    schema_name="extract_units",
                )
            finally:
                client.close()

            self.assertEqual(
                srv.requests[0][1]["response_format"],
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "extract_units",
                        "schema": schema,
                        "strict": True,
                    },
                },
            )

    def test_complete_with_retry_self_heals_and_exhausts(self) -> None:
        attempts = 0

        def handler(path: str, body: dict[str, Any]):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return 200, {
                    "choices": [{"finish_reason": "stop", "message": {"content": "{bad json"}}],
                }
            return 200, {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"value": 42}'}}],
            }

        with _StubServer(handler) as srv:
            cfg = AppConfig(llm_url=srv.base_url, llm_max_retries=2)
            client = OpenAICompatibleLLMClient(cfg)
            try:
                _, parsed = complete_with_retry(
                    client,
                    [{"role": "system", "content": "sys"}, {"role": "user", "content": "{}"}],
                    lambda resp: parse_json_response(resp.content),
                    config=cfg,
                    stage="extract",
                    label="S1#1",
                )
                self.assertEqual(parsed, {"value": 42})
                self.assertEqual(len(srv.requests), 2)
                retry_msgs = srv.requests[1][1]["messages"]
                self.assertGreater(len(retry_msgs), 2)
                self.assertIn("failed validation", retry_msgs[-1]["content"])
            finally:
                client.close()

        def always_invalid_handler(path: str, body: dict[str, Any]):
            return 200, {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"value": "bad"}'}}],
            }

        def _require_int(resp) -> dict[str, Any]:
            obj = parse_json_response(resp.content)
            if not isinstance(obj.get("value"), int):
                raise LLMValidationError("value must be int")
            return obj

        with _StubServer(always_invalid_handler) as srv:
            cfg = AppConfig(llm_url=srv.base_url, llm_max_retries=1)
            client = OpenAICompatibleLLMClient(cfg)
            try:
                with self.assertRaises(LLMValidationError):
                    complete_with_retry(
                        client,
                        [{"role": "user", "content": "{}"}],
                        _require_int,
                        config=cfg,
                        stage="plan",
                        label="content-plan",
                    )
                self.assertEqual(len(srv.requests), 2)
            finally:
                client.close()

    def test_find_cjk_leakage_and_retry(self) -> None:
        self.assertEqual(find_cjk_leakage("원论文的 기술 내용과 论文的 요약"), ["论文的"])
        self.assertEqual(find_cjk_leakage("원论文的 기술 내용", allow_from_source="Author 论文的"), [])

        calls = 0

        def handler(path: str, body: dict[str, Any]):
            nonlocal calls
            calls += 1
            if calls == 1:
                return 200, {
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"summary": "원论文的 설명"}'}}],
                }
            return 200, {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"summary": "원 논문의 설명"}'}}],
            }

        with _StubServer(handler) as srv:
            cfg = AppConfig(llm_url=srv.base_url, output_language="ko", llm_max_retries=2)
            client = OpenAICompatibleLLMClient(cfg)
            try:
                _, parsed = complete_with_retry(
                    client,
                    [{"role": "user", "content": "{}"}],
                    lambda resp: parse_json_response(resp.content),
                    config=cfg,
                    stage="review",
                    label="global",
                )
                self.assertEqual(parsed, {"summary": "원 논문의 설명"})
                self.assertEqual(len(srv.requests), 2)
            finally:
                client.close()

        # English output ignores CJK leakage check.
        calls = 0
        with _StubServer(handler) as srv:
            cfg_en = AppConfig(llm_url=srv.base_url, output_language="en", llm_max_retries=2)
            client = OpenAICompatibleLLMClient(cfg_en)
            try:
                _, parsed = complete_with_retry(
                    client,
                    [{"role": "user", "content": "{}"}],
                    lambda resp: parse_json_response(resp.content),
                    config=cfg_en,
                    stage="review",
                    label="global",
                )
                self.assertEqual(parsed, {"summary": "원论文的 설명"})
                self.assertEqual(len(srv.requests), 1)
            finally:
                client.close()

    def test_enable_thinking_override_and_truncation_fallback(self) -> None:
        calls: list[dict[str, Any]] = []

        def handler(path: str, body: dict[str, Any]):
            calls.append(body)
            if body["chat_template_kwargs"]["enable_thinking"]:
                return 200, {
                    "choices": [{"finish_reason": "length", "message": {"content": '{"partial": 1'}}],
                }
            return 200, {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"issues": []}'}}],
            }

        with _StubServer(handler) as srv:
            cfg = AppConfig(llm_url=srv.base_url, llm_enable_thinking=False, llm_max_retries=2)
            client = OpenAICompatibleLLMClient(cfg)
            try:
                _, parsed = complete_with_retry(
                    client,
                    [{"role": "user", "content": "{}"}],
                    lambda resp: parse_json_response(resp.content),
                    config=cfg,
                    enable_thinking=True,
                    stage="review",
                    label="unit-LU-01",
                )
                self.assertEqual(parsed, {"issues": []})
                self.assertEqual(len(calls), 2)
                self.assertTrue(calls[0]["chat_template_kwargs"]["enable_thinking"])
                self.assertFalse(calls[1]["chat_template_kwargs"]["enable_thinking"])
            finally:
                client.close()

    def test_complete_with_retry_preserves_tail_for_long_outputs(self) -> None:
        calls: list[list[dict[str, str]]] = []

        def handler(path: str, body: dict[str, Any]):
            calls.append(body["messages"])
            if len(calls) == 1:
                long_body = ("A" * 2000) + "\n<!-- ARXTRACT_META\n{broken_tail_marker}\n-->"
                return 200, {
                    "choices": [{"finish_reason": "stop", "message": {"content": long_body}}],
                }
            return 200, {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
            }

        with _StubServer(handler) as srv:
            cfg = AppConfig(llm_url=srv.base_url, llm_max_retries=1)
            client = OpenAICompatibleLLMClient(cfg)
            try:
                _, parsed = complete_with_retry(
                    client,
                    [{"role": "user", "content": "{}"}],
                    lambda resp: parse_json_response(resp.content),
                    config=cfg,
                    stage="write",
                    label="LU-07",
                )
                self.assertEqual(parsed, {"ok": True})
                self.assertEqual(len(calls), 2)
                assistant_msg = calls[1][-2]["content"]
                self.assertIn("broken_tail_marker", assistant_msg)
                self.assertIn("middle omitted", assistant_msg)
            finally:
                client.close()

    def test_run_bounded_preserves_order_and_propagates_errors(self) -> None:
        import time

        def worker(x: int) -> int:
            time.sleep(0.02 * (4 - x))
            return x * 10

        self.assertEqual(run_bounded([1, 2, 3, 4], worker, max_workers=1), [10, 20, 30, 40])
        self.assertEqual(run_bounded([1, 2, 3, 4], worker, max_workers=3), [10, 20, 30, 40])

        def failing_worker(x: int) -> int:
            if x == 2:
                raise RuntimeError("boom")
            return x

        with self.assertRaises(RuntimeError):
            run_bounded([1, 2, 3], failing_worker, max_workers=3)

    def test_client_uses_bounded_connect_timeout(self) -> None:
        cfg = AppConfig()
        default_client = OpenAICompatibleLLMClient(cfg)
        try:
            self.assertEqual(default_client._client.timeout.connect, 10.0)
            self.assertEqual(default_client._client.timeout.read, cfg.llm_timeout_sec)
        finally:
            default_client.close()

        short_client = OpenAICompatibleLLMClient(AppConfig(llm_timeout_sec=5.0))
        try:
            self.assertEqual(short_client._client.timeout.connect, 5.0)
            self.assertEqual(short_client._client.timeout.read, 5.0)
        finally:
            short_client.close()


if __name__ == "__main__":
    unittest.main()
