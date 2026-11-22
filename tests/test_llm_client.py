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
    OpenAICompatibleLLMClient,
    parse_json_response,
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


if __name__ == "__main__":
    unittest.main()
