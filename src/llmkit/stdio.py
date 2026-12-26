# SPDX-License-Identifier: AGPL-3.0-or-later
"""JSON-RPC 2.0 over stdin/stdout with Content-Length framing.

This is the default Python helper for embeddable hosts such as MagicELISP.
Requests are dispatched concurrently on a thread pool; responses are written
under a lock as framed JSON-RPC replies.  stdout carries protocol bytes only;
diagnostics go to stderr.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, BinaryIO

from llmkit import __version__
from llmkit.embed import LLMKit


def _read_message(stream: BinaryIO) -> dict[str, Any] | None:
    headers: dict[str, str] = {}
    while True:
        line = stream.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        try:
            key, value = line.decode("ascii").split(":", 1)
        except (UnicodeDecodeError, ValueError):
            return None
        headers[key.strip().lower()] = value.strip()
    raw_length = headers.get("content-length")
    if raw_length is None or not raw_length.isdigit():
        return None
    length = int(raw_length)
    if length < 0 or length > 64 * 1024 * 1024:
        return None
    body = stream.read(length)
    if len(body) != length:
        return None
    try:
        value = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _write_message(stream: BinaryIO, lock: threading.Lock, message: dict[str, Any]) -> None:
    data = json.dumps(message, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    frame = f"Content-Length: {len(data)}\r\n\r\n".encode("ascii") + data
    with lock:
        stream.write(frame)
        stream.flush()


class _Server:
    def __init__(self, kit: LLMKit, stream: BinaryIO, lock: threading.Lock) -> None:
        self.kit = kit
        self.stream = stream
        self.lock = lock

    def reply(self, request_id: Any, result: Any) -> None:
        _write_message(self.stream, self.lock, {"jsonrpc": "2.0", "id": request_id, "result": result})

    def error(self, request_id: Any, code: int, message: str, data: Any = None) -> None:
        payload: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            payload["data"] = data
        _write_message(self.stream, self.lock,
                       {"jsonrpc": "2.0", "id": request_id, "error": payload})

    def handle(self, request: dict[str, Any]) -> None:
        request_id = request.get("id")
        method = request.get("method")
        params = request.get("params")
        if params is None:
            params = {}
        if not isinstance(method, str):
            if request_id is not None:
                self.error(request_id, -32600, "Invalid Request")
            return
        if not isinstance(params, dict):
            if request_id is not None:
                self.error(request_id, -32602, "Params must be an object")
            return
        try:
            result = self.dispatch(method, params)
        except Exception as exc:  # noqa: BLE001 - protocol boundary
            traceback.print_exc(file=sys.stderr)
            if request_id is not None:
                self.error(request_id, -32000, str(exc), {"type": type(exc).__name__})
            return
        if request_id is not None:
            self.reply(request_id, result)

    def dispatch(self, method: str, params: dict[str, Any]) -> Any:
        if method == "initialize":
            return {
                "protocolVersion": "1",
                "serverInfo": {"name": "llmkit", "version": __version__},
                "capabilities": {"dispatch": True, "capacity": True, "tokenize": True,
                                 "models": True, "endpoints": True, "complete": True,
                                 "execute": True, "providers": True, "auth": True,
                                 "endpoint_configure": True, "usage": True, "quota": True},
                "handshake": self.kit.handshake(),
            }
        if method == "handshake":
            return self.kit.handshake()
        if method == "dispatch":
            bundle = params.get("bundle", params)
            if not isinstance(bundle, dict):
                raise ValueError("dispatch requires a bundle object")
            return self.kit.dispatch(bundle)
        if method == "capacity":
            tier = params.get("tier")
            if not isinstance(tier, str):
                raise ValueError("capacity requires tier text")
            return self.kit.capacity(tier, tiers=params.get("tiers"), environment=params.get("environment"))
        if method == "tokenize":
            text = params.get("text")
            if not isinstance(text, str):
                raise ValueError("tokenize requires text")
            return self.kit.tokenize(text, tier=params.get("tier"), binding=params.get("binding"),
                                     environment=params.get("environment"))
        if method == "endpoints":
            return self.kit.endpoints()
        if method == "models":
            return self.kit.models(endpoint_id=params.get("endpoint_id"), refresh=bool(params.get("refresh")))
        if method == "catalog":
            return self.kit.catalog(
                refresh_models=bool(params.get("refresh")),
                run_smoke=bool(params.get("smoke")),
            )
        if method == "providers":
            return self.kit.providers()
        if method == "auth/status":
            return self.kit.auth_status()
        if method == "auth/accounts":
            return self.kit.auth_accounts()
        if method == "auth/login/start":
            provider = params.get("provider")
            if not isinstance(provider, str) or not provider:
                raise ValueError("auth/login/start requires provider")
            method_name = params.get("method")
            if method_name is not None and not isinstance(method_name, str):
                raise ValueError("auth/login/start method must be a string")
            return self.kit.auth_login_start(provider, method_name)
        if method == "auth/login/poll":
            session_id = params.get("session_id")
            if not isinstance(session_id, str) or not session_id:
                raise ValueError("auth/login/poll requires session_id")
            return self.kit.auth_login_poll(session_id)
        if method == "auth/login/submit":
            session_id = params.get("session_id")
            input_text = params.get("input")
            if not isinstance(session_id, str) or not session_id:
                raise ValueError("auth/login/submit requires session_id")
            if not isinstance(input_text, str):
                raise ValueError("auth/login/submit requires input text")
            return self.kit.auth_login_submit(session_id, input_text)
        if method == "auth/login/cancel":
            session_id = params.get("session_id")
            if not isinstance(session_id, str) or not session_id:
                raise ValueError("auth/login/cancel requires session_id")
            return self.kit.auth_login_cancel(session_id)
        if method == "auth/logout":
            provider = params.get("provider")
            if provider is not None and not isinstance(provider, str):
                raise ValueError("auth/logout provider must be a string")
            setting_id = params.get("setting_id")
            if setting_id is not None and not isinstance(setting_id, str):
                raise ValueError("auth/logout setting_id must be a string")
            return self.kit.auth_logout(provider, setting_id=setting_id)
        if method == "usage":
            return self.kit.usage(client=params.get("client"))
        if method == "quota":
            return self.kit.quota()
        if method == "endpoint/configure":
            payload = params.get("endpoint", params)
            if not isinstance(payload, dict):
                raise ValueError("endpoint/configure requires an object")
            return self.kit.endpoint_configure(payload)
        if method == "execute":
            request = params.get("request", params)
            if not isinstance(request, dict):
                raise ValueError("execute requires a request object")
            return self.kit.service.execute(request)
        if method == "complete":
            return self.kit.service.complete(params)
        if method == "shutdown":
            return {"ok": True}
        raise LookupError(f"Unknown method: {method}")


def serve_stdio(*, stream_in: BinaryIO | None = None, stream_out: BinaryIO | None = None) -> int:
    """Run the framed JSON-RPC loop until stdin closes or shutdown."""
    input_stream = stream_in or sys.stdin.buffer
    output_stream = stream_out or sys.stdout.buffer
    lock = threading.Lock()
    workers = max(1, int(os.environ.get("LLMKIT_STDIO_WORKERS", "8")))
    kit = LLMKit(client_id="magicelisp")
    server = _Server(kit, output_stream, lock)
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="llmkit-stdio")
    try:
        while True:
            message = _read_message(input_stream)
            if message is None:
                break
            if "method" not in message:
                if message.get("id") is not None:
                    server.error(message.get("id"), -32600, "Invalid Request")
                continue
            if message.get("method") in {"shutdown", "exit"}:
                server.handle(message)
                if message.get("method") == "exit":
                    break
                continue
            executor.submit(server.handle, message)
    finally:
        executor.shutdown(wait=True, cancel_futures=False)
        kit.close()
    return 0
