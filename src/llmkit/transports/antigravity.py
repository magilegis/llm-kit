# SPDX-License-Identifier: AGPL-3.0-or-later
"""Google Antigravity CLI transport over the official ``agy acp`` protocol.

This transport stages the user's llm-kit-owned Antigravity OAuth grant into a
private per-request ``--gemini-dir`` and performs one ACP text completion
through the official CLI. It never swaps the user's global ``agy`` account and
does not expose an MCP tool bridge; llm-kit tool calls are not supported on
this route.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import Any

from llmkit._provider_base import (
    AuthenticationError,
    LLMProvider,
    ProviderError,
)
from llmkit.antigravity_cli import (
    PROVIDER_ID,
    AntigravityCliError,
    cleanup_runtime_dir,
    ensure_agy_binary,
    new_runtime_dir,
    stage_credentials_to_dir,
    write_agent_definition,
    write_temp_agent_env,
)
from llmkit.errors import RequestValidationError
from llmkit.types import (
    CompletionRequest,
    NormalizedResponse,
    ProviderEndpoint,
)

DEFAULT_TIMEOUT = 300.0


class _AcpRpc:
    def __init__(self, process: subprocess.Popen[str], *, on_notification: Any) -> None:
        self.process = process
        self._on_notification = on_notification
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, tuple[threading.Event, dict[str, Any]]] = {}
        self._next_id = 1
        self._closed = False
        self._error: BaseException | None = None
        self._reader = threading.Thread(target=self._read_loop, name="antigravity-acp", daemon=True)
        self._reader.start()

    def _write(self, message: dict[str, Any]) -> None:
        if self._closed or self.process.stdin is None:
            raise ProviderError("Antigravity CLI ACP connection is closed", provider=PROVIDER_ID)
        line = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        with self._write_lock:
            self.process.stdin.write(line + "\n")
            self.process.stdin.flush()

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params})

    def request(self, method: str, params: dict[str, Any], *, timeout: float = 30.0) -> dict[str, Any]:
        with self._pending_lock:
            request_id = self._next_id
            self._next_id += 1
            event = threading.Event()
            holder: dict[str, Any] = {}
            self._pending[request_id] = (event, holder)
        try:
            self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            if not event.wait(timeout):
                raise ProviderError(
                    f"Antigravity CLI ACP {method} timed out",
                    provider=PROVIDER_ID,
                    details="timeout",
                )
            if self._error is not None:
                raise ProviderError(
                    f"Antigravity CLI ACP connection failed: {self._error}",
                    provider=PROVIDER_ID,
                )
            if "error" in holder:
                error = holder["error"]
                message = error.get("message") if isinstance(error, dict) else str(error)
                raise ProviderError(
                    f"Antigravity CLI ACP {method} failed: {message}",
                    provider=PROVIDER_ID,
                )
            result = holder.get("result")
            return result if isinstance(result, dict) else {}
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)

    def _read_loop(self) -> None:
        stream = self.process.stdout
        if stream is None:
            self._fail(ProviderError("Antigravity CLI has no stdout", provider=PROVIDER_ID))
            return
        try:
            for raw_line in stream:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(message, dict):
                    continue
                if "method" in message and "id" in message:
                    self._handle_server_request(message)
                    continue
                if "method" in message and "id" not in message:
                    try:
                        self._on_notification(str(message["method"]), message.get("params"))
                    except Exception:
                        pass
                    continue
                if "id" in message:
                    with self._pending_lock:
                        pending = self._pending.get(message["id"])
                    if pending is None:
                        continue
                    event, holder = pending
                    if "error" in message:
                        holder["error"] = message["error"]
                    else:
                        holder["result"] = message.get("result")
                    event.set()
            self._fail(
                ProviderError(
                    f"Antigravity CLI ACP closed (exit {self.process.poll()})",
                    provider=PROVIDER_ID,
                )
            )
        except Exception as exc:
            self._fail(exc if isinstance(exc, ProviderError) else ProviderError(str(exc), provider=PROVIDER_ID))

    def _fail(self, exc: BaseException) -> None:
        self._error = exc
        with self._pending_lock:
            pending = list(self._pending.values())
        for event, holder in pending:
            holder["error"] = {"message": str(exc)}
            event.set()

    def _handle_server_request(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        method = message.get("method")
        if method == "session/request_permission":
            result: Any = {"outcome": {"outcome": "cancelled"}}
            self._write({"jsonrpc": "2.0", "id": request_id, "result": result})
            return
        # Advertised client capabilities disable filesystem/terminal requests;
        # reject anything unexpected rather than silently acting on the host.
        with suppress(Exception):
            self._write(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": f"Unsupported client method: {method}"},
                }
            )


def _message_blocks(request: CompletionRequest) -> tuple[str | None, list[dict[str, Any]]]:
    system, messages = LLMProvider._extract_system_prompt(list(request.messages))
    blocks: list[dict[str, Any]] = []
    for message in messages:
        content = message.content
        if message.role == "assistant":
            prefix = "<assistant>\n"
            suffix = "\n</assistant>"
        elif message.role == "tool":
            prefix = f"<tool_result id={message.tool_call_id or ''}>\n"
            suffix = "\n</tool_result>"
        else:
            prefix = ""
            suffix = ""
        if isinstance(content, str):
            text = prefix + content + suffix if prefix or suffix else content
            if text:
                blocks.append({"type": "text", "text": text})
            continue
        parts: list[dict[str, Any]] = []
        if prefix:
            parts.append({"type": "text", "text": prefix})
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text" and isinstance(block.get("text"), str):
                parts.append({"type": "text", "text": block["text"]})
            elif kind == "image":
                data = block.get("data")
                media_type = block.get("media_type") or block.get("mime_type")
                if isinstance(data, str) and isinstance(media_type, str):
                    parts.append({"type": "image", "data": data, "mimeType": media_type})
        if suffix:
            parts.append({"type": "text", "text": suffix})
        blocks.extend(parts)
    return system, blocks


def _usage_from_response(payload: dict[str, Any]) -> dict[str, int | None]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    def number(*keys: str) -> int | None:
        for key in keys:
            value = usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return int(value)
        return None

    return {
        "input_tokens": number("inputTokens", "input_tokens"),
        "output_tokens": number("outputTokens", "output_tokens"),
        "cached_input_tokens": number("cachedReadTokens", "cached_read_tokens"),
        "cache_write_tokens": number("cachedWriteTokens", "cached_write_tokens"),
        "thought_tokens": number("thoughtTokens", "thought_tokens"),
        "total_tokens": number("totalTokens", "total_tokens"),
    }


class AntigravityAcpTransport:
    """Run one completion through the official Antigravity CLI ACP process."""

    def validate_request(self, endpoint: ProviderEndpoint, request: CompletionRequest) -> None:
        if request.tools:
            raise RequestValidationError(
                "Antigravity CLI transport does not expose tool calls; remove request tools or use another candidate."
            )

    def complete(
        self,
        endpoint: ProviderEndpoint,
        request: CompletionRequest,
        *,
        api_key: str,
        runtime_headers: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> NormalizedResponse:
        del runtime_headers
        if not api_key:
            raise AuthenticationError(PROVIDER_ID, details="Antigravity CLI requires sign-in.")
        from llmkit.provider_auth import load_stored_oauth_entry

        entry = load_stored_oauth_entry(PROVIDER_ID)
        refresh_token = entry.get("refresh_token") if isinstance(entry, dict) else None
        email = entry.get("email") if isinstance(entry, dict) else None
        expires_at = entry.get("expires_at") if isinstance(entry, dict) else None
        if not isinstance(expires_at, (int, float)) or isinstance(expires_at, bool):
            expires_at = time.time() + 3600
        try:
            binary = ensure_agy_binary()
        except AntigravityCliError as exc:
            raise ProviderError(str(exc), provider=PROVIDER_ID) from exc
        runtime_dir = new_runtime_dir()
        process: subprocess.Popen[str] | None = None
        rpc: _AcpRpc | None = None
        try:
            stage_credentials_to_dir(
                runtime_dir,
                access_token=api_key,
                refresh_token=refresh_token if isinstance(refresh_token, str) else None,
                expires_at=float(expires_at),
                email=email if isinstance(email, str) else None,
            )
            write_agent_definition(runtime_dir)
            env = write_temp_agent_env(binary, runtime_dir)
            try:
                process = subprocess.Popen(
                    [
                        str(binary),
                        "acp",
                        "--agent",
                        "bridge",
                        "--gemini-dir",
                        str(runtime_dir),
                        "--dangerously-skip-permissions",
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                    env=env,
                    cwd=os.getcwd(),
                )
            except Exception as exc:
                raise ProviderError(
                    f"Could not start Antigravity CLI: {exc}", provider=PROVIDER_ID
                ) from exc

            text_parts: list[str] = []
            thought_parts: list[str] = []
            event_lock = threading.Lock()

            def on_notification(method: str, params: Any) -> None:
                if method != "session/update" or not isinstance(params, dict):
                    return
                update = params.get("update")
                if not isinstance(update, dict):
                    return
                update_type = update.get("sessionUpdate")
                if update_type in {"agent_message_chunk", "agent_thought_chunk"}:
                    content = update.get("content")
                    if isinstance(content, dict) and content.get("type") == "text":
                        chunk = content.get("text")
                        if isinstance(chunk, str):
                            target = text_parts if update_type == "agent_message_chunk" else thought_parts
                            with event_lock:
                                target.append(chunk)

            rpc = _AcpRpc(process, on_notification=on_notification)
            rpc.request(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": {"readTextFile": False, "writeTextFile": False},
                        "terminal": False,
                    },
                    "clientInfo": {"name": "llmkit", "title": "llm-kit host", "version": "1"},
                },
                timeout=30.0,
            )
            system, blocks = _message_blocks(request)
            if not blocks:
                blocks = [{"type": "text", "text": ""}]
            meta: dict[str, Any] = {}
            if system:
                meta = {"antigravity": {"systemPrompt": {"append": system}}}
            session_params: dict[str, Any] = {
                "cwd": os.getcwd(),
                "mcpServers": [],
            }
            if meta:
                session_params["_meta"] = meta
            session = rpc.request("session/new", session_params, timeout=30.0)
            session_id = session.get("sessionId")
            if not isinstance(session_id, str) or not session_id:
                raise ProviderError(
                    "Antigravity CLI did not return a session id", provider=PROVIDER_ID
                )
            update = {
                "sessionId": session_id,
                "configId": "model",
                "value": request.model,
            }
            rpc.request("session/set_config_option", update, timeout=30.0)
            prompt_timeout = max(1.0, float(timeout))
            response = rpc.request(
                "session/prompt",
                {"sessionId": session_id, "prompt": blocks},
                timeout=prompt_timeout,
            )
            stop_reason = str(response.get("stopReason") or "end_turn")
            finish_reason = {
                "end_turn": "stop",
                "max_tokens": "length",
                "max_turn_requests": "length",
                "refusal": "content_filter",
                "cancelled": "cancelled",
            }.get(stop_reason, stop_reason)
            usage = _usage_from_response(response)
            output_text = "".join(text_parts)
            reasoning = "".join(thought_parts)
            input_tokens = usage["input_tokens"] or 0
            output_tokens = usage["output_tokens"] or 0
            usage_details: dict[str, Any] = {}
            if usage["cached_input_tokens"] is not None:
                usage_details["cached_input_tokens"] = usage["cached_input_tokens"]
            if usage["cache_write_tokens"] is not None:
                usage_details["cache_write_tokens"] = usage["cache_write_tokens"]
            if usage["thought_tokens"] is not None:
                usage_details["reasoning_tokens"] = usage["thought_tokens"]
            content_blocks = tuple(
                ([{"type": "text", "text": output_text}] if output_text else [])
                + ([{"type": "reasoning", "reasoning": reasoning}] if reasoning else [])
            )
            warnings: list[str] = []
            if request.max_tokens is not None:
                warnings.append(
                    "Antigravity CLI ACP does not accept a per-request max_tokens cap; the value was not forwarded."
                )
            raw_response: dict[str, Any] = {
                "provider": PROVIDER_ID,
                "session_id": session_id,
                "stop_reason": stop_reason,
                "usage": usage,
            }
            if reasoning:
                raw_response["reasoning"] = reasoning
            return NormalizedResponse(
                request_id=session_id,
                model=request.model,
                finish_reason=finish_reason,
                output_text=output_text,
                content_blocks=content_blocks,
                tool_calls=(),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                raw_response=raw_response,
                usage_details=usage_details,
                warnings=tuple(warnings),
            )
        finally:
            if rpc is not None and process is not None:
                with suppress(Exception):
                    if process.poll() is None and process.stdin is not None:
                        rpc.notify("session/cancel", {})
                with suppress(Exception):
                    if process.stdin is not None:
                        process.stdin.close()
            if process is not None:
                with suppress(Exception):
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=1.0)
            if rpc is not None:
                rpc._closed = True
            cleanup_runtime_dir(runtime_dir)
