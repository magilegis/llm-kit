# llm-kit

<p align="center">
  <img src="docs/logo/llm-kit-footed.svg" alt="llm-kit" width="180">
</p>

Repository: [magilegis/llm-kit](https://github.com/magilegis/llm-kit)

A small, dependency-light **embeddable multi-provider LLM execution core**. It
puts one stable contract in front of many chat-completion providers
(OpenAI-compatible, Anthropic-compatible, Gemini, and provider-specific
dialects), so a host speaks a single request/response shape and llm-kit handles
provider wire formats, capability metadata, usage/budget/quota accounting,
provider prompt caching, and API-credential rotation.

It has three surfaces over the same core:

- **Embedded library** — `from llmkit import LLMKit`
- **stdio JSON-RPC helper** — `llmkit stdio` (used by MagicELISP)
- **Optional loopback HTTP service** — `llmkit serve`

- **One request envelope, many providers.** Clients send a versioned v2
  completion request and receive a versioned v2 response envelope, regardless of
  which provider actually served it.
- **Capability- and pricing-aware catalog.** Each endpoint/model declares its
  capabilities (chat, streaming, tool use, JSON mode, reasoning, vision, cache)
  and pricing once; llm-kit normalizes it for clients.
- **Unified accounting.** Every completion is metered into a usage journal with
  per-endpoint budgets, per-client attribution, and optional subscription/quota
  windows.
- **Provider prompt caching.** Cache-control markers are threaded to providers
  that support them, and cache hits/writes are tracked in usage.
- **Credential rotation.** Multiple keys per provider with tiered priority and
  passive rate-limit learning.
- **Provider onboarding.** Guided local/custom endpoints, API-key storage,
  Codex/xAI/Antigravity CLI/Z.ai Coding Plan/Kimi Code/Anthropic/OpenRouter/
  Google AI Ultra/GitHub Copilot sign-in flows, Chinese provider endpoints
  (Alibaba Coding/Token Plans, Baidu Qianfan, SiliconFlow, StepFun, Xiaomi
  MiMo, MiniMax Token Plan, Qwen Portal, Tencent Hunyuan, ByteDance Volcengine
  Ark/Doubao, ZenMux) and Cursor/Devin/Kiro onboarding.
- **Honest availability.** Catalogue membership is separate from credential,
  reachability, verification and quota availability (`verified`, `usable`,
  `authentication_required`, `quota_exhausted`, `unavailable`, `error`).
- **Minimal footprint.** Runtime dependencies are
  [`httpx`](https://www.python-httpx.org/) and `cryptography` (for Google AI
  Ultra DPoP). Token estimation via `tiktoken` is an optional extra.

> Interfaces are pre-1.0 and may change. The response envelope carries a
> `schema_version` so consumers can pin behavior.

## Install

Use **Python 3.11 or later**. Download
[`llmkit-0.3.3.1-py3-none-any.whl`](https://github.com/magilegis/llm-kit/releases/download/v0.3.3.1/llmkit-0.3.3.1-py3-none-any.whl)
from the [GitHub release](https://github.com/magilegis/llm-kit/releases/tag/v0.3.3.1).
In the download directory on macOS or Linux, run

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install ./llmkit-0.3.3.1-py3-none-any.whl
llmkit --version
```

Alternatively install from a checkout with `python -m pip install .`.
For optional tokenizer support, run
`python -m pip install './llmkit-0.3.3.1-py3-none-any.whl[tokens]'`.
For [MagicELISP](https://github.com/magilegis/MagicELISP), start Emacs
with the environment active and run `M-x magic-setup`. Emacs starts
the helper automatically.

## Embedded library and stdio helper

```python
from llmkit import LLMKit

with LLMKit() as kit:
    print(kit.models())
```

```sh
llmkit stdio        # JSON-RPC 2.0 over Content-Length framed stdio
llmkit serve        # optional HTTP API, default 127.0.0.1:8080
```

## HTTP quickstart

Set an API key for a provider you have access to (the env-var name follows the
provider's convention — see [`CONFIG.md`](CONFIG.md)), then run llm-kit:

```bash
export DEEPSEEK_API_KEY="sk-..."
llmkit serve --host 127.0.0.1 --port 8080
```

From a second terminal, send a completion request to the configured provider.

```bash
curl -s http://127.0.0.1:8080/api/complete \
  -H 'Content-Type: application/json' \
  -d '{
    "schema_version": 1,
    "trace_id": "trace_demo_1",
    "caller_request_id": "req_1",
    "caller": {"component": "quickstart"},
    "endpoint": {"endpoint_id": "deepseek-intl-openai", "model_id": "deepseek-v4-flash"},
    "messages": [{"role": "user", "content": "Say hello in one word."}],
    "generation": {"max_tokens": 32}
  }'
```

Discover the endpoints and models llm-kit can route to:

```bash
curl -s http://127.0.0.1:8080/api/endpoints   # routable endpoints
curl -s http://127.0.0.1:8080/api/models      # models per endpoint
curl -s http://127.0.0.1:8080/api/pricing     # per-model pricing
```

> Bind to a loopback interface (the default) unless you have put an
> authenticating reverse proxy or `LLMKIT_AUTH_TOKENS` (see below) in front of
> llm-kit. It provides no transport encryption of its own.

## Embed as a library

llm-kit can run **in-process** instead of as an external HTTP server. Both
modes drive the exact same `Service`, so behaviour, the v2 request/
response contract, usage accounting, budgets, quotas, and credential rotation
are **identical** — embedding just removes the network hop and JSON
(de)serialization.

```python
from llmkit import LLMKit

gw = LLMKit()

resp = gw.complete(
    messages=[{"role": "user", "content": "hi"}],
    model="deepseek-v4-flash",
    endpoint="deepseek-intl-openai",
    max_tokens=64,
)
print(resp["response"]["content"])

for event in gw.stream(
    messages=[{"role": "user", "content": "hi"}],
    model="deepseek-v4-flash",
    endpoint="deepseek-intl-openai",
):
    if event["event"] == "content.delta":
        print(event["data"]["delta"], end="", flush=True)
```

`LLMKit` builds the versioned v2 envelope for you — you pass `messages` /
`model` / `endpoint` plus generation options as keyword arguments
(`max_tokens`, `temperature`, `json_mode`, `tool_choice`, `extra_body`, and any
provider passthrough) rather than hand-assembling `schema_version` / `caller` /
`endpoint` dicts. `complete()` returns the same v2 response envelope the HTTP
`POST /api/complete` returns; `stream()` yields the same
`stream.start` / `content.delta` / `usage.update` / `stream.end` events as the
SSE stream, as plain dicts.

**Read accessors** mirror the HTTP GETs and return the same dicts:

```python
gw.endpoints()   # == GET /api/endpoints
gw.catalog()     # == GET /api/catalog
gw.models()      # == GET /api/models (includes availability fields)
gw.providers()   # == GET /api/providers
gw.auth_status() # == GET /api/auth/status (passive; no refresh/write)
gw.auth_accounts() # == GET /api/auth/accounts
gw.usage()       # == GET /api/usage
gw.quota()       # == GET /api/quota
gw.budgets()     # == GET /api/budgets
gw.endpoint_configure({...})  # local/custom endpoint or API key, no inference
```

Provider authentication flows are also methods on `LLMKit`:
`auth_login_start(provider, method)`, `auth_login_poll(session_id)`,
`auth_login_submit(session_id, input_text)`, `auth_login_cancel(session_id)` and
`auth_logout(provider, setting_id=...)`. Provider-specific OAuth lives in
llm-kit; passive `auth_status()` never refreshes tokens, starts login, consumes
credits, or modifies another application's credential store. Full-content
`provider-exchanges.jsonl` retention is opt-in via `exchange_log_path=` or
`LLMKIT_EXCHANGE_LOG=1`; ordinary accounting and diagnostic receipts are always
kept.

**Client attribution.** Pass `client_id=` (on the constructor as a default, or
per call) so in-process callers are metered into the usage journal just like
HTTP callers that send `X-LLMKIT-Client` / a `caller.client_id`:

```python
gw = LLMKit(client_id="my-app")
gw.complete(messages=[...], model="...", endpoint="...")   # attributed to "my-app"
gw.usage(client="my-app")                                  # its metered usage
```

**Advanced passthrough.** Callers that already have a v2 payload can bypass
envelope construction with `gw.complete_envelope(payload)` /
`gw.stream_envelope(payload)` / `gw.stream_sse(payload)`.

**Pooled clients & context manager.** `LLMKit()` installs a process-wide pooled
`httpx` client holder (for connection reuse, like the server) unless one is
already installed. Use it as a context manager to close the pool it owns on
exit:

```python
with LLMKit() as gw:
    gw.complete(messages=[...], model="...", endpoint="...")
# pooled clients closed here
```

**Thread-safety.** `Service` is already driven concurrently by the
threaded HTTP server, so a **single `LLMKit` instance is safe to share across
threads** — construct one and call `complete()` / `stream()` from many threads.

**Configuration** is shared with server mode: `state_dir=` (usage journal /
health / budgets / quotas), `registry_file=` (endpoint-catalog override; see the
note in [`CONFIG.md`](CONFIG.md)), and the same environment variables. See the
"Embed as a library" section of [`CONFIG.md`](CONFIG.md) for details.

### When to embed vs. run the server

| Embed in-process | Run the HTTP server |
| --- | --- |
| A single application owns the process | Multiple or remote clients |
| No network hop, lowest latency | A language-agnostic boundary (any HTTP client) |
| Happy to share one Python process (shared journal + pooled clients) | Process isolation between caller and provider credentials |
| Simple call sites, no serialization | Independent scaling / restart of llm-kit |

Because both paths run the same service, you can start embedded and move to the
server later (or run both) without any contract change.

## HTTP API

| Method | Path | Purpose |
| ------ | ---- | ------- |
| `POST` | `/api/complete` | Run a completion (set `generation.stream=true` for SSE). |
| `GET`  | `/api/endpoints` (alias `/api/routes`) | Routable endpoints + capabilities. |
| `GET`  | `/api/models` | Models, optionally `?endpoint_id=`. |
| `GET`  | `/api/pricing` | Per-model pricing. |
| `GET`  | `/api/catalog` | Full provider/endpoint/model catalog. |
| `GET`  | `/api/usage` | Usage rollups, optionally `?client=`. |
| `GET`  | `/api/budgets` | Budget windows and current spend. |
| `GET`  | `/api/quota` | Subscription/quota window status. |
| `GET`  | `/api/providers` | Provider onboarding descriptors and availability counts. |
| `GET`  | `/api/auth/status` | Passive credential/account status (no refresh or write). |
| `GET`  | `/api/auth/accounts` | Configured account/credential slots without secrets. |
| `POST` | `/api/auth/login/start`, `/poll`, `/submit`, `/cancel` | Interactive Codex/xAI login flows. |
| `POST` | `/api/auth/logout` | Remove llm-kit-owned credentials (external stores preserved). |
| `POST` | `/api/endpoint/configure` | Add/replace a local/custom endpoint or store an API key. |
| `GET`  | `/api/balance` | Provider balance health, optionally `?endpoint_id=`. |
| `GET`  | `/healthz` | Liveness (never requires auth). |

### The v2 completion envelope

**Request** (`POST /api/complete`) — transport-neutral: the caller supplies its
own `trace_id` and `caller_request_id` in the *payload* (not headers); the
llm-kit assigns an `llmkit_request_id` and echoes all three back.

```json
{
  "schema_version": 1,
  "trace_id": "trace_demo_1",
  "caller_request_id": "req_1",
  "caller": {"component": "quickstart", "client_id": "my-app"},
  "endpoint": {"endpoint_id": "deepseek-intl-openai", "model_id": "deepseek-v4-flash"},
  "messages": [{"role": "user", "content": "..."}],
  "generation": {"max_tokens": 1024, "temperature": 0.2, "stream": false, "json_mode": false},
  "tools": [],
  "metadata": {}
}
```

Message `content` may be a plain string or a list of typed blocks
(`{"type":"text",...}`, `{"type":"image",...}`). Image input is only accepted
for model endpoints whose declared capabilities include it.

**Success response** (`{"ok": true}`) carries the join IDs (`trace`), the
resolved `endpoint` (with `wire_format`, `dialect_id`, and any known
divergences), the `capabilities` actually in effect, the normalized `response`
(text, content blocks, tool calls, finish reason), and `usage` (token counts,
cost, and cache accounting).

**Error response** (`{"ok": false}`) carries a structured `error` block with a
stable `code`, a `source` (e.g. `llmkit` vs `network`), and a `retriable`
flag, inside the same envelope shape (same `schema_version` / `trace` /
`endpoint` keys) so a single reader handles both outcomes.

The authoritative JSON Schemas ship inside the package under
`llmkit/schemas/*.v2.schema.json`.

### Capability & wire-format model

A callable target is the pair **(endpoint_id, model_id)**. The `endpoint_id`
selects a provider + region + wire format (for example an OpenAI-compatible vs
an Anthropic-compatible surface for the same provider); the `model_id` selects a
model exposed by that endpoint. Consumers resolve their own
`(provider, model, format)` vocabulary to this pair before calling llm-kit —
they do not hard-code provider request shapes. Capabilities are declared per
model endpoint (vision, for instance, is a per-model property, never a
provider-wide claim), so a client can read what a target actually supports
before using it.

## Configuration

llm-kit is configured entirely through environment variables and a couple
of optional JSON files under its state directory (`~/.llmkit/` by
default). See **[`CONFIG.md`](CONFIG.md)** for the full reference:

- every `LLMKIT_*` environment variable,
- `quotas.json` — subscription/quota windows and per-client controls,
- `registry.json` — override or extend the built-in endpoint catalog (also
  written by `endpoint/configure` for local/custom endpoints),
- `credentials.json` — private API-key/OAuth store managed by llm-kit
  (`0600`; external Codex/OMP stores stay read-only during inspection),
- `LLMKIT_AUTH_TOKENS` — optional bearer-token auth with client binding.
- `LLMKIT_EXCHANGE_LOG=1` — explicit opt-in for full-content
  `provider-exchanges.jsonl` retention; off by default.

### Overriding the provider catalog

llm-kit ships a **default** roster of provider endpoints. To add your own
providers, override pricing, or disable endpoints **without editing source**,
supply a JSON document at `$LLMKIT_REGISTRY_FILE` (or
`~/.llmkit/registry.json`):

```json
{
  "disable": ["some-builtin-endpoint-id"],
  "endpoints": [
    {
      "id": "my-provider-openai",
      "provider_id": "my-provider",
      "display_name": "My Provider",
      "protocol": "openai-chat",
      "region": "global",
      "base_url": "https://api.my-provider.example/v1",
      "auth_secret_id": "my_provider_api_key",
      "default_model": "my-model-1",
      "capabilities": ["chat", "streaming"],
      "models": [
        {"id": "my-model-1", "display_name": "My Model 1",
         "capabilities": ["chat", "streaming"],
         "pricing": {"input": 1.0, "output": 2.0}}
      ]
    }
  ]
}
```

Entries merge by `id`: an id that matches a built-in **replaces** it; a new id
is **added**. With no document present, the built-in roster is used unchanged.

## License

AGPL-3.0-or-later — see [`LICENSE`](LICENSE).
