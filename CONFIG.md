# Configuration reference

llm-kit is configured through **environment variables** and a few optional
**JSON files** in its state directory. Nothing here is required to start
llm-kit; every setting has a safe default.

Legacy `LLMKIT_GATEWAY_*` environment variable names remain accepted for
compatibility with existing deployments and are documented below.

## State directory

All persistent state (the usage journal, learned rate limits, and the optional
config files below) lives under:

```
$HOME/.llmkit/
```

Point `HOME` at a dedicated directory to relocate it (the example systemd unit
sets `HOME=/var/lib/llmkit`).

## Embed as a library

llm-kit can be embedded in-process via `from llmkit import LLMKit`
instead of running as an HTTP server (see the README's "Embed as a library"
section for the API). Embedded and server mode drive the **same**
`Service`, so every setting below applies identically to both. The
`LLMKit` constructor accepts the two path-based settings directly, and honors
the same environment variables as the server:

| `LLMKit(...)` argument | Equivalent server configuration |
| --- | --- |
| `state_dir=` | the state directory (`$HOME/.llmkit`) |
| `registry_file=` | `LLMKIT_REGISTRY_FILE` (endpoint-catalog override) |
| `client_id=` | the `X-LLMKIT-Client` header / `caller.client_id` |
| `exchange_log_path=` | the provider-exchange JSONL log location |

Provider credentials (the env vars above), budgets, quotas, and the
concurrency/timeout/pooled-client variables all work the same way — they are
read from the environment and the state directory, not from HTTP.

> **Registry-file caveat.** The endpoint registry is resolved **once per process
> at import time**. Passing `registry_file=` sets `LLMKIT_REGISTRY_FILE` (useful
> for a subprocess that re-reads it), but to actually load a custom catalog in
> the current process, set `LLMKIT_REGISTRY_FILE` in the environment **before**
> `llmkit` is first imported.

Pooled HTTP clients: `LLMKit()` installs a process-wide pooled-client holder
(connection reuse, like the server) unless one is already installed, and its
context manager (`with LLMKit() as gw:`) closes the pool it owns on exit. A
single `LLMKit` instance is thread-safe and may be shared across threads.

## Provider credentials

Each provider endpoint names an **auth secret id** (e.g. `deepseek_api_key`).
llm-kit resolves it from environment variables by convention. Common ones:

| Provider | Environment variable(s) |
| -------- | ----------------------- |
| DeepSeek | `DEEPSEEK_API_KEY` |
| Moonshot / Kimi | `MOONSHOT_API_KEY` (or `MOONSHOT_API_KEY_INTL`) |
| Gemini | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| GLM / Z.AI | `ZAI_API_KEY` / `GLM_API_KEY` |
| Groq | `GROQ_API_KEY` |
| Cerebras | `CEREBRAS_API_KEY` |
| DashScope / Qwen | `DASHSCOPE_API_KEY` |
| MiniMax | `MINIMAX_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |

The exact secret ids and the env-var candidates for every configured endpoint
are discoverable at runtime from `GET /api/catalog`. Only endpoints whose
credential is present in the environment are usable.

Multiple keys can be supplied for one provider (tiered rotation); consult the
endpoint's `auth_secret_refs` in the catalog for the additional ids it accepts.

## Environment variables

### Server / concurrency

| Variable | Default | Meaning |
| -------- | ------- | ------- |
| `LLMKIT_MAX_CONCURRENT_COMPLETIONS` | `16` | Max in-flight completions (global admission gate). |
| `LLMKIT_MAX_CONCURRENT_PER_CLIENT` | unset | Per-client in-flight cap (fairness); unset = no per-client cap. |
| `LLMKIT_WORKER_POOL_SIZE` | `32` | Transport worker-thread pool size. |
| `LLMKIT_ACCEPT_QUEUE_DEPTH` | = pool size | Accept-queue depth before shedding. |
| `LLMKIT_MAX_REQUEST_BYTES` | `67108864` (64 MiB) | Max request body size; larger → HTTP 413. |
| `LLMKIT_REQUEST_TIMEOUT_SECONDS` | `30` | Per-request wall-clock budget. |
| `LLMKIT_DRAIN_TIMEOUT_SECONDS` | `30` | Graceful-drain window on SIGTERM/SIGINT. |
| `LLMKIT_GATEWAY_DEFAULT_MAX_TOKENS` | `8192` | Default `max_tokens` when a request omits it. |
| `LLMKIT_GATEWAY_TITLE` | unset | Title advertised to providers that accept one (e.g. OpenRouter). |

### Provider HTTP client (pooled httpx)

| Variable | Default | Meaning |
| -------- | ------- | ------- |
| `LLMKIT_HTTP_MAX_CONNECTIONS` | `128` | Max pooled connections per client family. |
| `LLMKIT_HTTP_MAX_KEEPALIVE` | `32` | Max idle keep-alive connections. |
| `LLMKIT_HTTP_KEEPALIVE_EXPIRY` | `90.0` | Keep-alive expiry (seconds). |
| `LLMKIT_HTTP_BASE_TIMEOUT` | provider default | Base httpx timeout (seconds). |
| `LLMKIT_TRANSPORT_RETRY_ATTEMPTS` | `3` | Transport-level retry attempts. |
| `LLMKIT_TRANSPORT_RETRY_BASE_SECONDS` | `0.4` | Base backoff between retries (seconds). |

### Budgets (global defaults)

Budgets are advisory (`warn`) or blocking (`enforce`). Global defaults apply to
every endpoint that does not set its own.

| Variable | Default | Meaning |
| -------- | ------- | ------- |
| `LLMKIT_GATEWAY_BUDGET_MODE` (legacy prefix) | per-endpoint | `warn` or `enforce`. |
| `LLMKIT_GATEWAY_MAX_COST_USD` | unset | Max estimated cost per request (USD). |
| `LLMKIT_GATEWAY_DAILY_COST_USD` | unset | Daily spend cap (USD). |
| `LLMKIT_GATEWAY_MONTHLY_COST_USD` | unset | Monthly spend cap (USD). |

**Per-endpoint budget overrides** use the endpoint id, uppercased with
non-alphanumerics replaced by `_`, as a prefix — e.g. for endpoint
`deepseek-intl-openai`:

```
LLMKIT_ROUTE_DEEPSEEK_INTL_OPENAI_BUDGET_MODE=enforce
LLMKIT_ROUTE_DEEPSEEK_INTL_OPENAI_MAX_COST_USD=0.50
LLMKIT_ROUTE_DEEPSEEK_INTL_OPENAI_DAILY_COST_USD=10
LLMKIT_ROUTE_DEEPSEEK_INTL_OPENAI_MONTHLY_COST_USD=200
LLMKIT_ROUTE_DEEPSEEK_INTL_OPENAI_BUDGET_NOTES="team cap"
```

### Authentication

| Variable | Meaning |
| -------- | ------- |
| `LLMKIT_AUTH_TOKENS` | Inline `token:client_id` pairs, comma- or newline-separated. |
| `LLMKIT_AUTH_TOKENS_FILE` | Path to a file of `token:client_id` lines (`#` comments allowed). |

Auth is **off** when neither is set (today's default). When either is set, every
`/api/*` path except `/healthz` requires `Authorization: Bearer <token>`, and a
valid token **binds** the request's client identity (overriding any
caller-declared id or `X-LLMKIT-Client` header). A configured-but-empty
allow-list fails closed. Sources are unioned; later entries win on token clash.

### Registry override

| Variable | Meaning |
| -------- | ------- |
| `LLMKIT_REGISTRY_FILE` | Path to a registry override document (see below). |

### Logging / diagnostics

| Variable | Default | Meaning |
| -------- | ------- | ------- |
| `LLMKIT_PROVIDER_REQUEST_LOG` | `""` (off) | Enable the provider-request log when truthy. |
| `LLMKIT_PROVIDER_REQUEST_LOG_BODY` | `""` (off) | Also log request/response bodies (verbose). |
| `LLMKIT_PROVIDER_REQUEST_LOG_PATH` | `~/.llmkit/logs/provider-requests.jsonl` | Provider-request log location. |
| `LLMKIT_EXCHANGE_LOG_MAX_MB` | `256` | Rotate the provider-exchange log at this size. |

## `registry.json` — override the endpoint catalog

Discovered from `$LLMKIT_REGISTRY_FILE`, else `~/.llmkit/registry.json`
when present. Absent = the built-in roster is used unchanged.

```json
{
  "disable": ["endpoint-id-to-drop"],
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
        {
          "id": "my-model-1",
          "display_name": "My Model 1",
          "context_window_tokens": 128000,
          "max_output_tokens": 8192,
          "capabilities": ["chat", "streaming", "tool_use"],
          "pricing": {"input": 1.0, "output": 2.0, "cached_input": 0.25}
        }
      ]
    }
  ]
}
```

- Endpoint entries use the same field names that `GET /api/catalog` emits, so a
  built-in row can be dumped, edited, and fed back.
- Merge is **by id**: a matching id **replaces** a built-in in place; a new id
  is **appended**. `disable` drops built-ins before merging.
- `pricing` fields are USD per 1M tokens unless the entry sets `unit`/`currency`.
- A missing or malformed `$LLMKIT_REGISTRY_FILE` is a startup error (fail loud);
  a malformed *default-path* file is likewise reported rather than silently
  ignored.

## `quotas.json` — subscription / quota windows

Optional, at `~/.llmkit/quotas.json`. Reloaded automatically when its
mtime changes. A missing file = no quotas; a malformed file logs a warning and
is ignored.

```json
{
  "endpoints": {
    "<endpoint_id>": {
      "pricing_mode_display": "subscription",
      "subscription_start": "2026-01-01",
      "windows": [
        {"span": "5h",   "limit_requests": 1000, "limit_tokens": 5000000},
        {"span": "day",  "limit_tokens": 20000000},
        {"span": "week", "limit_tokens": 100000000},
        {"span": "month","limit_tokens": 400000000}
      ],
      "rate_limit": {"rpm": 60, "tpm": 200000},
      "per_credential": true
    }
  },
  "credentials": {
    "<auth_secret_id>": { "windows": [ ... ], "rate_limit": { ... } }
  },
  "clients": {
    "<client_id>": { "daily_cost_usd": 5.0, "monthly_cost_usd": 100.0 }
  }
}
```

- `span` is one of `5h`, `hour`, `day`, `week`, `month`.
- Quota windows apply to `subscription`/`quota` pricing-mode endpoints where
  per-token cost is not the accounting unit; usage is tracked against the plan.
- The optional `clients` section adds per-client cost windows surfaced at
  `GET /api/usage`.

## `budgets.json` — per-endpoint budget overrides (file form)

Optional, at `~/.llmkit/budgets.json`. An alternative to the
`LLMKIT_ROUTE_*` env overrides, keyed by endpoint id:

```json
{
  "deepseek-intl-openai": {
    "mode": "enforce",
    "max_estimated_cost_usd": 0.50,
    "daily_cost_usd": 10.0,
    "monthly_cost_usd": 200.0,
    "notes": "team cap"
  }
}
```

`mode` is `warn` (default) or `enforce`. Env `LLMKIT_ROUTE_*` overrides and this
file are both applied; explicit per-endpoint settings take precedence over the
global `LLMKIT_GATEWAY_*` defaults.
