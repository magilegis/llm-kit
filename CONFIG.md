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
| `exchange_log_path=` | explicit opt-in path for full-content provider-exchange JSONL retention |

Provider credentials (the env vars above), budgets, quotas, and the
concurrency/timeout/pooled-client variables all work the same way — they are
read from the environment and the state directory, not from HTTP.

> **Provider-exchange retention is opt-in.** By default llm-kit does not write
> `provider-exchanges.jsonl`; completions still produce the ordinary usage
> journal and diagnostic receipt references. To retain full normalized provider
> exchanges, pass `exchange_log_path=` explicitly or set
> `LLMKIT_EXCHANGE_LOG=1`. The log is rotated by
> `LLMKIT_EXCHANGE_LOG_MAX_MB` and written with mode `0600`.

> **Registry-file caveat.** The endpoint registry is loaded at process start.
> Passing `registry_file=` sets `LLMKIT_REGISTRY_FILE`; to load a custom catalog
> at startup, set that variable before `llmkit` is first imported.
> `endpoint/configure` writes local/custom endpoints to the same override
> document and reloads the in-process registry, so newly configured endpoints are
> usable without restarting the helper.

Pooled HTTP clients: `LLMKit()` installs a process-wide pooled-client holder
(connection reuse, like the server) unless one is already installed, and its
context manager (`with LLMKit() as gw:`) closes the pool it owns on exit. A
single `LLMKit` instance is thread-safe and may be shared across threads.

## Provider credentials

Each provider endpoint names an **auth secret id** (e.g. `deepseek_api_key`).
llm-kit resolves it from environment variables by convention, then from its
private credentials file `~/.llmkit/credentials.json` (mode `0600`, directory
`0700`; override the path with `LLMKIT_CREDENTIALS_FILE`). Common environment
variables:

| Provider | Environment variable(s) |
| -------- | ----------------------- |
| DeepSeek | `DEEPSEEK_API_KEY` |
| Moonshot / Kimi | `MOONSHOT_API_KEY` (or `MOONSHOT_API_KEY_INTL`) |
| Gemini | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| GLM / Z.AI | `ZAI_API_KEY` / `ZAI_CODING_API_KEY` / `GLM_API_KEY` |
| Groq | `GROQ_API_KEY` |
| Cerebras | `CEREBRAS_API_KEY` |
| DashScope / Qwen | `DASHSCOPE_API_KEY` |
| MiniMax | `MINIMAX_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |

The exact secret ids and the env-var candidates for every configured endpoint
are discoverable at runtime from `providers`, `models`, and `auth/status` (or
their HTTP equivalents). Secret values are never returned by those calls.

`~/.llmkit/credentials.json` is managed by llm-kit's guided setup and
`endpoint/configure` / `auth/login/*` methods. It stores API keys entered
through `endpoint/configure` and OAuth credentials created by llm-kit's own
login flows. Existing external Codex CLI (`~/.codex/auth.json`) and Oh My Pi
(`~/.omp/agent/agent.db`) credentials are read as external sources when
present, but passive inspection never refreshes tokens, takes lock files,
writes SQLite databases, or modifies another application's credential store.
`auth/logout` removes only llm-kit-owned credentials and reports whether
external stores were preserved.

An explicit llm-kit stored credential is authoritative. If it is expired,
invalid, or refresh fails, resolution returns an error instead of silently
falling back to an external Codex/OMP account or environment token. External
sources are consulted only when no llm-kit credential is stored for that
provider.

Smoke-test/verification evidence is bound to the exact endpoint connection
configuration, model definition and configured credential identity. A healthy
result verifies only the tested model, and changing the endpoint URL, model,
or credential invalidates the corresponding evidence. Adding another model to
an existing local/custom endpoint with the same URL, protocol and provider
preserves its registered models; use `"make_default": true` on
`endpoint/configure` to switch the default model.

### Additional onboarding providers and flows

Provider-specific protocol details for the added providers were rebuilt from
the latest Oh My Pi catalogue/auth rules (19.8.14) and kept inside llm-kit:

- **Google Antigravity CLI** — `antigravity-cli` uses the official `agy acp`
  CLI. Login runs `agy acp --login --gemini-dir <private temp dir>`, captures
  the Google authorization URL, accepts the pasted code/callback URL via
  `auth/login/submit`, imports the consumer OAuth grant, and deletes the
  temporary login directory. `LLMKIT_AGY_PATH` (or `PI_AGY_PATH`) can point at
  an existing binary; otherwise llm-kit verifies and installs the official
  release under `~/.llmkit/antigravity/bin` only when login or inference is
  requested. Inference stages the grant into a private per-request
  `--gemini-dir` and speaks ACP over stdio; the user's global `agy`/keychain
  account is never swapped. Passive `auth/status` performs no download or
  process start.
- **Z.ai GLM Coding Plan sign-in** — OAuth authorization-code exchange, Z.ai
  business login, and llm-kit-named project-token provisioning (matching the
  current Oh My Pi hook).
- **Kimi Code Global / China** — separate regional deployments with
  device-code OAuth, Kimi CLI fingerprint headers (`kimi-device-id` stays under
  `~/.llmkit`), and optional `KIMI_CODE_GLOBAL_API_KEY` / `KIMI_API_KEY`
  environment keys.
- **Chinese API-key endpoints** — Alibaba Coding Plan (international/China),
  Alibaba QwenCloud Token Plan (international/China), Qwen Portal, Baidu
  Qianfan, SiliconFlow Global/China, StepFun, Xiaomi MiMo and its Singapore/
  Europe/China Token Plan endpoints, MiniMax Token Plan Global/China, direct
  Tencent Hunyuan, direct ByteDance Volcengine Ark (Doubao), and ZenMux (the
  Oh My Pi aggregator carrying Tencent/Doubao and other Chinese models).
- **Additional existing-provider endpoints** — MiniMax Token Plan variants,
  Xiaomi Token Plan regions, and Z.ai OAuth coding-plan endpoint alongside the
  existing API-key endpoints.
- **Anthropic Claude Pro/Max OAuth** — PKCE authorization-code flow and token
  refresh, with OAuth-shaped Messages API headers; `ANTHROPIC_API_KEY` remains
  accepted through the same endpoint setting.
- **OpenRouter OAuth** — PKCE browser sign-in yielding a durable OpenRouter API
  key stored in llm-kit's private store; the existing API-key flow remains.
- **Google AI Ultra** — loopback/PKCE manual-code flow with a per-sign-in
  DPoP P-256 key, Google token endpoint proofs/nonce retries, and the Gemini
  Interactions API `interactions:createPerUserQuota` transport.
- **GitHub Copilot** — GitHub device-code sign-in and Copilot API headers.
- **Cursor, Devin and Kiro** — sign-in/credential onboarding flows are exposed
  (`cursor`, `devin`, `kiro`); their native inference protocols are not yet
  implemented in llm-kit, so they are marked `auth_only` rather than falsely
  advertised as routable model endpoints.

Provider and endpoint availability is discoverable from `providers`,
`models`, and `auth/status`; secret values are never returned. The direct
Tencent and Volcengine Ark endpoints are provided even though Oh My Pi's
current catalogue exposes those models through aggregators (not direct
providers), and both allow custom deployment/model ids.

Multiple keys can be supplied for one provider (tiered rotation); consult the
endpoint's `auth_secret_refs` in the catalog for the additional ids it accepts.

### Provider onboarding and authentication methods

The same operations are available over stdio JSON-RPC, HTTP, and `LLMKit`:

| Method | Purpose |
| ------ | ------- |
| `providers` | Provider descriptors derived from the endpoint registry, with auth state, login methods, and availability counts. |
| `models` | Catalogue rows plus `availability` (`verified`, `usable`, `authentication_required`, `quota_exhausted`, `unavailable`, `error`), `catalogued`, `credential_status`, `verified`, `reachable`, and reason fields. |
| `auth/status` | **Passive** credential inspection. No refresh, login start, lock-file creation, state write, or external-store mutation. |
| `auth/accounts` | Configured account/credential slots without secret values. |
| `auth/login/start` | Start a supported login: OpenAI Codex (`device_code`/`browser` PKCE), xAI Grok (`device_code`), Google Antigravity CLI (`browser`/manual code via `agy acp --login`), Z.ai GLM Coding Plan (`browser`/manual code), or Kimi Code Global/China (`device_code`). Returns user code/URL, never the device code or verifier. |
| `auth/login/poll` | Advance a device-code login session when the provider polling interval has elapsed. |
| `auth/login/submit` | Submit a pasted redirect URL/code for a browser PKCE login session. |
| `auth/login/cancel` | Cancel and forget an active login session. |
| `auth/logout` | Remove llm-kit-owned OAuth/API-key credentials; environment variables and external app stores are preserved. |
| `endpoint/configure` | Store an API key for an endpoint/provider/setting, or add/replace a local llama.cpp/Ollama/LM Studio or custom OpenAI/Anthropic-compatible endpoint in `registry.json` and reload it. |
| `usage` / `quota` | Usage summary and per-endpoint/credential quota windows. |

A local endpoint configuration example:

```json
{
  "kind": "local",
  "local_kind": "ollama",
  "endpoint_id": "local-ollama",
  "display_name": "Local Qwen",
  "base_url": "http://127.0.0.1:11434/v1",
  "model_id": "qwen:32b:local",
  "context_window_tokens": 32768
}
```

Model ids may contain colons; MagicELISP stores structured
`{endpoint_id, model_id}` bindings internally while showing `model:endpoint`
to users.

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
| `LLMKIT_EXCHANGE_LOG` | off | Set to `1`/`true`/`yes`/`on` to opt in to full-content `provider-exchanges.jsonl` retention. |
| `LLMKIT_EXCHANGE_LOG_MAX_MB` | `256` | Rotate the opt-in provider-exchange log at this size. |
| `LLMKIT_CREDENTIALS_FILE` | `~/.llmkit/credentials.json` | Override llm-kit's private credential store path. |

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
