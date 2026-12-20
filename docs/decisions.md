# Decision log

## 2026-12-19 — Python instead of Go
Decision: Build the gateway in Python with FastAPI and asyncio.
Alternatives: Go.
Reason: Already know Python; the gateway is I/O-bound, so asyncio handles the concurrency. Shared state goes in Redis so multiple workers can scale it.

## 2026-12-19 — No batching in the gateway
Decision: Do not batch requests in InferMesh.
Alternatives: Micro-batching window of 10–50 ms.
Reason: vLLM/Ollama already do continuous batching; gateway batching adds latency and complexity for no throughput gain.

## 2026-12-19 — App factory + `--factory` instead of a module-level `app`
Decision: `create_app(config)` builds the app; uvicorn runs `infermesh.main:app_factory --factory`.
Alternatives: a global `app = FastAPI()` at import time.
Reason: Config is loaded at call time, so tests can pass their own config and nothing touches the filesystem or env on import.

## 2026-12-19 — YAML for structure, env vars for secrets
Decision: `config.yaml` holds providers/models/limits; providers name the env var (`api_key_env`) and the key is read at use time. `config.yaml` and `.env` are git-ignored.
Alternatives: everything in env vars; secrets in YAML.
Reason: Nested provider/model lists are awkward in env vars; secrets must never be committed.

## 2026-12-19 — Missing config.yaml yields defaults
Decision: `load_config` returns defaults when the file doesn't exist.
Alternatives: fail at startup.
Reason: Lets the app boot (and tests run) with zero setup; providers simply list as empty. Revisit in Step 1.2 if an empty provider list should be an error.

## 2026-12-19 — `uv` pinned to Python 3.12
Decision: `.python-version` is 3.12 although Python 3.15 is installed.
Reason: Matches the plan's target and avoids missing wheels for dependencies on the newest interpreter.
## 2026-12-19 — Pass unknown fields through (`extra="allow"`)
Decision: Request/response Pydantic models allow extra fields instead of listing every OpenAI field.
Alternatives: model the full OpenAI schema; `extra="forbid"`.
Reason: Clients send `tools`, `response_format`, `seed`, etc. Dropping them silently breaks apps; modelling everything is a treadmill. We validate only what the gateway acts on (`model`, `messages`, `max_tokens`, `temperature`, `stream`).

## 2026-12-19 — One generic OpenAI-compatible adapter
Decision: Groq, Gemini, OpenRouter, Ollama and the mock all use `OpenAICompatProvider`; a provider is just config (base URL, key env var, models).
Alternatives: one class per provider.
Reason: They all speak the same wire format; adding a provider is a YAML edit. A specialised adapter is only needed for non-OpenAI protocols (Anthropic pass-through, Week 3).

## 2026-12-19 — Provider model = `provider/model` or bare id; `auto*` rejected for now
Decision: `groq/llama-3.3-70b-versatile` selects exactly; a bare id picks the first provider that has it. `auto`, `auto-cheap`... return 400 `model_not_supported_yet` until Step 2.1.
Alternatives: make `auto` pick the first model as a placeholder.
Reason: A placeholder would silently route to something arbitrary and hide that the router doesn't exist yet. Failing loudly is more honest.

## 2026-12-19 — Pull the first stream chunk before returning the response
Decision: The endpoint awaits the first upstream chunk, then returns `StreamingResponse`.
Alternatives: return the response immediately and report errors in-stream.
Reason: Once the 200 status line is sent it can't be taken back. Waiting for the first chunk means connection errors, 4xx/5xx and bad models still yield real HTTP errors, and later retry/fallback (Week 3) hooks in at exactly this point. Cost: the response starts after TTFT rather than before (no practical difference to the client).

## 2026-12-19 — Upstream status mapping
Decision: Upstream 400/404/413/422/429 pass through with the same status; everything else (401, 5xx, bad body) becomes 502; timeouts become 504. `retryable` is set for 408/429/5xx/transport errors.
Alternatives: forward every upstream status verbatim.
Reason: An upstream 401 means *our* provider key is wrong, which would mislead a client into thinking *their* key is bad. `retryable` is recorded now so Week 3 retries need no refactor.

## 2026-12-19 — No gateway auth in Week 1
Decision: `/v1/*` is unauthenticated until Step 2.2 (hashed API keys).
Alternatives: a temporary static token.
Reason: Keys, budgets and the ledger are designed together in Week 2; a throwaway scheme would be rewritten. Do not expose the gateway publicly (it holds real provider keys) before then.

## 2026-12-19 — Token usage fallback estimate is ~4 chars/token
Decision: If a provider omits `usage`, estimate `len(text)//4` and set `X-InferMesh-Tokens-Estimated: true`.
Alternatives: tiktoken now.
Reason: Real counting arrives with admission control (Step 2.3). Not applied to streams yet; `include_usage` is requested instead.

## 2026-12-19 — Only `total` timeout is active; first-token timeout deferred
Decision: `timeouts.first_token` is parsed but unused until Step 3.1.
Reason: It needs `asyncio.timeout` around the first chunk plus the retry machinery to be meaningful.

## 2026-12-19 — Mock provider is a top-level package, tested in-process
Decision: `mockprovider/` sits beside `src/`, is not part of the installed wheel, and tests mount it as the gateway's httpx transport (`ASGITransport`).
Alternatives: run it as a subprocess in tests; ship it inside `infermesh`.
Reason: In-process = fast, deterministic, no ports. Keeping it out of the wheel keeps the production image lean (its own tiny Dockerfile).

## 2026-12-19 — Dropped: Ollama model pull in compose
Decision: Compose starts Ollama but doesn't auto-pull a model.
Reason: Multi-GB download on first `up`. Documented as one manual command instead.
## 2026-12-19 — Reasoning models spend `max_tokens` on hidden reasoning
Observed (real Groq, `openai/gpt-oss-20b/120b`): with `max_tokens=60` the reply was empty and `finish_reason="length"`: 58 of 60 tokens went to reasoning. A 5-word answer needed ~222 completion tokens (206 reasoning) at `max_tokens=500`. The gateway passes `reasoning` and `completion_tokens_details` through untouched.
Decision: nothing to fix in the gateway, but Step 2.3 must account for it: the reservation (`max_tokens x output_price`) is an upper bound, so the default cap (`admission.default_max_tokens`) must be generous (>=1024) for reasoning models, and settlement must bill actual `completion_tokens` (which include reasoning tokens).
Also: TTFT for these models includes the reasoning phase, so compare TTFT per model family in benchmarks E6/E7, not across them.
## 2026-12-19 — Per-model `min_max_tokens` floor and `default_params`
Decision: A model's config may set `min_max_tokens` (a smaller client cap is raised to it, reported in `X-InferMesh-Max-Tokens-Adjusted: 60->1024`) and `default_params` (extra fields such as `reasoning_effort: low`, applied only if the client didn't send them). An omitted `max_tokens` stays omitted.
Alternatives: leave it to every client; reject small caps with a 400; add the floor silently.
Reason: Clients using `auto` won't know they were routed to a reasoning model, so the gateway must handle it. Trade-off: the client's cap is no longer a strict limit on these models, so a reply can be longer and cost more than asked; the header makes that visible. Step 2.3 must reserve budget using the adjusted value, not the client's.
## 2026-12-19 — Router = hard filters in the engine, ordering in the policies
Decision: `Router` applies constraints (auto_route, privacy, context window, health); a `Policy` only orders what is left.
Alternatives: each policy filters for itself.
Reason: A new policy (latency-aware, learned) can't forget the privacy filter. Filters run in order, and the one that empties the list decides the error code.

## 2026-12-19 — `auto_route: false` for the mock and (initially) Ollama
Decision: A model can be excluded from `auto*` while staying reachable by name.
Alternatives: exclude by provider name; rely on health checks.
Reason: On price alone the mock and Ollama ($0) would win every cheapest-first choice, so `auto` would return fake text or hit a model that was never pulled. Enable Ollama after pulling its model; until then `auto-private` fails with `no_private_model` rather than leaking to a cloud model.

## 2026-12-19 — Privacy: explicit header, fails safe
Decision: `X-InferMesh-Private: true` restricts any request to private models, including explicitly named ones (400 `privacy_violation`). Any value other than false/0/no counts as private.
Alternatives: honour it only for `auto*`; detect private data automatically.
Reason: A typo must not send private data to a provider that may train on it. Automatic detection is unreliable.

## 2026-12-19 — Rules policy: one point per signal
Decision: Signals = code, math, reasoning words, long prompt (>2000 tokens), long output (>2000). Tier wanted = 1 + signals, max 3. Keywords are checked only in the last user message.
Alternatives: weighted scores; scanning the whole conversation.
Reason: Simple to explain and to debug via `X-InferMesh-Route-Reason`. Scanning system prompts would mark every request of a coding app as hard. Thresholds are guesses; experiment E1 measures them. Known weakness: keywords misfire ("dress code") and only English is covered, which is what the learned router should beat.

## 2026-12-19 — Cost estimate assumes the full output cap
Decision: Estimated cost = prompt tokens x input price + output cap (default 1024, raised to the model's floor) x output price.
Reason: Same upper-bound formula the budget reservation will use in Step 2.3. It overestimates short replies but is mostly used to compare models.

## 2026-12-19 — Deferred: `latency-aware`, `learned`, trying fallbacks
Decision: Config accepts only fixed | cheapest-healthy | rules; only the first candidate is called. `is_healthy` is a constant True.
Reason: They need metrics (Week 3), a trained model (Week 4), the fallback loop (Step 3.3) and the health checker (Step 2.6). Rejecting unknown policy names at startup beats silently ignoring them.

## 2026-12-19 — Support `max_completion_tokens`
Decision: Routing and the `min_max_tokens` floor treat it like `max_tokens`.
Reason: It is OpenAI's newer name for the cap; without this, such clients would still get empty replies from reasoning models.

## 2026-12-19 — Week 2 order: route -> key limits -> budget -> queue -> provider limit
Decision: Differs from the plan's diagram, which reserves budget before routing.
Reason: A reservation needs a price, and the price depends on the chosen model. Routing is pure computation, so doing it first is free. Rate limits come before the budget because a refusal there needs no refund. The provider's limit is taken last, right before the call, so it counts real sends.

## 2026-12-19 — An output cap is always sent upstream (supersedes "omitted stays omitted")
Decision: No client cap means `admission.default_max_tokens` (2048).
Reason: Without a cap a reply has no maximum cost, so a budget could not be guaranteed. Trade-off: very long answers need an explicit `max_tokens`.

## 2026-12-19 — What "never overspend" means
Decision: Reserve `(prompt x 1.1 + prompt_overhead) x input price + cap x n x output price`, atomically in Lua, and settle to the real cost afterwards. Integer micro-dollars, rounded up.
Limits: exact as long as the prompt estimate holds; output can't exceed its cap. Images and unfamiliar tokenizers are estimates, so a single request could exceed its own reservation slightly, and the excess is still recorded. If a gateway process is killed mid-request, its reservation counts as spent until the day/month ends (safe direction). Failed calls are refunded in full, as the plan says, even though a provider may bill a timed-out one.

## 2026-12-19 — Fail closed
Decision: Redis or Postgres down -> 503. Auth is on by default, and the gateway refuses to start without both. The admin API stays off while its token is missing or `change-me`.
Alternatives: let requests through when Redis is down.
Reason: Failing open turns a Redis outage into unlimited spending.

## 2026-12-19 — No cache for API keys
Decision: Every request looks its key up in Postgres by SHA-256 hash.
Alternatives: cache for a few seconds.
Reason: About a millisecond, and revoking a key works immediately on every worker. Revisit if benchmarks show it matters. No `compare_digest` needed here: the lookup is by hash of 256 random bits. The admin token does use it.

## 2026-12-19 — Own gate instead of asyncio.Queue + Semaphore
Decision: One `Gate` per provider: limited slots plus bounded, weighted waiting lists of futures.
Alternatives: the plan's `asyncio.Queue` per priority with worker tasks; one global queue.
Reason: Each request keeps running in its own coroutine, so cancelling it removes it from the queue and streaming needs no plumbing. One gate per provider means a slow provider can't block the others. Capacity is per process, as the plan accepts.

## 2026-12-19 — Provider limit = small burst + slower refill
Decision: For rpm R: burst B = max(1, R/5), refill R - B per minute.
Reason: A plain bucket (capacity R, refill R/min) lets through up to 2R in the first minute, which a free tier answers with 429s. With B + (R - B) = R, no 60-second window exceeds R.

## 2026-12-19 — A busy provider diverts `auto`, but delays an explicit request
Decision: `auto*` takes the next candidate if the first provider has no requests left this minute (`fallback_used = true`); a model named explicitly waits up to `queue.max_wait`, then gets 429.
Note: This is choosing before the call. Falling back after a failed call is Step 3.3.

## 2026-12-19 — Ledger: batched background writer, rows may be lost
Decision: A bounded in-memory queue and one writer task. On shutdown it flushes; on a crash, or after 4 failed writes, rows are lost (and logged).
Reason: Enforcement uses Redis, not the ledger, so losing a row affects reports, not limits. Rejected requests are recorded too; failed logins are not, or anyone could fill the table.

## 2026-12-19 — Priority header can only lower
Decision: `X-InferMesh-Priority` can't exceed the key's own priority.
Reason: Otherwise every client would send `high`.

## 2026-12-19 — Fixed: stream cleanup was not guaranteed (Week 1 bug)
Found: Week 1 relied on a `finally` inside the stream generator. On disconnect, Starlette cancels the scope it runs in, so it could stay suspended until garbage collection, or never start.
Decision: `ManagedStream` cleans up around the whole response, shielded from cancellation. Tested over real sockets.

## 2026-12-19 — Fixed: unrequested usage chunk (Week 1 bug)
Found: The gateway asks providers for a final usage chunk (no `choices`) and forwarded it to clients that never asked, crashing the common `chunk.choices[0]`.
Decision: Forward it only if the client set `stream_options.include_usage`.

## 2026-12-19 — LM Studio as the private provider; Ollama optional
Decision: `qwen/qwen3.5-4b` via LM Studio, tier 1, private, `reasoning_effort: none`. Ollama moved to a Compose profile.
Reason: Measured on "Say hello in five words": 27 s and an empty reply with thinking, 0.45 s without. `chat_template_kwargs.enable_thinking=false` had no effect. At $0 it wins all easy `auto` requests; when LM Studio is closed, the health check removes it. `context` is the loaded length (8192), not the model's maximum.

## 2026-12-19 — Integration tests use real Postgres and Redis
Decision: testcontainers; skipped if Docker isn't running.
Alternatives: fakeredis, SQLite.
Reason: The point is to prove atomicity, which a fake can't.

## 2026-12-19 — Steps 3.1 to 3.3 built as one unit
Reason: Timeouts, retries, breaker and fallback are one loop (`Pipeline.run`): every failure needs one decision, "same model, next model, or give up".

## 2026-12-19 — When to retry, when to move on
Decision: Retry the same model (up to 3 attempts) for brief failures: 5xx, connection errors. Move on at once for timeouts and 429s if another candidate exists, and for 401/402/403/404 (our key, credit or a missing model). Give up at once on other 4xx: the request itself is wrong.
Alternatives: always retry N times first; always fall back first.
Reason: Retrying a 500 costs about 0.2 s and keeps the cheap model. Retrying a timeout costs another full timeout. A model named explicitly is never swapped for another.

## 2026-12-19 — `total` really is total; `first_token` waits for real output
Found: httpx timeouts apply per network read, so a slow trickle never hit the 60 s limit.
Decision: The gateway sets its own deadline around each call. For streams, output is held back until the first text (or tool call) arrives, because many providers open with an empty chunk that proves nothing. Reasoning text counts as output.
Trade-off: streams longer than `total` are cut off with an error event; raise it for slow local models (LM Studio has 120 s).

## 2026-12-19 — Errors inside a 200 stream are errors
Found: Providers report late failures as a `data: {"error": ...}` chunk, which Week 1 code forwarded and counted as success.

## 2026-12-19 — Breaker opens on 5 failures in a row OR a 50% failure rate
Alternatives: 5 failures within 30 s (the plan); failure rate only.
Reason: The plan's rule opens on a busy provider with 1% errors. Failure rate alone was tried first, and a live outage test showed 88 failed calls before it opened, because recent successes diluted the rate. With the in-a-row rule: 6. 429 doesn't count (busy, not broken); 401 does (no call can succeed).

## 2026-12-19 — Breaker state is checked twice per attempt
Decision: Look before queueing (fail fast), and take the pass right before the call.
Reason: The circuit may open while a request waits in the queue. One or two extra Redis round trips; measure in E2.

## 2026-12-19 — The budget follows the model
Decision: On fallback the reservation is resized to the new model's price. If that doesn't fit, the next candidate is tried.
Consequence: With `auto`, a key whose money has run out still gets answers from free local models instead of `budget_exceeded`. The response headers show which model answered. Restrict `allowed_models` if that isn't wanted.

## 2026-12-19 — Failed attempts are not billed
Decision: Only the answer is charged to the key; `attempts` is recorded in the ledger.
Limit: A provider may bill a call that timed out on our side, so real cost can be slightly higher.

## 2026-12-19 — Metric labels must have few values
Decision: Labels are provider, model, policy, status, priority, error code and key *name*. Session and request ids go to the ledger and traces. For Claude Code, the model name comes from the caller, so anything that isn't `claude-*`, or that Anthropic rejects, becomes `other`.
Reason: Every combination of label values is a separate time series in Prometheus's memory.

## 2026-12-19 — Grafana reads both Prometheus and the ledger
Decision: Rates and percentiles come from Prometheus; totals, tables and all Claude Code panels from Postgres.
Reason: Found while looking at real screenshots: a per-second rate of 2 requests per hour is an empty chart, and Prometheus counters are estimates. The ledger is exact, but too slow for live load tests.
Limit: The ledger panels always show the main stack, also when stack = bench.

## 2026-12-19 — Dashboards are generated from a Python file
Alternatives: edit in the browser and export JSON.
Reason: 5 dashboards are 230 KB of JSON but 350 lines of Python, with the same colours and units everywhere. The JSON is committed too, so Grafana needs no extra step.

## 2026-12-19 — Own spans instead of automatic instrumentation
Decision: One root span per request that lasts until the last streamed byte, with `admission`, `route`, `queue`, `provider.call`, `normalize` below it. `ledger.write` has its own trace, because one batch serves many requests.
Alternatives: FastAPI and httpx instrumentation.
Reason: Automatic spans add noise (health checks, scrapes) and would send our trace headers to providers. FastAPI even started by itself as soon as a global tracer existed, so ours isn't registered globally. Exception texts are not recorded: they can quote the prompt.

## 2026-12-19 — Claude Code: pure pass-through, InferMesh key in its own header
Decision: Body bytes, `anthropic-*` headers, `Authorization`, errors and the stream are forwarded untouched. The InferMesh key travels in `X-InferMesh-Key` and is removed. No retries, breaker, budget or rerouting; only the key's request limit applies.
Alternatives: no key at all; a real Anthropic API key in the gateway.
Reason: `Authorization` carries the user's own claude.ai login. Without a key, anybody who reaches the port could use the gateway. Claude Code retries by itself, and retries on two levels multiply. An API key would cost money per token.
Verified: a real `claude -p` call with a subscription login worked (2 requests, streamed). A long interactive session with tools is still to be tried.

## 2026-12-19 — Claude Code costs are recorded as 0
Reason: With a subscription there is no price per token. Tokens, including cached ones, are recorded, so a reference price can be added later.

## 2026-12-19 — aiohttp under httpx for provider calls
Found: 300 parallel streams on one worker: 7% succeeded. A profile showed 44% of the CPU in httpx's connection pool, which scans every open connection at each request start and end.
Decision: `httpx-aiohttp`: the httpx API and error types on top of aiohttp's pool. Same test afterwards: 99.5%, 5x the tokens per second.
Alternatives: several small httpx pools; rewriting the adapter for aiohttp.
Note: The Anthropic pass-through keeps plain httpx; it has few connections.

## 2026-12-19 — Pool size follows `max_concurrency`
Reason: The queue is where requests should wait, fairly and by priority. A smaller pool would be a second, hidden queue whose waiting counts as a connect timeout.

## 2026-12-19 — Fixed: provider connections were never reused after a stream (Week 1 bug)
Found: The leak test showed 0 idle connections. The adapter stopped reading at `[DONE]`, just before the end of the HTTP body, so the connection had to be closed, and every stream paid for a new TLS handshake.
Decision: Read to the end, for at most 0.1 s, and keep idle connections for 60 s.

## 2026-12-19 — API keys are cached for 5 seconds
Found: Under overload some callers waited 20 s, all of it in the key lookup. asyncpg's pool lets newcomers overtake waiting requests.
Decision: One query per key and worker every 5 s; parallel requests share the running query.
Trade-off: A revoked key works for up to 5 s on *other* workers (at once on the one that revoked it). Failed lookups aren't cached.

## 2026-12-19 — Redis commands wait in a fair line
Found: The same overtaking in redis-py's `BlockingConnectionPool`: 5 s timeouts for some, fast service for others.
Decision: `FairRedis` puts an `asyncio.Semaphore` (first come, first served) in front. p99 is now close to p50 under overload.

## 2026-12-19 — An overloaded gateway doesn't blame providers, and refuses new work
Found: At 1,000 streams on one worker, 10% succeeded. With the CPU full, our own timers fired late, looked like provider timeouts, and opened the circuits of healthy providers.
Decision: (1) If the event loop ran more than 50 ms late in the last 2 s, a timeout isn't reported to the breaker. (2) If *every* timer in the last 2 s was that late, new requests get 503 `gateway_overloaded`.
Alternatives: refuse as soon as one timer is late. Tried: a harmless burst of 500 requests was refused completely.
Result: 92% at four times the sensible load, and the rest are instant, honest refusals.

## 2026-12-19 — Providers that are down are re-checked every 5 s
Found: After the first chaos run, traffic didn't return to the cheaper provider for 25 s and more, because the health check runs every 30 s.
Decision: `health.recheck: 5` for unhealthy providers only.

## 2026-12-19 — A separate bench stack
Decision: `docker-compose.bench.yml` with its own database, Redis and two mocks, on port 8081.
Reason: A load test must not touch real keys, budgets, the ledger or free-tier limits. It can't even reach a real provider.

## 2026-12-19 — Known limit: a long queue doesn't divert `auto`
Found: With 30 slots and 200 users, everybody waited 12 s for mock-a while mock-b was idle. `auto` moves on when a provider fails, is rate limited or its queue is *full*, but not when the queue is merely long.
Decision: Left as is for now. Diverting costs money (the next model is usually dearer), so it needs a rule such as "if the wait exceeds N seconds".

## 2026-12-19 — Evaluation set: 500 items from five public sources
Decision: GSM8K 120, MMLU 100, MMLU-Pro 100, PopQA 140, BillSum 40; split 55/20/25 within each source. The built file is committed; rebuilding it invalidates all labels.
Alternatives: 300 items (faster to label, but the test result would be even less certain); MATH for hard maths; code tasks.
Reason: Free tiers limit how many items can be labelled. MATH contains copyrighted competition problems and has been taken down before. Code can only be scored by running it.

## 2026-12-19 — The answer format goes into the system message
Decision: "End with 'Answer: <letter>'" is never part of the user message.
Reason: Each source has its own format. The router reads the user message, so it would learn to recognise the source instead of the difficulty, look great in the test and fail on real prompts.

## 2026-12-19 — Guarding against leaks between training and test
Decision: Questions that share more than a fifth of their 8-word sequences count as the same; only one is kept. MMLU-Pro rows copied from MMLU are excluded, as is MMLU's `moral_scenarios` (one long text repeated hundreds of times). A test checks the committed file.

## 2026-12-19 — PopQA is filtered for clear questions
Found by reading samples: "What is Peter's occupation?", "What genre is Speak?".
Decision: Drop questions asked twice with different answers, subjects whose Wikipedia title needs brackets ("Speak (song)"), and the vague relations genre and occupation.

## 2026-12-19 — Scoring is lenient on format and strict on content
Decision: A missing "Answer:" line is forgiven if the result is clear; a list of guesses is not.
Reason: We measure whether the model knows the answer. Format errors would look like wrong answers and teach the router nonsense.

## 2026-12-19 — The judge is a model that isn't being compared
Decision: Summaries are graded 1 to 5 with fixed criteria and a reference; 4 and 5 pass. The judge is Groq `gpt-oss-120b` (see the next entry).
Reason: Models tend to prefer their own style. Only 40 of 500 items depend on a judge at all.

## 2026-12-19 — Models for labelling: Qwen 4B (cheap), Gemini 3.5 Flash-Lite (strong), gpt-oss-120b (judge)
**Superseded the same day: see "The router learns from Qwen, Haiku and Sonnet".**
Decision: LM Studio `qwen/qwen3.5-4b` against `gemini-3.5-flash-lite`; Groq `gpt-oss-120b` only grades the 40 x 2 summaries.
Alternatives, all tried on the same day:
- Groq as the strong model: its response headers say 100 requests per day, so 500 answers take 5 days. 80 grades fit into one day.
- Gemma 4 31B and 26B, free on the same Gemini key with reportedly far higher limits: about half of the calls failed ("high demand"), the others took 50 to 80 s.
- A larger local model: the GPU has 6 GB, too little for one that is clearly stronger.
- New accounts (Cerebras, Mistral, OpenRouter): not needed, and the published limits contradict each other.
Reason: Flash-Lite answered a hard maths question in 1.5 s, and the key exists already.
Open: its daily limit isn't in the response headers; trackers say about 500 or more. The script must save its progress and continue the next day if needed.

## 2026-12-19 — Claude Code: Sonnet or Haiku, chosen by the gateway, only on request
Decision: With `X-InferMesh-Route: auto`, requests for `claude-sonnet-5-5` go to `claude-haiku-5-5` while the conversation looks easy. Without the header nothing changes: the path stays a byte-for-byte pass-through.
Alternatives: always on (a pass-through must not surprise anybody); a made-up model name such as `auto` (Claude Code picks its settings by model name); Opus as a third level (not asked for, and `/model opus` still works).
Reason: Haiku 5.5 costs a twentieth of Sonnet 5.5 per token up to 100,000 prompt tokens. Both are Claude models, so the plan's rule "no Claude Code traffic to non-Claude models" holds.

## 2026-12-19 — A conversation may move up to Sonnet, never down
Reason: Caches belong to one model, so each switch pays for the context again. Sonnet 5.5 can read Haiku 5.5's thinking, Haiku can't read Sonnet's. And a hard task that became easy is hard to tell from a short "go on".

## 2026-12-19 — The choice is computed from the request, not stored
Decision: The rules look at all user messages of the conversation, which Claude Code sends every time.
Alternatives: remember the choice per session in Redis.
Reason: What was hard once stays in the history, so the result sticks by itself. No expiry, no shared state, and subagents (same session id, another conversation) are judged separately. After a compaction the history is new, but so is the cache.

## 2026-12-19 — If Anthropic refuses a changed request, the original is sent
Decision: On 400, 403 or 404 for a request that we rewrote, the caller's own bytes go out. 429 and 5xx are passed on.
Reason: Claude Code adds new settings all the time, and some may work only on Sonnet. It also answers a 400 by switching its own features off, which a routing option must not cause. This is the only retry on this path.

## 2026-12-19 — The learned router isn't used for Claude Code
Reason: It learns from exam questions. Those say nothing about editing files over many turns. The rules here are a first guess: keywords, length, failing tools.

## 2026-12-19 — One writer at a time for the collected answers
Found: A unit test failed about one run in four. Two models finishing at the same moment appended in two threads, and one line overwrote the other. The real run had lost answers the same way.
Decision: An `asyncio.Lock` around each write, and a test with 150 questions that fails without it. The run was restarted and asks again for what is missing.
Reason: Appending isn't atomic on Windows: "go to the end" and "write" are two steps.

## 2026-12-19 — The router learns from Qwen, Haiku and Sonnet
Decision: Three models from cheap to strong: Qwen 3.5 4B on the own GPU, Claude Haiku 5.5, Claude Sonnet 5.5. Haiku and Sonnet are asked through `claude -p`, which uses the Claude plan. Gemini only grades the summaries.
Alternatives: Qwen against Gemini Flash-Lite (started; daily limits made it slow, and two models make a simpler ladder than the gateway's three tiers); the paid Anthropic API (no money).
Reason: Wanted by the owner. Haiku and Sonnet differ 20-fold in price, so routing between them matters.
Consequences: Claude Code adds about 1,000 tokens of its own to each question. A line fitted through (tokens of the bare question, tokens billed) gives that constant, and the cost calculation subtracts it. The live gateway can't send `auto` requests to Haiku or Sonnet without a paid API key, so there the tiers stand for the configured models.

## 2026-12-19 — Qwen answers without its reasoning step
Alternatives: with reasoning.
Reason: 25 minutes instead of 7 hours for 500 questions, and 11 of 12 checked answers were right without it. A cheap tier that thinks for a minute isn't what `auto` should offer.

## 2026-12-19 — Gemini as the judge, and what it's worth
Decision: Keep Gemini's grades, but report the results with and without summaries.
Found: It passed 119 of 120 summaries. On 25 that Groq's gpt-oss-120b had graded too, they agreed on only 15, and Groq passed 16 where Gemini passed 24.
Alternatives: grade everything with Groq (100 requests a day); drop summaries.
Reason: Summaries are 8% of the questions, and the conclusion is the same without them. A judge that passes everything teaches nothing, but doesn't mislead either.

## 2026-12-19 — Short forms of names count as right
Found: "Roman Catholic" was marked wrong because the answer key said "Roman Catholic Church".
Decision: An answer of at least two words that is part of an accepted name counts.
Reason: We measure knowledge, not spelling. One word isn't enough: "John" isn't "John Smith".

## 2026-12-19 — "Good enough" = right, or nobody dearer is right either
Alternatives: simply "right".
Reason: If all models fail, the expensive one only fails at a higher price. 32 of 500 questions are like that.

## 2026-12-19 — Logistic regression, written by hand
Alternatives: scikit-learn (now a development package that checks our result); gradient-boosted trees or embeddings (275 training examples are too few, and an embedding costs a model call per request).
Reason: The project is for learning. It needs 0.13 ms per prompt, and each weight can be read. Our result equals scikit-learn's to six digits.

## 2026-12-19 — Gateway and training share the feature code; weights are JSON
Alternatives: two implementations; a pickle file.
Reason: The classic bug of learned systems is a feature computed slightly differently in production. A pickle can run code when it's loaded; JSON can't. A weights file that was trained with other features is refused at start-up.
Left out: "number of messages", which was in the plan. It's 2 in every training example, so nothing can be learned from it.

## 2026-12-19 — The threshold may cost at most 2 points of quality
Decision: The cheapest threshold whose quality is within 2 points of "always Sonnet" on training and validation questions: 0.92. Training questions are judged by models that hadn't seen them (cross-validation).
Alternatives: the validation set alone (100 questions: too shaky); 0.5 (treats a wrong answer and a wasted cent as equally bad).

## 2026-12-19 — `learned` is the default for `auto` in the example configuration
Result on the test questions: the same score as always Sonnet, 79% cheaper; `rules` scored 16 points lower.
Against it: "always Haiku" is cheaper still and can't be told apart with 125 questions. And on everyday chat the router is untested: "hi" goes to the top tier. Tier 1 is rarely used (12 of 125), so with free-tier models in tier 2 and 3 their daily limits are reached sooner than with `rules`.
Reason: When unsure it chooses the better model. That mistake costs a fraction of a cent; the opposite one costs a wrong answer. `rules` remains available.

## 2026-12-19 — The test set was used once
Decision: After the evaluation nothing about the training was changed.
Reason: Every look followed by a change would turn the test into training data.

## 2026-12-19 — Fixed: a burst after a quiet spell opened the circuit breaker
Found: The budget test lost 119 of 500 requests to `circuit_open`, although the provider was fine. Providers close idle connections (the mock after 5 s). A burst at that moment was sent on connections that were just closing; they all failed together, and 5 failures in a row open the breaker.
Decision: If the provider hangs up before the first byte of the answer, send the request again at once, one time, and only report the second failure.
Alternatives: close our idle connections earlier (every provider has another limit, and each new connection costs a TLS handshake); count simultaneous failures as one (hides real outages).
Risk: the provider might have started on the first request. The normal retries have the same risk.

## 2026-12-19 — Fixed: an unfair speed comparison
Found: Qwen's first token came 270 ms *earlier* through the gateway. The direct call always went first, and LM Studio remembers the last prompts, so the second caller got a head start.
Decision: Different prompts, changing order, and 127.0.0.1 instead of `localhost`. Result: the gateway adds 17 ms.

## 2026-12-19 — CI: one file, Docker for the integration tests
Decision: Every push runs lint, types, tests, a check for known security holes, and builds and starts the images. Version tags publish the image.
Alternatives: Postgres and Redis as CI services, as planned. The tests start their own (testcontainers), so CI and the PC run the same thing.
Reason for one extra check: these tests skip themselves when Docker is missing. In CI a skip must count as a failure.

## 2026-12-19 — Deployment: a Compose file with Caddy; not deployed
Decision: Caddy is the only door to the internet and lets only `/v1/*` and `/healthz` through. `/admin` and `/metrics` need an SSH tunnel. A container dumps the database once a day and keeps 31 dumps.
Alternatives: Kubernetes (far too much for one server); Grafana on the server (1 GB of memory and another login).
Tested on the PC with throwaway data: HTTPS, redirect, blocked paths, streaming through Caddy, and restoring a backup. A real server costs money, so that step is left to the owner.
