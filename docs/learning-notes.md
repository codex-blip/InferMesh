# Learning notes

## Step 1.1 — Skeleton

**App factory.** `create_app()` returns a configured `FastAPI` object instead of creating one at import time. Importing a module should be side-effect free; with a factory, tests build an app with their own config, and uvicorn calls it via `--factory`.

**Lifespan.** An `@asynccontextmanager` async generator: code before `yield` runs at startup, code after at shutdown. It replaces the old `on_event` hooks. It is where shared resources (one `httpx.AsyncClient` per provider, background tasks) will be created and closed, so they're created once on the event loop rather than per request. `app.state` is the shared bag those resources hang off.

**Configuration layering.** Pydantic models validate the YAML structure (typed, with defaults and bounds such as `tier` in 1..3, so a typo fails at startup rather than at 3 a.m.). `pydantic-settings` reads process-level knobs from `INFERMESH_*` env vars. Secrets stay out of the file: the YAML stores the *name* of the env var.

**Liveness vs readiness.** `/healthz` answers "is the process alive?" — if it fails, restart me. `/readyz` answers "can I serve traffic?" — if it fails, stop sending me requests but don't kill me (e.g. Redis is briefly down). Orchestrators treat them differently. Readiness checks are a dict on `app.state` so Postgres/Redis can register later.

**Structured logging.** `structlog` emits key-value events (JSON in prod), so logs are queryable (`event="startup" providers=[...]`) instead of free text.

**Testing async apps.** `httpx.ASGITransport` calls the ASGI app in-process: no sockets, no server, still real request handling. `asyncio_mode = "auto"` lets `async def test_*` run without decorators. Note ASGITransport doesn't run lifespan, so the readiness test enters `app.router.lifespan_context` manually.
## Step 1.2 — Provider interface and the OpenAI-compatible adapter

**Adapter pattern.** The gateway talks to a `Provider` *interface* (`models`, `chat`, `chat_stream`, `health`); each backend hides behind it. Because Groq, Gemini's OpenAI endpoint, OpenRouter and Ollama all speak the OpenAI wire format, a single class parameterised by config covers them all. Python's `typing.Protocol` gives this structurally: anything with the right methods *is* a Provider, no inheritance required, and mypy checks it.

**Pydantic `extra="allow"`.** We validate only what we act on and carry every other field through untouched, so features we don't know about (tools, seed, ...) still reach the provider.

**Connection pooling.** One `httpx.AsyncClient` per provider, created at startup and closed in the lifespan. Opening a TCP+TLS connection costs several round trips; a pool keeps connections alive and reuses them, so per-request overhead drops to the request itself. Creating a client per request would throw that away and leak sockets.

**Trailing-slash trap.** httpx resolves `"chat/completions"` against `base_url` using URL-joining rules: `https://x/v1` + `chat/completions` drops `v1`, while `https://x/v1/` keeps it. We normalise to exactly one trailing slash.

**Error taxonomy.** `ProviderError` carries `status_code`, `retryable`, `code`. Timeouts and connection failures (httpx raises different exceptions for each) are retryable; a 400 is not (resending the same bad request can't succeed). Deciding this once, at the adapter boundary, keeps the resilience layer simple later.

## Step 1.3 — `/v1/chat/completions` (non-streaming)

**Request path.** FastAPI parses the body into `ChatRequest` (Pydantic validates types, `messages` non-empty, `temperature` in [0, 2]). `registry.resolve()` maps the requested name to a (provider, model). We copy the request with the upstream's own model id (`model_copy(update=...)`), call the adapter, and return the normalised body plus `X-InferMesh-*` headers.

**Cost.** `cost = (prompt_tokens x input_price + completion_tokens x output_price) / 1,000,000`, with prices per 1M tokens. E.g. 1,000 prompt + 500 completion tokens at $0.59/$0.79 = (1000x0.59 + 500x0.79)/10^6 = $0.000985.

**OpenAI-shaped errors.** SDKs parse `{"error": {"message","type","param","code"}}`. FastAPI's own validation errors look different (`{"detail": [...]}`), so we register exception handlers that translate them. Result: the official SDK raises `NotFoundError` with `.code == "model_not_found"`.

## Step 1.4 — Streaming (SSE)

**HTTP vs SSE.** A normal response has a known length and arrives at once. SSE is a long-lived HTTP response with `Content-Type: text/event-stream` and chunked transfer encoding: the server keeps the body open and writes `data: <json>\n\n` events as they're produced; `data: [DONE]` is OpenAI's end marker.

**Async generators.** A function with `async def` + `yield` produces values lazily, awaiting I/O between them. `StreamingResponse` iterates the generator and writes each yielded bytes object to the socket immediately. `relay()` is one generator wrapping another (upstream chunks in, SSE bytes out), so memory use stays constant however long the answer is. Verified with real sockets: with the mock at 2 tokens/s, chunks reach the client ~500 ms apart (no buffering).

**Why we pull the first chunk early.** The HTTP status line is sent with the first byte. If we returned `StreamingResponse` straight away, an upstream 500 would arrive as "200 OK" followed by garbage. Awaiting the first chunk first lets failures still become honest 4xx/5xx responses. After that, a failure can only end the stream with an `error` event. This is also why, in Week 3, retries/fallback are only allowed before the first byte.

**Disconnects and cost.** If the user closes the tab, nobody should keep paying for tokens. The server cancels/closes the response generator; our `finally: await upstream.aclose()` unwinds the `async with client.stream(...)` and closes the upstream connection, and the provider stops generating. `test_disconnect_closes_upstream` proves the close happens.

**asyncio detail.** Cancellation is delivered as `CancelledError` at the current `await`; `finally` blocks still run, which is what makes cleanup reliable. `aiter_lines()` yields lines incrementally and `anext(gen, None)` is the async counterpart of `next(it, default)`.

## Step 1.5 — Mock provider

**Why a fake backend.** Load and failure tests need *controllable* behaviour: exact latency, speed, failure rate, outages. Real providers are slow, flaky, rate-limited and cost money. The mock reproduces the wire format with knobs: latency ~ Normal(mean, std) via `random.gauss` (clamped at 0), tokens/sec pacing (`sleep(1/tps)` between chunks), failure types (500, 429 + `Retry-After`, hang-then-504, mid-stream reset, slow first token), and an *outage window* started with `POST /_control {"outage_seconds": 20}` (a monotonic-clock deadline; every request fails until it passes). This is what the Week 3 failover experiments will drive.

**In-process testing.** `httpx.ASGITransport(app=mock)` makes httpx call the mock ASGI app directly in memory. The gateway under test uses it as its HTTP transport, so gateway to provider to gateway is a real end-to-end path with no sockets or ports.

## Step 1.6 — Docker

**Layers and caching.** Each Dockerfile instruction is a cached layer; a layer is rebuilt only if its inputs changed. Copying `pyproject.toml` + `uv.lock` and installing dependencies *before* copying `src/` means editing code doesn't reinstall dependencies.

**Multi-stage.** Stage 1 has uv and builds the virtualenv; stage 2 copies only `/app` into a clean slim image, so build tools don't ship. It runs as a non-root user (a compromised process can't write system files). `--frozen` installs exactly what `uv.lock` pins.

**Compose.** One command starts the services on a private network where containers reach each other by service name (`http://mockprovider:9090`). The gateway reads provider structure from a mounted `config.yaml` and secrets from `.env`. The healthcheck calls `/healthz`, so `docker compose ps` shows `healthy` once the app answers.
## Step 2.1 — Router

**Filter, then rank.** Routing is two separate questions. *Which models may serve this?* (hard constraints: privacy, context window, health) and *which of those is preferable?* (a policy). Filters are yes/no and never negotiable; ranking is a preference. Keeping them apart means a bug in a policy can cost money, but cannot leak private data.

**Strategy pattern.** `Policy` is a `Protocol` with one method, `rank()`. The engine holds a dict from virtual model name to policy, so the learned router in Week 4 is one new class and one dict entry.

**Context window.** Prompt and reply share the window, so a model fits only if `prompt_tokens + output_cap <= context`. A 7,000-token prompt with a 1,000-token cap fits an 8,000 window; a cap of 1,001 doesn't.

**Cost estimate.** `cost = (prompt x input_price + output_cap x output_price) / 1,000,000`. Example: 500 prompt tokens, cap 1,024. gpt-oss-20b at $0.10/$0.50: (50 + 512)/10^6 = $0.00056. gemini-flash-lite at $0.30/$2.50: (150 + 2560)/10^6 = $0.00271, about 4.8x more. Output price dominates because the cap is larger than the prompt.

**Sorting by tuple.** Python compares tuples left to right, which expresses "first by this, then by that". Best: `(-tier, cost)` = highest tier, cheaper on a tie. Rules: `(too_weak, distance from wanted tier, cost)`. `False < True`, so strong-enough models come first; among the weak ones, the strongest leads.

**Why a list, not one answer.** The router returns every usable model in order. Step 3.3 walks down that list when a provider fails, without running the router again.

**Fail at startup.** A wrong `fixed_model` raises when the app boots, not when the first user calls.

**No async here.** Routing is pure computation over a handful of models (microseconds), so plain functions are right: `async` helps only when waiting on I/O. It also makes the tests simple: values in, list out.

## Step 2.2 — PostgreSQL ledger and API keys

**Migrations.** Alembic scripts are numbered changes to the schema, and the database remembers which have run. Everyone gets the same tables in the same order. In Compose a one-shot `migrate` container runs before the gateway starts.

**Hashing keys.** We store SHA-256 of the key, so a leaked database contains no usable keys. Passwords need slow hashes (bcrypt) because people choose guessable ones; our keys are 256 random bits, so guessing is hopeless and a fast hash is fine.

**Background writing.** The request puts a row into an `asyncio.Queue` (microseconds) and one task writes batches with `executemany`. The queue is bounded: if the database stalls, memory must not grow without limit.

**SQL injection.** Values always go through `$1` placeholders. Column names can't, so `group_by` picks from a fixed dictionary of trusted SQL.

## Step 2.3 — Budgets

**The race.** Two requests both read "spent $0.95 of $1.00", both decide $0.04 fits, both spend: $1.03. Reading and then writing is two steps, and another request can slip in between (*check-then-act*). Redis runs a Lua script to completion before anything else, so check and add become one indivisible step (*atomic*).

**Reserve, then settle.** The cost is known only afterwards, so we book the worst case first and correct it later, like a hotel's deposit on a card. Example: 100 prompt tokens, cap 1,000, prices $0.10/$0.50 per million. Reserve (110 x 0.10 + 1000 x 0.50)/10^6 = $0.000511. The reply uses 40 tokens: actual (100 x 0.10 + 40 x 0.50)/10^6 = $0.00003. Settle returns the rest.

**Why some requests are refused early.** With 100 requests in flight, all their worst cases are booked at once. In the live test, 300 requests against $0.0005 gave 6 successes and only $0.00003 spent. Refusing too many for a moment is the price of never overspending. Lower `max_tokens` means smaller reservations and more parallelism.

**Integers for money.** 0.1 + 0.2 is 0.30000000000000004 in floats. We count whole micro-dollars and round up.

## Step 2.4 — Rate limiting

**Token bucket.** A bucket holds up to C tokens and refills at r per second; a request takes one or must wait. Level after t seconds: `min(C, level + r*t)`. No timer is needed: store the level and the time, and compute the refill on the next access. It allows bursts up to C while the average stays at r.

**How long to wait.** `(cost - level) / r`. That number goes into `Retry-After`.

**Two buckets at once.** Requests and tokens per minute are checked in one script, charging both or neither. Tokens are charged at the worst case and the unused part is returned.

## Step 2.5 — Queue and backpressure

**Backpressure.** If work arrives faster than it can be done, a queue grows forever and every request gets slower until all time out. A bounded queue says "no" early with a 429, so the ones accepted are still served well.

**Little's law.** L = lambda x W: items in the system = arrival rate x time spent. Rearranged, wait = queue length / throughput. With 2 slots and 4 s per call, throughput is 0.5/s, so 10 waiting means about 20 s. The gate uses this for `Retry-After`.

**Weighted round robin.** Strict priority would starve `low`. Each turn every waiting class earns its weight (5/3/1), the one with the most credit goes, and pays the total (9). Over 9 turns: 5 high, 3 normal, 1 low, evenly mixed.

**Why no lock.** asyncio switches tasks only at `await`. Code between two awaits can't be interrupted, so `if free: free -= 1` is safe within one process. Across processes it isn't, which is why shared state lives in Redis.

**The tricky case.** A request may be cancelled in the same instant it's given a slot. It must pass the slot on, or the slot is lost forever. There's a test for exactly that.

## Step 2.6 — Health checks

**One pings, all know.** `SET health:lock NX PX` succeeds for one worker only, and the key expires by itself. The winner pings and stores the results; the others read them. Each keeps a copy in memory, so routing never waits for the network.

**What counts as healthy.** 429 means busy but alive. 401 means our key is wrong, as useless as being down.

## Step 2.7 — Admin API

**PATCH and null.** "Field missing" (leave it) and "field is null" (remove the limit) are different. Pydantic's `exclude_unset` keeps them apart. Unknown fields are refused, so a typo like `daily_budget` can't silently leave a key unlimited.

**Timing attacks.** `==` stops at the first wrong character, so response time hints at how much was right. `hmac.compare_digest` takes equally long either way.

## Cancellation (found while building this)

**Cleanup must survive cancellation.** When a client leaves, Starlette cancels the task group sending the response, and in a cancelled scope every further `await` is cancelled too, including those in `finally`. `anyio.CancelScope(shield=True)` protects the cleanup. And a generator that never started never runs its `finally` at all. So cleanup belongs around the response, not inside the generator.

## Step 3.1 — Timeouts and retries

**Three timeouts, three questions.** Connect: is anyone there? First token: is it working on my request? Total: is it worth waiting any longer? One big timeout can't tell a dead server from a long answer.

**Is it safe to repeat?** An operation is *idempotent* if doing it twice has the same effect as once. A chat completion changes nothing on the server, so a retry is safe, though it may cost tokens twice. After the first byte has gone to the client it isn't safe any more: a second answer would be glued onto half of the first.

**Exponential backoff.** Wait up to base x 2^n: 0.2, 0.4, 0.8 s... A server in trouble gets more and more air.

**Jitter.** If 1,000 requests fail at the same moment and all wait exactly 0.2 s, they return as one wave (*thundering herd*). We wait a random time between 0 and the limit, which spreads them out.

**Retry storms.** With 3 attempts each, a struggling provider gets up to 3x the traffic exactly when it can't cope. That's why retries need a partner that says stop: the breaker.

**asyncio.timeout.** It cancels the code inside and turns that into `TimeoutError`. In a generator it must not span a `yield`: the timer could fire while the *consumer* is running. So each read gets its own timeout with a shared deadline.

## Step 3.2 — Circuit breaker

**Three states.** Like a fuse. *Closed*: current flows. *Open*: calls are refused instantly, giving the provider rest and clients a fast answer. *Half-open*: after the cooldown one test call goes through; it decides between closed and another cooldown.

**One probe only.** If everyone rushed in after the cooldown, they could knock over a recovering server. A Lua script hands the probe to exactly one caller. The probe has a *lease*: if that worker crashes, the permission expires.

**When to trip.** Two rules. Failures in a row catch a sudden outage: at a 10% error rate, 5 in a row by chance is 0.1^5 = 1 in 100,000. The failure rate catches a provider that fails every other call and never five in a row.

**Why the first version was slow.** With 80 successes in the window, a 50% failure rate needs another 80 failures. The unit tests were green; only a live outage test showed it. Test against reality, not only against your own assumptions.

**Testing time.** The breaker tests use a fake clock: `advance(15)` instead of sleeping 15 s. Fast, and never flaky.

## Step 3.3 — Fallback

**Degrade, don't fail.** A slightly weaker answer beats an error. The router already returned a ranked list, so falling back means taking the next entry: privacy, context and permissions were filtered beforehand, and no fallback can break them.

**Release what you hold.** Between attempts the queue slot goes back, or waiting requests would block working ones. The budget reservation is kept and resized, so no other request can grab the money in between.

**Seen live.** Mock as first choice, LM Studio as backup, 8 s outage under load: 263 of 263 requests succeeded, 6 failed attempts stayed invisible to clients.

## Step 3.4 — Concurrency hardening

**One thread, many streams.** asyncio runs everything on one CPU core. 1,000 streams that mostly wait are no problem; what counts is the work per token. One worker relays about 5,000 to 6,000 chunks per second, so about 0.2 ms each. At 20 tokens per second per stream that gives 5,000 / 20 = 250 streams per worker.

**Measure, then change.** I expected JSON parsing to be the bottleneck. The profiler said otherwise: 44% of the CPU went into a connection pool that loops over all open connections for every request. With n streams, n requests each cost n steps: O(n²). That's invisible with 10 streams and deadly with 1,000.

**Four problems, one behind the other.** Success rate at 1,000 streams on one worker: 10% at first. Removing one bottleneck reveals the next:

| Problem | Symptom | Fix |
|---|---|---|
| O(n²) connection pool | CPU full at 150 streams | aiohttp's pool |
| own slowness looked like provider timeouts | healthy providers paused | don't report timeouts while overloaded |
| unfair Postgres pool | some callers wait 20 s | cache keys, share the query |
| unfair Redis pool | some callers fail after 5 s | semaphore, first come first served |

**Metastable failure.** Slow leads to timeouts, timeouts to retries, retries to more load, more load to slower. The system stays down even when the original burst is over. The cure is to cut the loop: don't retry on a false alarm, and refuse work you can't do.

**Fairness.** "Wake a waiter when something is free" isn't enough: between waking and running, a newcomer can take it. The average looks fine, but some wait forever. You only see it in the p99, never in the average.

**Good queue, bad queue.** A burst makes a queue that drains; overload makes one that stays. The *maximum* delay can't tell them apart, the *minimum* over a while can: if even the best moment was late, it's overload. This idea is called CoDel and comes from network routers.

**Finding blocking calls.** asyncio's debug mode logs every callback that runs longer than a limit. I planted a `time.sleep(0.05)` first, to prove that the detector works, and it was found (57 ms). The gateway's own longest was 38 ms, in debug mode, which is several times slower than normal.

**Finding leaks.** 150 streams, half of them cut off by the client. Afterwards the number of tasks, used slots and busy connections must be back where it was. After the 1,000-stream runs: 20 tasks on 4 workers, exactly the idle value.

**Results** (20 tokens/s per stream, 42 chunks each; raw data in `bench/results/`):

| Workers | Streams | ok | p50 first token | p95 first token | CPU cores |
|---|---|---|---|---|---|
| no gateway | 50 | 100% | 102.5 ms | 116 ms | |
| 1 | 50 | 100% | 105.5 ms | 122 ms | 0.32 |
| 1 | 250 | 100% | 117 ms | 160 ms | 0.88 |
| 1 | 1,000 | 92% | 4.7 s | 5.3 s | 1.03 |
| 2 | 1,000 | 100% | 1.8 s | 2.1 s | 1.92 |
| 4 | 1,000 | 100% | 0.33 s | 0.56 s | 3.49 |

The gateway adds about 3 ms. Workers scale almost linearly, because each is a process with its own core and its own event loop. The load generator, mocks and databases ran on the same machine, so read these as a comparison and not as absolute limits.

**Processes don't share memory.** Budgets, rate limits and the breaker live in Redis and hold across workers. The queue slots don't: `max_concurrency: 8` with 4 workers allows 32 calls.

## Step 3.5 — Metrics, traces, dashboards

**Three questions, three tools.** *Metrics*: how is the system doing (numbers over time, cheap). *Traces*: where did this one request spend its time. *Ledger*: what exactly happened and what did it cost.

**Counter, gauge, histogram.** A counter only goes up (requests); you look at its speed. A gauge goes up and down (queue length). A histogram counts how many values fell into each bucket.

**Percentiles.** p95 = 123 ms means 95% were faster. Averages hide pain: 99 requests at 100 ms and one at 10 s average to 199 ms, which describes nobody. Percentiles can't be averaged between workers, but bucket counts can be added, and that's why Prometheus stores buckets.

**Buckets limit the precision.** Grafana first showed 236 ms where the load generator measured 123. Both values were in the bucket from 100 to 250 ms, and Prometheus guesses within a bucket. Finer buckets: 123 ms.

**The missing first value.** Rates are computed from changes. A series that appears with the value 100 has no change, so 100 simultaneous failures showed as zero. Now all expected series start at 0.

**Cardinality.** 5 providers x 10 models x 4 statuses = 200 series: fine. With a request id as a label it would be one series per request, until Prometheus runs out of memory.

**Pull, not push.** Prometheus fetches `/metrics` every 5 s. If the gateway is dead, the scrape fails, and that is information too. With several workers any of them may answer, so each writes its numbers to a shared folder and whoever is asked adds them up.

**Spans.** A trace is a tree of time intervals. The root must last until the last streamed byte, not until the handler returns, or every stream would look like 100 ms. A `traceparent` header joins our trace to the caller's.

**Why a Collector.** The gateway sends traces to one place and forgets them. Where they go (Jaeger today) is the Collector's configuration.

## Step 3.6 — Claude Code pass-through

**Transparent means bytes.** Parsing JSON and writing it again changes it: spaces, number formats, unknown fields. So the original bytes are sent, and a *copy* is parsed for the metrics. The same for the stream: bytes pass through, and a reader on the side picks out the usage.

**Open lists.** New Claude Code versions send new headers. An allowlist would break them, so everything is forwarded except hop-by-hop headers. Those (`Connection`, `Transfer-Encoding`, `Host`) describe one network hop, not the message.

**Two identities.** `Authorization` says who you are at Anthropic, `X-InferMesh-Key` who you are here. Each goes only where it belongs.

**Pings matter.** During long thinking, ping events are the only bytes. Buffering them would make the stream look dead, and the client would hang up.

**A broken stream must look broken.** If Anthropic's connection dies halfway, ours closes too. Ending it politely would make half an answer look complete.

## Step 3.7 — Failure scenarios

100 parallel streams; mock-a (cheaper, gets everything) fails from second 10 on, mock-b is the backup:

| Scenario | ok | p95 first token, before / during |
|---|---|---|
| 500 errors for 20 s | 100% of 2,667 | 124 / 121 ms |
| hangs without a token | 100% of 2,567 | 122 ms / 2.1 s |
| 429 for 20 s | 100% of 2,644 | 121 / 181 ms |
| down 2 s of every 4 s | 100% of 2,561 | 125 / 125 ms |
| every stream cut in the middle | 92.8% of 2,739 | 122 / 122 ms |

**Why "hangs" is the worst kind of down.** An error is known at once; silence only after the 2 s limit. The 100 requests that were under way all waited that long, then the breaker opened and the rest didn't notice.

**Why the last one can't reach 100%.** The tokens are already on the caller's screen, and a second model would continue with a different text. The breaker limits the damage. It could do better: a test request counts as good at its first token, so the circuit closed once too early (at 27 s) and 46 more streams broke.

**Why test like this.** All unit tests were green before. The load and chaos runs then found every problem in the table of Step 3.4, and that traffic returned too slowly after an outage. None of them is visible in the code of a single function.

# Week 4

## Step 4.1 — Evaluation dataset

**What we want to learn.** For every prompt: is the cheap model good enough? To learn that from examples, we need prompts where we can check the answer. This step builds the exam; Step 4.2 lets both models sit it.

**Why automatic scoring.** 500 questions x 2 models = 1,000 answers. Reading them takes days, and judgement drifts. A number or a letter is right or wrong, the same way every time. Only summaries need a judge.

**Mixed difficulty is the point.** If the cheap model gets everything right, the router learns "always cheap"; if nothing, "always strong". Only questions in between teach anything. That's why there are 1-step and 6-step problems, 4 and 10 options, famous and obscure facts.

**Stratified sampling.** Picked at random, 100 MMLU questions would mostly be about law, its largest subject. Taking one from each subject in turn covers them all. The split is also done inside each source, so train, val and test have the same mix.

**Three splits, three jobs.** *Train*: fit the weights. *Val*: choose settings such as the threshold. *Test*: the final number. If you tune on the test set, you pick what happens to fit its accidents, and the number is too good. It's like practising with the real exam paper.

**Leakage.** The same question in train and test rewards memory, not understanding. Exact comparison isn't enough, because copies differ in small ways. So texts are compared by *shingles*, all sequences of 8 words: shared shingles / shingles of the shorter text > 20% means "the same".

**A quieter leak: shortcuts.** If every exam question ends with "Answer with a letter", the router can learn that line. It would score well here and be useless on real prompts. Always ask: what could a lazy model use instead of what I want it to learn?

**How sure is a test result?** The standard error of an accuracy p measured on n items is sqrt(p(1-p)/n). With p = 0.8 and n = 125: sqrt(0.16/125) = 3.6%, so 95% of the time within about 2 x 3.6 = 7 points. Two routers 3 points apart can't be told apart by looking at two such numbers. Comparing them question by question on the same items is more precise, because the luck of the draw cancels out.

**Guessing.** With 4 options, a model that knows nothing still gets 25%; with 10 options, 10%. That's one reason for MMLU-Pro.

**Look at the data.** All filters and tests were green while "What is Peter's occupation?" was in the set. Reading 20 random samples takes two minutes and finds what no test looks for.

## Extra — Sonnet or Haiku for Claude Code

**Why not decide for each message?** Claude Code sends the whole conversation every time, here about 40,000 tokens even for "say hi". What was sent before comes from the cache at a tenth of the price or less. The cache belongs to one model, so a model that changes back and forth keeps paying the full price for everything.

**Up, never down.** One switch costs one full read of the context. With escalation only, that happens at most once per conversation. It also matches what the models can read: Sonnet 5.5 understands Haiku 5.5's thinking blocks, Haiku drops Sonnet's.

**Sticky without a memory.** The obvious way is to store "session X is on Sonnet" in Redis. But the request already contains its history, so a function that asks "was there *ever* a hard question?" gives the same answer from then on. Such a function is called *monotone*: more history can turn no into yes, never yes into no. A pure function needs no storage, no expiry and no coordination between workers.

**Feedback beats prediction.** Keywords guess before the work starts. Three failed tool calls for one question are evidence from the work itself. A cheap start is only safe if there is a way up.

**Fail open.** The option may save money but must never break a session. If a rewritten request is refused, the original goes out and the user notices nothing.

**Reading only the user's words.** Claude Code adds its own notes as `<system-reminder>` blocks. A CLAUDE.md that says "design" would otherwise send every conversation to Sonnet.

**Test** (real Claude Code sessions, list prices; results checked by tests that the models didn't see):

| Task | Sonnet only | With `auto` | Model chosen |
|---|---|---|---|
| rename a function in 3 files | passed, $0.176 | passed, $0.011 | Haiku |
| duration parser with tests | passed, $0.108 | passed, $0.008 | Haiku |
| cache with expiry, with tests | passed, $0.125 | passed, $0.010 | Haiku |
| find a lost-jobs bug | passed, $0.114 | passed, $0.109 | Sonnet |
| total | $0.52 | $0.14 | |

A fifth session started on Haiku, moved to Sonnet at "investigate" and still knew its first question.

**What this doesn't show.** Four small tasks, one run each, in empty projects. It proves that the mechanism works, not that Haiku is good enough for long work in a big project. On a Claude plan the saving is usage limits, not dollars. Haiku also took more steps for the rename (6 requests instead of 4): cheap per token isn't the same as cheap per task, so always compare whole tasks.

## Step 4.2 — Labels

**A label is the answer the router should have given.** Each question went to all three models; the cheapest one that was right is the label. Of 500: Qwen is enough for 355, Haiku needed for 80, Sonnet for 33, and for 32 nobody was right. So in seven of ten cases the free model would do. That's the money a router can save.

**Keep raw data, compute the rest.** Answers are stored exactly as they came. When the scoring turned out to be too strict ("Roman Catholic" without "Church"), new labels took a second and no model call.

**Programs that can be killed.** The collection ran for a long time. Each answer is one line, written at once, and at the start the program reads what is there and asks only for the rest. This pattern (an append-only log plus "skip what's done") makes any long job restartable.

**A race condition, live.** "Open the file at the end, then write" is two steps. Two models finishing together both saw the same end, and one line overwrote the other. An `asyncio.Lock` makes the two steps one. The test that found it failed only one time in four: never shrug off a flaky test.

**Check your judge.** Gemini passed 119 of 120 summaries. A thermometer that always shows 37 degrees measures nothing. You only notice by comparing it with a second one.

## Step 4.3 — Training the router

**From text to numbers.** A model needs numbers. Some are made by hand: length, share of digits, capital letters, a question mark, the keywords of the old rules. The rest are words and word pairs, weighted by *TF-IDF*: how often a word is in this text, times log(all texts / texts with this word). "The" is everywhere and gets almost nothing; "theorem" is rare and tells a lot.

**Logistic regression.** Multiply each number by a weight and add up: z = b + w1 x1 + w2 x2 + ... Then squeeze z into a probability: p = 1 / (1 + e^-z). z = 0 gives 50%, z = 2 gives 88%, z = -2 gives 12%. Learning means finding good weights.

**Log loss measures surprise.** For one example: -log(the probability given to what really happened). Saying 90% and being right costs 0.11; saying 90% and being wrong costs 2.3. Being confidently wrong is the worst, so the model learns honest probabilities.

**Gradient descent.** The slope of the loss has a short formula: the mean of (p - y) x. "Prediction minus truth, times the input." Go a small step downhill, and repeat. The step size 1/L, with L the strongest curvature, is the largest that can't overshoot. Ours ends at the same loss as scikit-learn: 0.457638.

**Regularisation (L2).** With 275 examples and hundreds of words, the model could learn each question by heart. So the loss gets a penalty for large weights: L2/2 x (sum of w squared). Only words that help again and again can afford a weight.

**Cross-validation.** How strong should the penalty be? Split the training set into 5 parts, train on 4, predict the fifth, and rotate. Every example gets a prediction from a model that never saw it. Best: 0.1, with a loss of 0.367, against 0.406 for always saying the average.

**AUC.** Take one question that Qwen can handle and one that it can't: how often does the first get the higher probability? 0.5 is a coin toss, 1.0 perfect. We reach 0.69 for Qwen and 0.74 for Haiku. That's modest: how hard a question is, is only partly visible in its text.

**The threshold is a price, not a truth.** The model says "90% that Haiku is enough". Is that enough? It depends on what a wrong answer costs. Here: lose at most 2 points. That gives 0.92, so the router takes the cheap model only when it's quite sure. With a weak predictor, being careful is the right strategy.

**The surprise.** "hi" goes to the top tier. The training set has no small talk, so the model falls back to the average (70% for Qwen), which is below 92%. A learned system knows only its training data. Here the mistake goes to the safe side.

## Step 4.4 — Experiments

**Replay instead of asking again.** All answers are known, so "what if the router had chosen X" is a table lookup. A hundred thresholds cost nothing.

**Bootstrap.** How sure is "the same score as Sonnet"? Draw 125 questions from the 125 with replacement, compute the difference, and do that 10,000 times. The middle 95% of the results is the interval: -4.8 to +4.8 points. No formula needed, and comparing both policies on the same questions removes the luck of the draw.

**Always test the dumbest rival.** "Always Haiku" reaches 84.8% for $0.21. Without that row the learned router would look like a triumph. With it, it's a careful choice whose advantage over Haiku isn't proven.

**Pareto curve.** Each threshold is a point (cost, quality). A setting is *dominated* if another one is both cheaper and better. What isn't dominated is the curve of sensible choices, and you choose on it by taste.

**Little's law.** Streams in the system = streams per second x seconds per stream. 1,000 streams of 2.1 s would need about 470 per second, and this PC managed about 400. With 2,000 streams it's still 400, so each one must take longer. The time goes into waiting for the first token.

**Strange numbers are gifts.** Two results looked wrong. The gateway made Qwen *faster*: the test was unfair. And 119 requests ended as "other": that was a real bug. Writing both down without asking would have been easy.

**The keep-alive race.** Connections are kept open because opening one is slow. But the other side closes idle ones, and its goodbye needs time to arrive. A request sent in that gap is lost, through nobody's fault. Every HTTP client with a connection pool has this problem. The cure is one immediate second try, but only if not a single byte of the answer has arrived.

**p50, p95.** The median is what's typical; p95 is what one in twenty has to bear. Qwen's mean is 7.5 s, its p95 64 s: a few endless answers hide behind a harmless average.

## Step 4.5 — CI and deployment

**CI (continuous integration)** runs all checks on a clean machine for every push. "Works on my PC" often means "works with something I forgot I installed".

**CD (continuous delivery)**: a tag such as `v1.0.0` builds the image and publishes it. The server only downloads it, so what runs there is exactly what was tested.

**Pipes hide failures.** `pytest | tee log` reports the result of `tee`, which is always fine. `pipefail` makes the whole line fail if any part does.

**A reverse proxy** is the one door to the internet. Caddy gets the HTTPS certificate, renews it, and forwards only two paths. For streaming, `flush_interval -1` matters: a proxy likes to collect data into larger packets, which would turn the stream into one block.

**Least privilege.** The container runs as a normal user, its disk is read-only, and it has no special rights. Somebody who breaks in finds little to work with.

**A backup you never restored is a hope.** So the test restored one into an empty database.
