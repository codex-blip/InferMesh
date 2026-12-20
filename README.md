# InferMesh

One OpenAI-compatible address in front of several language models. InferMesh picks a model for each
request, streams the answer, keeps every API key within its budget, and switches to another provider
when one fails.

**Why?** Most questions don't need the most expensive model. Of 500 test questions, a small model on
the PC's own graphics card handled 71%. The hard part is knowing which ones, so InferMesh contains a
small router that has learned it.

## Results

![Score against cost: the learned router matches Claude Sonnet's score for a fifth of its price](docs/images/pareto.png)

The router learned from questions answered by Qwen 3.5 4B (local), Claude Haiku 5.5 and Claude
Sonnet 5.5. On 125 questions that it never saw in training:

| | Good answers | USD per 1,000 questions | Sent to Qwen / Haiku / Sonnet |
|---|---|---|---|
| always Sonnet | 86.4% | 2.47 | 0 / 0 / 125 |
| **learned router** | **86.4%** (± 5 points) | **0.52** (79% less) | 12 / 69 / 44 |
| always Haiku | 84.8% | 0.21 | 0 / 125 / 0 |
| keyword rules | 70.4% | 0.09 | 112 / 12 / 1 |
| always Qwen | 67.2% | 0.00 | 125 / 0 / 0 |

Costs are list prices. "Always Haiku" is cheaper still, and 125 questions can't show which of the two is
better.

| The gateway itself | |
|---|---|
| Provider fails under load | 100% of requests answered in 4 of 5 failure types |
| Parallel streams on one PC, 4 workers | 1,000, with the first token within 0.4 s for 95% |
| Budgets with 2,000 parallel requests | never exceeded |
| Delay added by the gateway | 3 to 17 ms |

All numbers, limits and how to repeat them: [docs/benchmarks.md](docs/benchmarks.md).

## How it works

```mermaid
flowchart LR
    app[Apps<br/>OpenAI API] --> auth
    cc[Claude Code] --> pass[Pass-through<br/>Haiku or Sonnet] --> anthropic[Anthropic]
    subgraph InferMesh
        auth[API key] --> router[Router<br/>learned or rules] --> limits[Rate limits<br/>and budget] --> queue[Priority<br/>queue] --> try[Retry, circuit breaker,<br/>fallback]
        pass
    end
    try --> groq[Groq]
    try --> gemini[Gemini]
    try --> local[LM Studio, Ollama<br/>private]
    limits <--> redis[(Redis)]
    try -- tokens, cost --> pg[(Postgres)]
    InferMesh -. metrics, traces .-> graf[Grafana, Jaeger]
```

1. **Route:** remove models that don't fit (private data, context too long, not allowed for this key), then order the rest.
2. **Admit:** check the key's limits and reserve the highest possible cost, so parallel requests can't overspend.
3. **Queue:** each provider gets only as many calls as it can take; high priority goes first.
4. **Call:** retry brief errors, pause a provider that keeps failing, and move on to the next model.
5. **Settle:** record the real cost and give back the rest of the reservation.

More: [decisions and their reasons](docs/decisions.md), [concepts explained](docs/learning-notes.md),
[demo script](docs/demo-script.md).

## Quickstart

```bash
cp config.example.yaml config.yaml
cp .env.example .env     # add provider keys; set INFERMESH_ADMIN_TOKEN to your own secret
make up                  # gateway :8080, Postgres, Redis, mock provider, monitoring; runs migrations
make seed                # creates a demo API key with a $1 daily budget and prints it
```

```python
from openai import OpenAI

c = OpenAI(base_url="http://localhost:8080/v1", api_key="im_live_...")
for ch in c.chat.completions.create(
    model="auto", stream=True, messages=[{"role": "user", "content": "Hi"}]
):
    print(ch.choices[0].delta.content or "", end="")
```

Without `make` (Windows), run the commands from the `Makefile` directly.

## Models

Models are `provider/model-id` (or a bare id), or a virtual model that lets the router choose:

| Model | Picks |
|---|---|
| `auto` | `routing.default_policy`: `learned` in the example configuration; `rules` goes by keywords and length |
| `auto-cheap` | lowest estimated cost |
| `auto-best` | highest tier |
| `auto-private` | only models marked `private: true` |

| Request header | Effect |
|---|---|
| `X-InferMesh-Private: true` | forbid non-private models |
| `X-InferMesh-Priority: low` | lower this request's queue priority |

Response headers say what happened: `X-InferMesh-Model`, `-Route-Reason`, `-Cost-USD`, `-Request-Id`,
`-Attempts`, and `-Fallback-From` if the first choice failed.

`learned` estimates for each tier how likely it is to be good enough, and takes the cheapest one that
reaches 92%. It was trained on exam questions with Qwen 4B as tier 1, Claude Haiku as tier 2 and Claude
Sonnet as tier 3. With other models or everyday chat, treat it as a careful guess: when unsure, it picks
the stronger model. Retrain it with `make answers labels train`.

## Admin API

Send `Authorization: Bearer $INFERMESH_ADMIN_TOKEN`.

| | |
|---|---|
| `POST /admin/keys` | create: `name`, `priority`, `daily_budget_usd`, `monthly_budget_usd`, `rpm_limit`, `tpm_limit`, `allowed_models` |
| `GET /admin/keys` | list, with current spending |
| `PATCH /admin/keys/{id}` | change fields; `null` removes a limit |
| `DELETE /admin/keys/{id}` | revoke; other workers notice within 5 s |
| `GET /admin/usage?group_by=model&from=2026-12-01` | group by `key`, `model`, `provider`, `policy`, `status`, `session` or `day` |

## Monitoring

| | |
|---|---|
| http://localhost:3000 | Grafana: Overview, Cost, Providers, Queue, Claude Code |
| http://localhost:16686 | Jaeger: one trace per request |
| http://localhost:9091 | Prometheus |
| http://localhost:8080/metrics | raw metrics; contains key names and costs, so keep it private |

The dashboards are generated: edit `deploy/grafana/build_dashboards.py`, then `make dashboards`.
Prompts, answers and credentials never appear in logs, metrics or traces.
`WORKERS=4 make up` starts several gateway processes. Plan one per 250 parallel streams.

## Claude Code through the gateway

Requests go to Anthropic unchanged, with your own login; your plan's limits and billing still apply.
Create a key (`POST /admin/keys` or `python -m infermesh.cli create-key --name claude-code`), then:

```powershell
$env:ANTHROPIC_BASE_URL = "http://localhost:8080"
$env:ANTHROPIC_CUSTOM_HEADERS = "X-InferMesh-Key: im_live_..."
claude
```

To let easy conversations use Haiku instead of Sonnet, ask for it in a second header line
(`` `n `` is PowerShell's line break) and start with Sonnet:

```powershell
$env:ANTHROPIC_CUSTOM_HEADERS = "X-InferMesh-Key: im_live_...`nX-InferMesh-Route: auto"
claude --model sonnet
```

A conversation starts on Haiku and moves up to Sonnet for good when you ask for something hard
("debug", "design", "refactor", very long requests) or when tools keep failing. Other models, such as
`/model opus`, are left alone. Claude Code doesn't know about the switch: it still shows Sonnet and
Sonnet's prices. The Claude Code dashboard shows the model that really answered.

This affects only that terminal. If the gateway is down, Claude Code started there can't work; open a
new terminal to go back to the direct connection.

## Why a request was refused

| Status, `error.code` | Meaning |
|---|---|
| 429 `budget_exceeded` | its worst-case cost doesn't fit the remaining budget |
| 429 `rate_limit_exceeded` | the key's requests or tokens per minute |
| 429 `queue_full`, `queue_timeout` | the provider is overloaded |
| 429 `provider_rate_limited` | the provider's free-tier limit; `auto` avoids it |
| 403 `model_not_allowed`, 400 `privacy_violation` | the key or the privacy flag forbids the model |
| 503 `circuit_open` | the provider keeps failing and is paused; `auto` uses others |
| 503 `gateway_overloaded` | this gateway process is out of CPU; add workers |
| 502, 504 | the provider failed or timed out, after retries |
| 503 `service_unavailable` | Redis or Postgres is down |

## Put it on a server

For a small Linux server with Docker and a domain name that points to it:

1. Copy `deploy/docker-compose.prod.yml` and `deploy/Caddyfile` into a folder `deploy`, and
   `config.yaml` and `.env` next to that folder.
2. Add to `.env`: `DOMAIN`, `POSTGRES_PASSWORD` (letters and digits), `INFERMESH_IMAGE` (the published
   image, or leave it out and run `docker build -t infermesh .`).
3. In `deploy`: `docker compose --env-file ../.env -f docker-compose.prod.yml up -d`

Caddy gets the HTTPS certificate by itself. Only `/v1/*` and `/healthz` are public; for `/admin`, use
`ssh -L 8080:localhost:8080 user@server`. The database is dumped once a day; copy the dumps elsewhere.

Every push to GitHub runs all checks (`.github/workflows/ci.yml`); a tag such as `v1.0.0` publishes the
image to `ghcr.io`.

## Develop

```bash
make test lint typecheck   # integration tests start Postgres and Redis in Docker
make test-unit             # no Docker needed
```

### Load and failure tests

They use a separate stack (port 8081, mock providers only, throwaway database), so your keys and
ledger are safe. Choose stack = bench in Grafana to watch. Results land in `bench/results/`.

```bash
make chaos                 # break a provider under load, 5 scenarios, about 5 minutes
make chaos S="outage slow" # some of them
make bench                 # 1,000 streams against 1, 2 and 4 workers
make concurrency budget    # 50 to 2,000 streams; many requests against a tiny budget
make bench-down
```

To run without Postgres and Redis, set `auth.enabled: false` and use `make mock` and `make dev`.
The mock provider can be reconfigured live, e.g. a 20 s outage:
`curl -X POST localhost:9090/_control -d '{"outage_seconds": 20}'`

## License

[MIT](LICENSE). The test questions come from public datasets with their own licences, listed in
[bench/datasets/README.md](bench/datasets/README.md).
