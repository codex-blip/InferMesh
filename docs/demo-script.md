# Demo video: script (2 minutes)

Record with Win+Shift+R or OBS. Before recording:

- `make up`, LM Studio running with Qwen loaded, Grafana open at http://localhost:3000 (Overview, Cost, Claude Code).
- A throwaway API key in `$env:KEY`. Don't show `.env` or any key; revoke the key afterwards.
- Terminal font 18 or larger, notifications off.

| Time | Screen | Say |
|---|---|---|
| 0:00 | README, diagram | "InferMesh is a gateway for language models. Apps talk to one address; it picks the model, watches the budget, and takes over when a provider fails." |
| 0:15 | Terminal, command 1 | "I ask for the model `auto`. The answer streams in, and the headers show which model was chosen, why, and what it cost." |
| 0:35 | Chart in `docs/benchmarks.md`, E8 | "The router learned from 500 questions that I gave to three models. On 125 new ones it scores the same as always using Claude Sonnet, for a fifth of the price. The margin is about five points either way." |
| 0:55 | Terminal, command 2, then Grafana (stack = bench) | "Now a failure. 100 parallel streams, and I break the main provider. The second one takes over, and every request is still answered." |
| 1:25 | Grafana, Cost | "Every request is recorded: who, which model, how much. Budgets hold even with 2,000 requests at once." |
| 1:40 | A terminal with Claude Code, then the Claude Code dashboard | "Claude Code runs through it too. Easy work goes to Haiku, hard work to Sonnet." |
| 1:55 | README, results | "Python, FastAPI, Redis, Postgres. Code and numbers are in the repository." |

```powershell
# 1: a routed answer with its headers
curl.exe -N -i http://localhost:8080/v1/chat/completions -H "Authorization: Bearer $env:KEY" -H "Content-Type: application/json" -d '{\"model\":\"auto\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Why is the sky blue? One sentence.\"}]}'

# 2: a failure under load, about 1 minute (the commands behind `make chaos S=outage`)
$env:MOCK_WORKERS = 1; $env:WORKERS = 2
docker compose -f deploy/docker-compose.bench.yml up -d --build --wait gateway mock-a mock-b
docker compose -f deploy/docker-compose.bench.yml run --rm --build -T tools python -m bench.scripts.chaos outage
```

Start command 2 before recording that part and cut the waiting. Clean up with
`docker compose -f deploy/docker-compose.bench.yml --profile tools down`.
