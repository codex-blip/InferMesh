# Benchmarks

Measured on 2026-12-19 on one Windows 11 PC, with everything in Docker on that same PC. Raw numbers: [`bench/results/`](../bench/results). Costs are list prices; no money was spent (local model, free tiers, a Claude plan).

| | Question | Answer |
|---|---|---|
| E1 | Does the learned router save money without losing quality? | Same score as always using Sonnet (86.4%), 79% cheaper |
| E2 | How many parallel streams can it take? | 500 without any delay, 1,000 with a little, 2,000 slowly; none failed |
| E3 | Do more workers help? | Yes, almost in proportion; plan one worker per 250 streams |
| E4 | What if a provider breaks? | 100% of requests still answered in 4 of 5 failure types |
| E5 | Can parallel requests overspend a budget? | No, $0 in all runs |
| E6 | Which model is the best value? | Haiku for little money; Gemini Flash-Lite as good as Sonnet for 28% of the price |
| E7 | How much delay does the gateway add? | 3 ms with the mock, 17 ms with a local model |
| E8 | How strict should the router be? | Below a threshold of about 0.88 quality drops; above it mostly the cost grows |
| E9 | Does Claude Code work through it? | 67 of 67 requests fine, about 2 ms added |

## E1: Routing policies (125 test questions)

The models are a ladder: Qwen 3.5 4B (on the PC's own GPU), Claude Haiku 5.5, Claude Sonnet 5.5. All three answered all questions beforehand, so each policy could be replayed exactly. The router never saw these questions in training, and the test was run once.

| Policy | Good answers | Compared with Sonnet (95% interval) | USD per 1,000 | Mean time | p95 time | Qwen / Haiku / Sonnet |
|---|---|---|---|---|---|---|
| always Sonnet | 86.4% | | 2.47 | 3.1 s | 5.8 s | 0 / 0 / 125 |
| always Haiku | 84.8% | -1.6 points (-7.2 to +4.0) | 0.21 | 2.6 s | 5.5 s | 0 / 125 / 0 |
| always Qwen | 67.2% | -19.2 (-27.2 to -11.2) | 0.00 | 7.5 s | 64 s | 125 / 0 / 0 |
| `rules` | 70.4% | -16.0 (-24.0 to -8.0) | 0.09 | 5.6 s | 19 s | 112 / 12 / 1 |
| **`learned`** | **86.4%** | **0.0 (-4.8 to +4.8)** | **0.52** | 2.7 s | 5.8 s | 12 / 69 / 44 |
| perfect router | 92.0% | +5.6 (+1.6 to +9.6) | 0.19 | 4.5 s | 13 s | 94 / 24 / 7 |

**Takeaway:** the learned router saves 79% at the same score, and clearly beats the hand-written rules.

**Read this before quoting it:**

- **"Always Haiku" is a strong rival.** It costs less than half of the learned router, and 125 questions can't show that it's worse. The learned router is the safer choice, not a proven better one.
- **The interval is wide.** The true difference to Sonnet could be 5 points either way.
- **Summaries say little.** Their judge (Gemini) passed 119 of 120. Without them: learned 85.2%, Sonnet 85.2%, 74% cheaper.
- **Exam questions aren't chat.** On other text the router is careful rather than clever: it sends a plain "hi" and even "3 apples plus 4" to the strongest tier. The cheap local model gets only 1 question in 10, although it could handle 7 in 10.
- "Perfect router" knows the results in advance. It shows how much room is left, and nobody can reach it.

## E2: Load (mock provider, 4 workers)

![Throughput grows evenly up to 1,000 streams, then stays at about 400 per second while the wait grows](images/concurrency.png)

| Parallel streams | Streams per s | First token p50 / p95 / p99 | Failed |
|---|---|---|---|
| 50 | 22 | 104 / 122 / 130 ms | 0 |
| 100 | 42 | 103 / 121 / 128 ms | 0 |
| 250 | 105 | 105 / 122 / 129 ms | 0 |
| 500 | 210 | 108 / 126 / 136 ms | 0 |
| 1,000 | 403 | 149 / 388 / 462 ms | 0 |
| 2,000 | 413 | 2,261 / 2,654 / 2,768 ms | 0 |

The mock itself needs 100 ms for its first token and about 2 s per answer.

**Takeaway:** about 400 streams per second is the limit of this setup. Twice the load then gives no more throughput, only a longer wait. The load generator, mocks, databases and gateway share one CPU, so a real server could do better. The time spent in the queue was not recorded separately.

## E3: Workers (1,000 streams)

| Workers | Streams | Answered | Streams per s | First token p95 | CPU cores used |
|---|---|---|---|---|---|
| 1 | 250 | 100% | 111 | 160 ms | 0.88 |
| 1 | 1,000 | 92% (rest: "overloaded", at once) | 146 | 5.3 s | 1.03 |
| 2 | 1,000 | 100% | 265 | 2.1 s | 1.92 |
| 4 | 1,000 | 100% | 401 | 0.56 s | 3.49 |

**Takeaway:** a Python process uses one core at most. A single worker is full soon after 250 streams; more workers help almost in proportion.

## E4: A provider breaks under load (100 streams)

![Five failure scenarios: the second provider takes over each time](images/failover.png)

| Failure | Answered | First token p95 before / during | Provider paused after |
|---|---|---|---|
| errors for 20 s | 100% of 2,667 | 124 / 121 ms | 0.3 s |
| hangs, no token | 100% of 2,567 | 122 ms / 2.1 s | 2.2 s |
| "too many requests" | 100% of 2,644 | 121 / 181 ms | never: busy isn't broken |
| down 2 s of every 4 s | 100% of 2,561 | 125 / 125 ms | 0.2 s |
| cut in the middle of an answer | 92.8% of 2,739 | 122 / 122 ms | 2.4 s |

**Takeaway:** callers don't notice a failing provider, except when an answer already on their screen is cut off. Only the mock was broken on purpose, no real provider.

## E5: Budgets

Far more parallel requests than the budget can pay for:

| Parallel requests | Budget | Answered | Refused | Spent | Overspent |
|---|---|---|---|---|---|
| 500 | $0.0005 | 83 | 417 | $0.000415 | **$0** |
| 1,000 | $0.0010 | 166 | 834 | $0.000830 | **$0** |
| 2,000 | $0.0010 | 166 | 1,834 | $0.000830 | **$0** |

**Takeaway:** each request reserves its highest possible cost first, so the limit holds. The price: 17% of the budget stayed unused here, because real answers were cheaper than reserved and the others had been refused by then.

An earlier run found a bug. After a quiet spell, a burst could hit connections that the provider was just closing, and the gateway paused a healthy provider. Now such a request is sent again at once. In a test aimed at that moment, 195 of 300 requests were affected and all were answered.

## E6: Models compared

Quality and cost on the 240 questions that all four answered (no summaries, mostly training questions):

| Model | Right answers | USD per 1,000 | Mean answer |
|---|---|---|---|
| Qwen 3.5 4B | 64.6% | 0 at home, 0.035 hosted | 419 tokens |
| Claude Haiku 5.5 | 81.7% | 0.16 | 284 tokens |
| Claude Sonnet 5.5 | 87.9% | 1.89 | 158 tokens |
| Gemini 3.5 Flash-Lite | 88.7% | 0.52 | 197 tokens |

**Takeaway:** Haiku is the best value, Qwen is the choice for private data. Gemini Flash-Lite matches Sonnet on these questions at 28% of the price. Claude ran through Claude Code, so its token counts are corrected for the text Claude Code adds. Prices as of December 2026, some from third-party lists.

## E7: Streaming (10 answers of about 100 words each)

| Way | First token p50 | Slowest | Tokens per s |
|---|---|---|---|
| Qwen, asked directly | 96 ms | 451 ms | 58 |
| Qwen through the gateway | 113 ms | 430 ms | 59 |
| Gemini 3.5 Flash-Lite through the gateway | 391 ms | 589 ms | 214 |
| Groq gpt-oss-20b through the gateway | 386 ms | 500 ms | 967 |
| mock, asked directly (50 streams) | 103 ms | | 20 |
| mock through the gateway (50 streams) | 106 ms | | 20 |

**Takeaway:** the gateway adds 3 to 17 ms before the first token and doesn't slow the stream. Between two pieces of text, Qwen took 17.3 ms both ways. Gemini sends large pieces about 105 ms apart, so its stream looks less smooth although it's faster.

## E8: How strict should the router be?

![Score against cost for every threshold of the learned router, with the other policies for comparison](images/pareto.png)

The router takes the cheapest model whose chance of being good enough reaches the threshold.

| Threshold | Good answers | USD per 1,000 |
|---|---|---|
| 0.60 | 70.4% | 0.01 |
| 0.80 | 78.4% | 0.07 |
| 0.88 | 85.6% | 0.39 |
| **0.92 (used)** | **86.4%** | **0.52** |
| 0.94 | 88.0% | 0.78 |
| 1.00 = always Sonnet | 86.4% | 2.47 |

**Takeaway:** the first cents buy a lot of quality, the last two dollars buy none. 0.92 was chosen on other questions; picking the best row of this table would be cheating. At cheap settings "always Haiku" lies above the curve: there the router trusts Qwen too often.

## E9: Claude Code through the gateway

Nine real Claude Code sessions on small programming tasks:

| | Sonnet only (4 sessions) | with `X-InferMesh-Route: auto` (5 sessions) |
|---|---|---|
| Requests, failed | 24, 0 | 43, 0 |
| Input tokens per session | 207,000 (89% from the cache) | 297,000 (86% from the cache) |
| Output tokens per session | 2,200 | 3,600 |
| First token p50 | 1.2 s | Haiku 0.8 s, Sonnet 1.2 s |

The same four tasks, solved both ways, cost $0.52 and $0.14 at list price, and all results passed their tests. Details are in the [learning notes](learning-notes.md).

Delay added by the gateway, with a fake Anthropic server and a 160 kB request (key check off):

| | First byte p50 | p95 |
|---|---|---|
| direct | 1.5 ms | 1.9 ms |
| pass-through | 3.3 ms | 3.9 ms |
| rewritten for Haiku | 3.6 ms | 4.5 ms |

**Takeaway:** 2 ms of 1.2 s is nothing. Four small tasks prove that the mechanism works, not that Haiku is enough for long work in a big project.

## Repeat it

```bash
make bench-up && make bench chaos        # E3, E4
make evaluate                            # E1, E8 (uses the stored answers)
uv run python -m router_training.providers          # E6
uv run python -m bench.scripts.claude_overhead      # E9, delay
INFERMESH_KEY=im_live_... uv run python -m bench.scripts.streams   # E7: real models
uv run python -m bench.scripts.charts               # the charts
```

E2 and E5 run inside the bench stack: the commands are in the `Makefile` (`make concurrency`, `make budget`).
