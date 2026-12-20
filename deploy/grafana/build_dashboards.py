"""Writes the dashboards in dashboards/*.json. Run it after changing this file:

    uv run python deploy/grafana/build_dashboards.py

Grafana's JSON repeats the same ~60 lines for every panel. Here a panel is one line, so all
of them look alike and a change is readable in a diff.
"""

import json
from pathlib import Path
from typing import Any

Panel = dict[str, Any]
PROM = {"type": "prometheus", "uid": "prometheus"}
SQL = {"type": "grafana-postgresql-datasource", "uid": "ledger"}
RATE = "$__rate_interval"
S = 'stack=~"$stack"'

# A thing has the same colour on every panel. Order checked for colour-blind readers.
BLUE, ORANGE, TEAL, YELLOW = "#338ced", "#e76624", "#00a888", "#d28e05"
PINK, GREEN, PURPLE, RED = "#e24d8b", "#0aac23", "#9887ef", "#eb6263"
GREY = "#8e8e8e"
COLORS = {
    "groq": BLUE, "gemini": ORANGE, "lmstudio": TEAL, "ollama": YELLOW, "mock": PINK,
    "anthropic": PURPLE, "mock-a": BLUE, "mock-b": ORANGE,
    "high": BLUE, "normal": ORANGE, "low": TEAL,
    "p50": BLUE, "p95": ORANGE, "p99": TEAL,
    "in": BLUE, "cached": TEAL, "out": ORANGE,
    "ok": GREEN, "error": RED, "rejected": YELLOW, "cancelled": GREY,
}  # fmt: skip


def panel(kind: str, title: str, w: int, h: int, about: str, unit: str = "short") -> Panel:
    return {
        "type": kind,
        "title": title,
        "description": about,
        "gridPos": {"w": w, "h": h},
        "datasource": PROM,
        "fieldConfig": {"defaults": {"unit": unit, "min": 0}, "overrides": []},
        "options": {},
        "targets": [],
    }


def prom(expr: str, legend: str = "", **extra: Any) -> dict[str, Any]:
    return {"datasource": PROM, "expr": expr, "legendFormat": legend, **extra}


def sql(query: str) -> dict[str, Any]:
    return {"datasource": SQL, "rawSql": query, "rawQuery": True, "format": "table"}


def finish(p: Panel, targets: list[dict[str, Any]]) -> Panel:
    p["targets"] = [{"refId": chr(65 + i), **t} for i, t in enumerate(targets)]
    if targets[0]["datasource"] is SQL:
        p["datasource"] = SQL
    return p


def lines(title: str, about: str, *targets: dict[str, Any], unit: str = "short", w: int = 12,
          stack: bool = False) -> Panel:  # fmt: skip
    p = panel("timeseries", title, w, 8, about, unit)
    p["fieldConfig"]["defaults"] |= {
        "color": {"mode": "palette-classic"},
        "custom": {
            # A stacked series at 0 would draw its line on top of the one below it.
            "lineWidth": 0 if stack else 2,
            "fillOpacity": 70 if stack else 0,
            "showPoints": "never",
            "stacking": {"mode": "normal" if stack else "none"},
        },
    }
    p["fieldConfig"]["overrides"] = [
        {
            "matcher": {"id": "byName", "options": name},
            "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": color}}],
        }
        for name, color in COLORS.items()
    ]
    p["options"] = {
        "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
        "tooltip": {"mode": "multi", "sort": "desc"},
    }
    return finish(p, list(targets))


def events(title: str, about: str, query: str, unit: str = "short", points: bool = False) -> Panel:
    """Exact numbers per time slot from the ledger. Rates need a steady flow of requests;
    one person's Claude Code sessions are too few for that."""
    p = lines(title, about, {**sql(query), "format": "time_series"}, unit=unit, stack=not points)
    p["fieldConfig"]["defaults"]["custom"] |= (
        {"drawStyle": "points", "showPoints": "always", "pointSize": 8}
        if points
        else {"drawStyle": "bars", "barWidthFactor": 0.8}
    )
    return p


def stat(title: str, about: str, target: dict[str, Any], unit: str = "short", w: int = 4,
         thresholds: list[tuple[float | None, str]] | None = None,
         decimals: int | None = None) -> Panel:  # fmt: skip
    p = panel("stat", title, w, 4, about, unit)
    steps = [{"value": v, "color": c} for v, c in thresholds or [(None, "text")]]
    p["fieldConfig"]["defaults"] |= {
        "color": {"mode": "thresholds"},
        "thresholds": {"mode": "absolute", "steps": steps},
        "noValue": "–",
    }
    if decimals is not None:
        p["fieldConfig"]["defaults"]["decimals"] = decimals
    p["options"] = {
        "colorMode": "value" if thresholds else "none",
        "graphMode": "none",
        "reduceOptions": {"calcs": ["lastNotNull"]},
    }
    return finish(p, [target])


def timeline(title: str, about: str, expr: str, states: dict[int, tuple[str, str]]) -> Panel:
    p = panel("state-timeline", title, 12, 8, about)
    mapping = {str(v): {"text": text, "color": color} for v, (text, color) in states.items()}
    p["fieldConfig"]["defaults"] |= {
        "mappings": [{"type": "value", "options": mapping}],
        "custom": {"fillOpacity": 80, "lineWidth": 0},
    }
    p["options"] = {"mergeValues": True, "showValue": "auto", "rowHeight": 0.7,
                    "legend": {"showLegend": True, "placement": "bottom"}}  # fmt: skip
    return finish(p, [prom(expr, "{{provider}}")])


def table(title: str, about: str, query: str, units: dict[str, str], w: int = 12) -> Panel:
    p = panel("table", title, w, 8, about)
    p["fieldConfig"]["defaults"]["custom"] = {"minWidth": 70}
    p["fieldConfig"]["overrides"] = [
        {
            "matcher": {"id": "byName", "options": name},
            "properties": [{"id": "unit", "value": unit}],
        }
        for name, unit in units.items()
    ]
    p["fieldConfig"]["overrides"].append(
        {
            "matcher": {"id": "byName", "options": "model"},
            "properties": [{"id": "custom.width", "value": 230}],
        }
    )
    return finish(p, [sql(query)])


def quantiles(metric: str, *qs: int, by: str = "", where: str = "") -> list[dict[str, Any]]:
    labels = f"le, {by}" if by else "le"
    legend = f"{{{{{by}}}}}" if by else ""
    inner = f"sum by ({labels}) (rate({metric}_bucket{{{S}{where}}}[{RATE}]))"
    return [prom(f"histogram_quantile({q / 100}, {inner})", legend or f"p{q}") for q in qs]


def per_second(metric: str, by: str, legend: str = "", where: str = "") -> dict[str, Any]:
    expr = f"sum by ({by}) (rate({metric}{{{S}{where}}}[{RATE}]))"
    return prom(expr, legend or f"{{{{{by}}}}}")


def success(where: str = "") -> str:
    def total(status: str) -> str:
        pick = f'{{{S}, status=~"{status}"{where}}}'
        return f"sum(rate(infermesh_requests_total{pick}[{RATE}]))"

    return f"{total('ok')} / {total('ok|error')}"


GOOD = [(None, RED), (0.95, YELLOW), (0.99, GREEN)]
IN_RANGE = "$__timeFilter(r.created_at)"
CC_ROWS = f"endpoint = 'messages' AND {IN_RANGE}"

DASHBOARDS: dict[str, tuple[str, list[Panel]]] = {
    "overview": ("Overview", [
        stat("Requests per second", "All endpoints.",
             prom(f"sum(rate(infermesh_requests_total{{{S}}}[{RATE}]))"), "reqps", decimals=1),
        stat("Success rate", "Answered / (answered + failed). Deliberate refusals (429, budget)"
             " and callers who hung up don't count.", prom(success()), "percentunit",
             thresholds=GOOD, decimals=2),
        stat("First token, p95", "Streams only, from the call that was answered. Time lost on"
             " failed attempts before it is part of the request duration.",
             quantiles("infermesh_ttft_seconds", 95)[0], "s"),
        stat("In flight", "Provider slots in use.",
             prom(f"sum(infermesh_inflight_requests{{{S}}})")),
        stat("Circuits open", "Providers that are paused because they keep failing.",
             prom(f"sum(infermesh_circuit_state{{{S}}} == bool 2)"),
             thresholds=[(None, GREEN), (1, RED)]),
        stat("Spent today", "From the ledger of the main stack, at reference prices.",
             sql("SELECT COALESCE(sum(cost_usd), 0)::float8 FROM requests "
                 "WHERE created_at >= date_trunc('day', now() AT TIME ZONE 'UTC') "
                 "AT TIME ZONE 'UTC'"), "currencyUSD", decimals=4),
        lines("Requests by status", "rejected = refused by the gateway; cancelled = caller left.",
              per_second("infermesh_requests_total", "status"), unit="reqps", stack=True),
        lines("Requests by provider", "Who answered. During an outage the colours swap.",
              per_second("infermesh_requests_total", "provider"), unit="reqps", stack=True),
        lines("Request duration", "Arrival to last byte, answered requests.",
              *quantiles("infermesh_request_duration_seconds", 50, 95, 99), unit="s"),
        lines("Time to first token", "Streams only.",
              *quantiles("infermesh_ttft_seconds", 50, 95, 99), unit="s"),
        lines("Errors and refusals by reason", "The code the caller saw.",
              per_second("infermesh_errors_total", "code"), unit="reqps"),
        lines("Event loop lag", "How late timers fire. High = blocking code or a full CPU core.",
              *quantiles("infermesh_event_loop_lag_seconds", 50, 99), unit="s"),
    ]),
    "cost": ("Cost", [
        stat("Spent", "Ledger of the main stack, selected time range, at reference prices.",
             sql(f"SELECT COALESCE(sum(cost_usd), 0)::float8 FROM requests r WHERE {IN_RANGE}"),
             "currencyUSD", w=6, decimals=4),
        stat("Average per answered request", "Chat requests only; Claude Code runs on your own"
             " Anthropic plan and is not priced here.",
             sql("SELECT avg(cost_usd)::float8 FROM requests r WHERE status = 'ok' "
                 f"AND endpoint = 'chat_completions' AND {IN_RANGE}"),
             "currencyUSD", w=6, decimals=6),
        stat("Tokens", "In and out, selected time range.",
             sql("SELECT COALESCE(sum(prompt_tokens + completion_tokens), 0) "
                 f"FROM requests r WHERE {IN_RANGE}"), w=6),
        stat("Refused for budget", "Selected time range.",
             sql("SELECT count(*) FROM requests r WHERE error_code = 'budget_exceeded' "
                 f"AND {IN_RANGE}"), w=6),
        lines("Spending per hour", "Reference cost at the current pace.",
              prom(f"3600 * sum by (provider) (rate(infermesh_cost_usd_total{{{S}}}[{RATE}]))",
                   "{{provider}}"), unit="currencyUSD", stack=True),
        lines("Tokens per second", "cached is the part of in that the provider had cached.",
              per_second("infermesh_tokens_total", "direction")),
        table("By model", "Ledger, selected time range.",
              "SELECT COALESCE(provider || '/' || model, '(none)') AS model, count(*) AS requests,"
              " sum(prompt_tokens) AS \"tokens in\", sum(completion_tokens) AS \"tokens out\","
              f" sum(cost_usd)::float8 AS cost FROM requests r WHERE {IN_RANGE}"
              " GROUP BY 1 ORDER BY cost DESC, requests DESC", {"cost": "currencyUSD"}),
        table("By API key", "Ledger, selected time range.",
              "SELECT COALESCE(k.name, '(none)') AS key, count(*) AS requests,"
              " count(*) FILTER (WHERE r.error_code = 'budget_exceeded') AS \"over budget\","
              " sum(r.cost_usd)::float8 AS cost, max(k.daily_budget_usd)::float8 AS \"daily limit\""
              " FROM requests r LEFT JOIN api_keys k ON k.id = r.api_key_id"
              f" WHERE {IN_RANGE} GROUP BY k.id, 1 ORDER BY cost DESC, requests DESC",
              {"cost": "currencyUSD", "daily limit": "currencyUSD"}),
    ]),
    "providers": ("Providers", [
        timeline("Circuit breaker", "open = no requests are sent; half-open = one test request.",
                 f"max by (provider) (infermesh_circuit_state{{{S}}})",
                 {0: ("closed", GREEN), 1: ("half-open", YELLOW), 2: ("open", RED)}),
        timeline("Health check", "Result of the last GET /models.",
                 f"min by (provider) (infermesh_provider_healthy{{{S}}})",
                 {0: ("down", RED), 1: ("healthy", GREEN)}),
        lines("Answered requests", "Per provider.",
              per_second("infermesh_requests_total", "provider", where=', status="ok"'),
              unit="reqps"),
        lines("Failed attempts", "Single calls. Most are repaired by a retry or a fallback.",
              per_second("infermesh_failed_attempts_total", "provider, code",
                         "{{provider}} {{code}}"), unit="reqps"),
        lines("Request duration, p95", "Arrival to last byte, including earlier attempts.",
              *quantiles("infermesh_request_duration_seconds", 95, by="provider"), unit="s"),
        lines("Time to first token, p95", "Streams only.",
              *quantiles("infermesh_ttft_seconds", 95, by="provider"), unit="s"),
        lines("Retries", "Repeated calls to the same model.",
              per_second("infermesh_retries_total", "provider"), unit="reqps"),
        lines("Fallbacks", "Requests answered by a later choice.",
              per_second("infermesh_fallbacks_total", "first, used", "{{first}} → {{used}}"),
              unit="reqps"),
    ]),
    "queue": ("Queue", [
        lines("Waiting requests by priority", "Sum over all providers.",
              prom(f"sum by (priority) (infermesh_queue_depth{{{S}}})", "{{priority}}"),
              stack=True),
        lines("Waiting requests by provider", "Sum over all priorities.",
              prom(f"sum by (provider) (infermesh_queue_depth{{{S}}})", "{{provider}}"),
              stack=True),
        lines("Wait, p95 by priority", "high gets 5 turns for every 3 normal and 1 low.",
              *quantiles("infermesh_queue_wait_seconds", 95, by="priority"), unit="s"),
        lines("Slots in use", "Flat at max_concurrency = saturated: further requests queue.",
              prom(f"sum by (provider) (infermesh_inflight_requests{{{S}}})", "{{provider}}")),
        lines("Turned away", "Clean refusals instead of a collapse.",
              per_second("infermesh_errors_total", "code", where=', code=~"gateway_overloaded|'
                         'queue_full|queue_timeout|provider_rate_limited|rate_limit_exceeded"'),
              unit="reqps", w=24),
    ]),
    "claude-code": ("Claude Code", [
        stat("Sessions", "Ledger, selected time range.",
             sql("SELECT count(DISTINCT session_id) FROM requests r "
                 f"WHERE {CC_ROWS}"), w=6),
        stat("Requests", "Ledger, selected time range.",
             sql(f"SELECT count(*) FROM requests r WHERE {CC_ROWS}"),
             w=6),
        stat("Input served from cache", "Share of the input tokens that Anthropic had cached.",
             sql("SELECT sum(cached_tokens)::float8 / NULLIF(sum(prompt_tokens), 0) "
                 f"FROM requests r WHERE {CC_ROWS}"),
             "percentunit", w=6, decimals=1),
        stat("Failed", "Share of requests, selected time range.",
             sql("SELECT (count(*) FILTER (WHERE status = 'error'))::float8 / NULLIF(count(*), 0)"
                 f" FROM requests r WHERE {CC_ROWS}"),
             "percentunit", w=6, decimals=1),
        events("Requests", "cancelled = you pressed Esc.",
               "SELECT $__timeGroupAlias(created_at, $__interval), status AS metric,"
               f" count(*) AS n FROM requests r WHERE {CC_ROWS} GROUP BY 1, 2 ORDER BY 1"),
        events("Time to first token", "One dot per request. Includes thinking time.",
               "SELECT created_at AS time, ttft_ms AS \"first token\" FROM requests r"
               f" WHERE ttft_ms IS NOT NULL AND {CC_ROWS} ORDER BY 1", "ms", points=True),
        events("Tokens", "in = input that was not cached; cached input is much cheaper.",
               "SELECT $__timeGroupAlias(created_at, $__interval),"
               " sum(prompt_tokens - cached_tokens) AS \"in\", sum(cached_tokens) AS cached,"
               f" sum(completion_tokens) AS out FROM requests r WHERE {CC_ROWS}"
               " GROUP BY 1 ORDER BY 1"),
        events("Errors by code", "http_429 = plan or rate limit; http_529 = Anthropic overloaded.",
               "SELECT $__timeGroupAlias(created_at, $__interval), error_code AS metric,"
               " count(*) AS n FROM requests r WHERE error_code IS NOT NULL"
               f" AND {CC_ROWS} GROUP BY 1, 2 ORDER BY 1"),
        table("Sessions", "Ledger, selected time range, newest first.",
              "SELECT COALESCE(left(session_id, 8), '(none)') AS session,"
              " max(created_at) AS \"last request\","
              " string_agg(DISTINCT replace(model, 'claude-', ''), ', ') AS \"answered by\","
              " count(*) AS requests,"
              " sum(prompt_tokens) AS \"tokens in\", sum(cached_tokens) AS cached,"
              " sum(completion_tokens) AS \"tokens out\","
              " percentile_cont(0.5) WITHIN GROUP (ORDER BY ttft_ms) AS \"first token, median\","
              " count(*) FILTER (WHERE status = 'error') AS errors"
              f" FROM requests r WHERE {CC_ROWS}"
              " GROUP BY session_id ORDER BY 2 DESC LIMIT 100",
              {"first token, median": "ms"}, w=24),
    ]),
}  # fmt: skip


def dashboard(uid: str, title: str, panels: list[Panel]) -> dict[str, Any]:
    x = y = row = 0
    for i, p in enumerate(panels):  # left to right, then the next row
        pos = p["gridPos"]
        if x + pos["w"] > 24:
            x, y, row = 0, y + row, 0
        pos |= {"x": x, "y": y}
        x, row = x + pos["w"], max(row, pos["h"])
        p["id"] = i + 1
    stack = {
        "name": "stack", "type": "custom", "label": "Stack", "query": "main,bench",
        "current": {"text": "main", "value": "main"},
    }  # fmt: skip
    return {
        "uid": f"infermesh-{uid}",
        "title": f"InferMesh / {title}",
        "tags": ["infermesh"],
        "schemaVersion": 41,
        "refresh": "5s",
        "time": {"from": "now-30m", "to": "now"},
        "timezone": "browser",
        "templating": {"list": [stack]},
        "links": [
            {"type": "dashboards", "tags": ["infermesh"], "title": "InferMesh",
             "includeVars": True, "keepTime": True}
        ],
        "panels": panels,
    }  # fmt: skip


if __name__ == "__main__":
    for uid, (title, panels) in DASHBOARDS.items():
        path = Path(__file__).parent / "dashboards" / f"{uid}.json"
        text = json.dumps(dashboard(uid, title, panels), indent=2, ensure_ascii=False)
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
