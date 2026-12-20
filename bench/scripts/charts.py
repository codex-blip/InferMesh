"""Draws the charts of docs/benchmarks.md from the CSV files in bench/results.

uv run python -m bench.scripts.charts
"""

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bench.scripts.chaos import RESULTS

IMAGES = Path(__file__).resolve().parents[2] / "docs" / "images"
BLUE, LIGHT_BLUE = "#257de0", "#84b9f3"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style(ax: Any, title: str, x: str, y: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12, fontweight="bold")
    ax.set_xlabel(x, color=MUTED)
    ax.set_ylabel(y, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def save(fig: Any, name: str) -> None:
    fig.tight_layout()
    fig.savefig(IMAGES / name, dpi=160, facecolor="white")
    plt.close(fig)


def pareto() -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sweep = read("e8-thresholds.csv")
    ax.plot(
        [float(r["usd_per_1000"]) for r in sweep],
        [float(r["quality"]) * 100 for r in sweep],
        color=LIGHT_BLUE, linewidth=2, marker="o", markersize=4, zorder=2,
    )  # fmt: skip
    ax.annotate("learned router,\nevery threshold", (1.83, 86.4), (1.83, 81.5), ha="center",
                color=MUTED, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})  # fmt: skip
    offsets = {  # label position, so that nothing overlaps
        "always Sonnet": (-8, 10, "right"), "always Haiku": (-6, 26, "center"),
        "always Qwen": (10, -4, "left"), "rules": (10, -4, "left"),
        "learned": (12, -14, "left"), "perfect router": (10, -4, "left"),
    }  # fmt: skip
    for r in read("e1-policies.csv"):
        name, x, y = r["policy"], float(r["usd_per_1000"]), float(r["quality"]) * 100
        ours = name == "learned"
        color = BLUE if ours else MUTED
        fill = "white" if name == "perfect router" else color
        ax.plot(x, y, "o", markersize=9, markerfacecolor=fill, markeredgecolor=color, zorder=3)
        dx, dy, ha = offsets[name]
        text = f"{'learned, as shipped' if ours else name}: {y:.1f}%, ${x:.2f}"
        ax.annotate(text, (x, y), (dx, dy), textcoords="offset points", ha=ha, color=INK,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8} if dy > 20 else None,
                    fontsize=9, fontweight="bold" if ours else "normal")  # fmt: skip
    ax.set_ylim(64, 95)
    ax.set_xlim(-0.05, 2.65)
    ax.xaxis.set_major_formatter("${x:.2f}")
    ax.yaxis.set_major_formatter("{x:.0f}%")
    style(ax, "The learned router keeps Sonnet's score for a fifth of the price",
          "list price per 1,000 questions", "good answers (125 test questions)")  # fmt: skip
    save(fig, "pareto.png")


def concurrency() -> None:
    rows = read("e2-concurrency.csv")
    x = [int(r["concurrency"]) for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    rps = [float(r["rps"]) for r in rows]
    left.plot(x, rps, color=BLUE, linewidth=2, marker="o", markersize=6)
    for i in (-2, -1):
        left.annotate(f"{rps[i]:.0f}", (x[i], rps[i]), (0, 8), textcoords="offset points",
                      ha="center", color=INK, fontsize=9)  # fmt: skip
    left.set_ylim(0, 480)
    style(left, "Finished streams per second", "parallel streams", "")
    for column, color, name, dy in (
        ("ttft_p95_ms", BLUE, "slowest 5%", 0), ("ttft_p50_ms", LIGHT_BLUE, "typical", -6)
    ):  # fmt: skip
        y = [float(r[column]) / 1000 for r in rows]
        right.plot(x, y, color=color, linewidth=2, marker="o", markersize=6)
        right.annotate(f"{name}:\n{y[-1]:.1f} s", (x[-1], y[-1]), (10, dy), color=INK, fontsize=9,
                       textcoords="offset points", ha="left")  # fmt: skip
    right.set_ylim(0, 3.1)
    right.set_xlim(0, 2450)
    style(right, "Seconds until the first token", "parallel streams", "")
    save(fig, "concurrency.png")


if __name__ == "__main__":
    pareto()
    concurrency()
