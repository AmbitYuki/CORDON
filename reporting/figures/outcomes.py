from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from .design import (
    ACCENT,
    BLUE,
    INK,
    LIGHT,
    METHODS,
    MUTED,
    PURPLE,
    SCENES,
    SUBTLE,
    Tables,
    canvas,
    color,
    empty,
    foot,
    label,
    legend,
    number,
    order,
    panel,
    style,
)


def _trajectory(
    ax: Axes, rows: list[dict], x: np.ndarray, metric: str, tint: str, mark: str, log: bool
):
    y = np.array([number(r.get(metric)) for r in rows])
    sd = np.array([number(r.get(metric + "_sd")) for r in rows])
    if log:
        y[y <= 0] = np.nan
    if not np.isfinite(y).any():
        return False
    lower = y - sd
    upper = y + sd
    if log:
        lower[lower <= 0] = np.nan
    ax.fill_between(x, lower, upper, color=tint, alpha=0.14, linewidth=0)
    ax.plot(x, y, marker=mark, color=tint, lw=2.2, ms=8, mec="white", mew=1.1, clip_on=False)
    return True


def scaling(tables: Tables, source: str) -> Figure:
    rows = tables[12]
    x = np.array(sorted({r["n"] for r in rows}))
    methods = order((r["variant"] for r in rows), METHODS)
    index = {(r["variant"], r["n"]): r for r in rows}
    fig = canvas(5, "Scalability on the Mixed scenario", source, height=8.7)
    marks = ["o", "s", "D", "^", "v", "P", "X", "*"]
    legend(fig, [(label(m), color(m)) for m in methods], markers=marks)
    axes = [
        ("sr_pct", "Mission success (%)"),
        ("cr_pct", "Collision rate (%)"),
        ("calls", "Model calls per episode"),
        ("", "CORDON time per UAV (ms)"),
    ]
    for j, (metric, name) in enumerate(axes):
        ax = fig.add_axes(
            [0.085 + 0.463 * (j % 2), 0.586 if j < 2 else 0.156, 0.403, 0.218 if j < 2 else 0.246]
        )
        panel(ax, "abcd"[j], name)
        style(ax)
        log = j >= 2
        available = False
        if j < 3:
            for k, m in enumerate(methods):
                sequence = [index.get((m, n), {}) for n in x]
                available |= _trajectory(
                    ax, sequence, x, metric, color(m), marks[k % len(marks)], log
                )
        else:
            series = [index.get(("cordon", n), {}) for n in x]
            for field, tint, mark in [("plan_ms", ACCENT, "D"), ("filter_ms", PURPLE, "s")]:
                available |= _trajectory(ax, series, x, field, tint, mark, log)
            if available:
                ax.axhline(50, color=INK, lw=1.45, ls=(0, (5, 4)))
                ax.text(
                    0.012,
                    50,
                    "50 ms control period",
                    transform=ax.get_yaxis_transform(),
                    va="bottom",
                    ha="left",
                    weight="bold",
                    fontsize=9.5,
                    color=INK,
                )
                legend(
                    fig,
                    [("Planner", ACCENT), ("Filter", PURPLE)],
                    y=0.434,
                    markers=["D", "s"],
                    size=9.3,
                )
                leg = fig.legends[-1]
                leg.set_bbox_to_anchor((0.889, 0.438))
        if not available:
            empty(ax, "No positive observations" if log else "No observations")
            continue
        ax.set_xticks(x)
        ax.margins(x=0.048, y=0.14)
        if j >= 2:
            ax.set_xlabel("Vehicles in swarm")
        if log:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=[1, 2, 5]))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
            if j == 3:
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo, max(hi, 100))
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            if ax.dataLim.height == 0:
                ax.set_ylim(0.0, 100.0)
            elif ax.get_ylim()[0] < 0:
                ax.set_ylim(bottom=0.0)
    foot(
        fig,
        "Bands show one standard deviation where available. Logarithmic panels C and D display positive observations only.",
    )
    return fig


def _averages(tables: Tables):
    indexes = [{(r["variant"], r["scenario"]): r for r in tables[k]} for k in (4, 5)]
    methods = order((m for m, _ in indexes[0]), METHODS)
    for method in methods:
        point = []
        for data, key in zip(
            [indexes[0], indexes[1], indexes[1]], ["sr_pct", "goal_s", "dmin_m"], strict=True
        ):
            if (method, "avg") in data:
                point.append(number(data[method, "avg"].get(key)))
            else:
                point.append(np.mean([number(data.get((method, g), {}).get(key)) for g in SCENES]))
        if np.isfinite(point).all() and point[2] >= 0.0:
            yield method, *point


def _bubbles(fig: Figure, points: list):
    ax = fig.add_axes([0.089, 0.21, 0.42, 0.542])
    panel(ax, "a", "Mission success and mean travel time")
    style(ax, "both")
    if not points:
        empty(ax, "No complete observations")
        return
    max_area = max(max(p[3] for p in points), 0.001)
    legend(
        fig,
        [(f"{k + 1}  {label(m)}", color(m)) for k, (m, *_) in enumerate(points)],
        columns=min(8, len(points)),
        size=9.3,
    )
    for k, (m, sr, goal, clearance) in enumerate(points):
        area = 500 * clearance / max_area
        ax.scatter(goal, sr, s=area, color=color(m), edgecolor="white", linewidth=1.1, zorder=3)
        if area >= 135:
            ax.text(
                goal,
                sr,
                str(k + 1),
                color=INK if m in ("llm2swarm", "gcbf_plus") else "white",
                weight="bold",
                ha="center",
                va="center",
                fontsize=8.9,
                zorder=4,
            )
        else:
            ax.annotate(
                str(k + 1),
                (goal, sr),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=INK,
                weight="bold",
                fontsize=9,
            )
    ax.set(xlabel="Mean time to goal (s)", ylabel="Mean success (%)")
    ax.margins(x=0.1, y=0.14)
    if ax.dataLim.height == 0:
        ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))


def _pairs(fig: Figure, rows: list[dict]):
    ax = fig.add_axes([0.614, 0.21, 0.339, 0.542])
    panel(ax, "b", "Success by scenario")
    style(ax, "x")
    data = {(r["variant"], r["scenario"]): r for r in rows}
    groups = [g for g in SCENES if any((m, g) in data for m in ("uavgent", "cordon"))]
    values = np.array(
        [
            [number(data.get((method, g), {}).get("sr_pct")) for g in groups]
            for method in ("uavgent", "cordon")
        ]
    )
    if not np.isfinite(values).any():
        empty(ax, "No observations for this comparison")
        return
    lo, hi = np.nanmin(values), np.nanmax(values)
    span = max(10.0, hi - lo)
    ax.set(
        xlim=(0.0, 100.0) if lo == hi else (max(0.0, lo - 0.1 * span), hi + 0.05 * span),
        ylim=(len(groups) - 0.5, -0.5),
        xlabel="Success (%)",
    )
    ax.set_yticks(range(len(groups)), [SCENES[g] for g in groups])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    for i, (base, full) in enumerate(values.T):
        if i % 2:
            ax.axhspan(i - 0.5, i + 0.5, color=SUBTLE, zorder=-2)
        if np.isfinite(base + full):
            ax.plot([base, full], [i, i], color=ACCENT, alpha=0.38, lw=3)
            gain = f"{full - base:+.1f} pp"
        else:
            gain = "n/a"
        if np.isfinite(base):
            ax.plot(base, i, marker="o", ms=10.7, color=BLUE, mec="white", mew=1, clip_on=False)
        if np.isfinite(full):
            ax.plot(full, i, marker="D", ms=8, color=ACCENT, mec="white", mew=1, clip_on=False)
        ax.text(
            0.5,
            i - 0.26,
            gain,
            ha="center",
            va="center",
            color=ACCENT if gain != "n/a" else MUTED,
            weight="bold",
            fontsize=10,
            transform=ax.get_yaxis_transform(),
            bbox={"boxstyle": "round,pad=.15", "fc": LIGHT, "ec": "none"},
        )
    ax.plot([], [], marker="o", color=BLUE, ls="", label="UAVGENT*")
    ax.plot([], [], marker="D", color=ACCENT, ls="", label="CORDON")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.02, 1.13),
        handlelength=0.7,
        fontsize=9.6,
        ncols=2,
        handletextpad=0.35,
        columnspacing=1.15,
    )


def efficiency(tables: Tables, source: str) -> Figure:
    fig = canvas(6, "Safety and efficiency across scenarios", source, height=7.15, width=15.4)
    _bubbles(fig, list(_averages(tables)))
    _pairs(fig, tables[4])
    foot(
        fig,
        "A   Bubble area is proportional to mean minimum clearance (m).    B   Gains are CORDON minus UAVGENT* in percentage points (pp).",
    )
    return fig
