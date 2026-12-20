from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .design import (
    ACCENT,
    BLUE,
    GOLD,
    GRID,
    INK,
    LIGHT,
    METHODS,
    MUTED,
    PURPLE,
    SCENES,
    SLATE,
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

FAULTS = {
    "none": "No fault",
    "shrink": "Shrink",
    "inject": "Inject",
    "corrupt": "Corrupt",
    "latency": "Latency ×5",
    "outage": "Outage",
    "avg": "Average",
}

ABLATION = {
    "cordon": ("Full CORDON", ACCENT),
    "hedge_only": ("Floor and hedge only", BLUE),
    "no_dominance": ("No floor dominance", BLUE),
    "no_filter": ("No floor filter", BLUE),
    "no_floor": ("No floor components", BLUE),
    "quantile": ("No conformal calibration", GOLD),
    "mode": ("Mode decoding", GOLD),
    "no_grammar": ("No grammar", GOLD),
    "no_ladder": ("No feasibility ladder", GOLD),
    "no_salience": ("No salience selection", GOLD),
    "no_hedge": ("No speculative hedge", PURPLE),
    "no_reflex": ("No reflex tier", PURPLE),
    "no_deliberation": ("No deliberative tier", PURPLE),
    "fixed_dispatch": ("Fixed dispatch", PURPLE),
    "lww": ("Last write only", PURPLE),
    "no_reanchor": ("No re-anchoring", PURPLE),
    "no_decay": ("No authority decay", PURPLE),
    "no_onboard": ("No on-board reflex", PURPLE),
}


def grouped(
    ax: Axes,
    data: dict[tuple, dict],
    methods: list[str],
    groups: list,
    names: dict,
    key: str,
    *,
    palette: dict | None = None,
    annotate: str | None = None,
    target: float | None = None,
    limit: float | None = None,
    font_size: float = 10.4,
):
    style(ax)
    x = np.arange(len(groups))
    width = 0.79 / len(methods)
    raw = np.array([[number(data.get((m, g), {}).get(key)) for g in groups] for m in methods])
    spread = np.array(
        [[number(data.get((m, g), {}).get(key + "_sd")) for g in groups] for m in methods]
    )
    known = np.isfinite(raw)
    if not known.any():
        empty(ax)
        return
    high = np.nanmax(raw + np.nan_to_num(spread))
    if high == 0:
        high = 5.0
    peak = max(high, target or 0, limit or 0)
    if annotate and annotate in methods:
        peak = max(peak, high * 1.15)
    else:
        peak *= 1.06
    if groups[-1] in ("avg", "overall"):
        ax.axvspan(x[-1] - 0.5, x[-1] + 0.52, color=SUBTLE, zorder=-2)
    if target is not None:
        ax.axhline(target, color=INK, ls=(0, (4, 3)), lw=1.1, zorder=3)
    for idx, m in enumerate(methods):
        offset = x + width * (idx - (len(methods) - 1) / 2)
        c = palette[m] if palette else color(m)
        vals, sd = raw[idx], spread[idx]
        valid = known[idx]
        ax.bar(offset[valid], vals[valid], width=width * 0.91, color=c, zorder=2)
        zero = (vals == 0) & valid
        if zero.any():
            ax.hlines(
                np.zeros(zero.sum()),
                offset[zero] - width * 0.4,
                offset[zero] + width * 0.4,
                lw=2.5,
                color=c,
                zorder=5,
                clip_on=False,
            )
        error = valid & np.isfinite(sd) & (sd > 0)
        if error.any():
            ax.errorbar(
                offset[error],
                vals[error],
                yerr=sd[error],
                fmt="none",
                ecolor=INK,
                lw=0.8,
                capsize=1.5,
                capthick=0.8,
                zorder=4,
            )
        if not valid.all():
            for at in offset[~valid]:
                ax.text(at, peak * 0.04, "–", ha="center", va="center", color=MUTED, fontsize=9)
        if annotate == m:
            for at, val, err in zip(offset, vals, sd, strict=True):
                if np.isfinite(val):
                    h = val + (err if np.isfinite(err) else 0)
                    ax.annotate(
                        f"{val:.1f}",
                        (at, h),
                        xytext=(
                            4
                            if len(methods) > 4 and idx == len(methods) - 1 and val < peak * 0.14
                            else 0,
                            5,
                        ),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        color=c,
                        fontsize=font_size,
                        weight="bold",
                        bbox={"pad": 0.6, "fc": "white", "edgecolor": "none", "alpha": 0.92},
                    )
    ax.set_xticks(x, [names.get(g, g) for g in groups])
    ax.set(xlim=(-0.54, len(groups) - 0.46), ylim=(0, peak))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], prune="upper"))
    if groups[-1] in ("avg", "overall"):
        ax.get_xticklabels()[-1].set_fontweight("bold")


def scenarios(tables: Tables, source: str, *, faults: bool = False) -> Figure:
    rows = tables[9 if faults else 4]
    name = "fault" if faults else "scenario"
    choices = FAULTS if faults else {**SCENES, "avg": "Average"}
    categories = order((r[name] for r in rows), choices)
    methods = order((r["variant"] for r in rows), METHODS)
    data = {(r["variant"], r[name]): r for r in rows}
    title = "Response to model and link faults" if faults else "Mission outcomes by scenario"
    fig = canvas(7 if faults else 1, title, source, height=8.35)
    legend(fig, [(label(m), color(m)) for m in methods])
    metrics = [("sr_pct", "Success rate (%)"), ("cr_pct", "Collision rate (%)")]
    if faults:
        metrics.reverse()
    for (key, heading), y, letter in zip(metrics, [0.551, 0.126], "ab", strict=True):
        ax = fig.add_axes([0.082, y, 0.873, 0.255])
        panel(ax, letter, heading)
        grouped(
            ax,
            data,
            methods,
            categories,
            choices,
            key,
            annotate="cordon",
            limit=100 if key == "sr_pct" else None,
        )
    foot(
        fig,
        "Labels show CORDON means. Whiskers show one standard deviation where available. A dash indicates missing data.",
    )
    return fig


def ablations(tables: Tables, source: str) -> Figure:
    rows = tables[6]
    index = {r["variant"]: r for r in rows}
    names = order(index, ABLATION)
    count = len(names)
    height = max(5.6, 3.1 + count * 0.335)
    fig = canvas(2, "Component ablations on the Mixed scenario", source, height=height)
    legend(
        fig,
        [
            ("Full model", ACCENT),
            ("Safety floor", BLUE),
            ("Buffer authoring", GOLD),
            ("Parallel cognition", PURPLE),
        ],
    )
    headings = [
        ("sr_pct", "Success (%)"),
        ("cr_pct", "Collision (%)"),
        ("dmr_pct", "Deadline misses (%)"),
    ]
    for j, (field, heading) in enumerate(headings):
        ax = fig.add_axes([0.234 + j * 0.251, 1.0 / height, 0.212, 1 - 2.79 / height])
        style(ax, "x")
        panel(ax, "abc"[j], heading)
        ax.set_ylim(count - 0.5, -0.5)
        ax.set_yticks(
            np.arange(count),
            [ABLATION.get(v, (label(v), None))[0] for v in names] if j == 0 else [""] * count,
        )
        ax.tick_params(axis="y", pad=11)
        full = number(index.get("cordon", {}).get(field))
        values = np.array([number(index[k].get(field)) for k in names])
        deviations = np.array([number(index[k].get(field + "_sd")) for k in names])
        if np.isfinite(values).any():
            left = np.nanmin(values - np.nan_to_num(deviations))
            right = np.nanmax(values + np.nan_to_num(deviations))
            delta = max(right - left, 4.0)
            if left == right:
                ax.set_xlim(max(0.0, left - 5.0), min(100.0, right + 5.0))
            else:
                ax.set_xlim(max(0.0, left - 0.12 * delta), right + 0.13 * delta)
        else:
            ax.set_xlim(0, 100)
            ax.set_xticks([])
        if np.isfinite(values).any():
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        if np.isfinite(full):
            ax.axvline(full, lw=1.35, ls=(0, (3, 2)), color=ACCENT, zorder=2)
        previous = None
        for i, (key, value, sd) in enumerate(zip(names, values, deviations, strict=True)):
            c = ABLATION.get(key, (None, SLATE))[1]
            if key == "cordon" or i % 2:
                ax.axhspan(i - 0.5, i + 0.5, color=LIGHT if key == "cordon" else SUBTLE, zorder=-1)
            if j == 0 and key == "cordon":
                ax.get_yticklabels()[i].set_color(ACCENT)
                ax.get_yticklabels()[i].set_weight("bold")
            if previous and c != previous:
                ax.axhline(i - 0.5, color=GRID, linewidth=1)
            previous = c
            if not np.isfinite(value):
                ax.text(
                    0.5,
                    i,
                    "n/a",
                    ha="center",
                    va="center",
                    color=MUTED,
                    fontsize=9,
                    transform=ax.get_yaxis_transform(),
                    bbox={"fc": "white", "ec": "none", "pad": 0.8},
                )
                continue
            if np.isfinite(full):
                ax.plot([value, full], [i, i], color=c, lw=2.5, alpha=0.32, zorder=2)
            if np.isfinite(sd) and sd > 0:
                ax.errorbar(value, i, xerr=sd, fmt="none", ecolor=c, capsize=3, lw=1.2, zorder=3)
            ax.plot(
                value,
                i,
                marker="D" if key == "cordon" else "o",
                ms=7.7,
                c=c,
                mec="white",
                mew=0.9,
                clip_on=False,
                zorder=4,
            )
    foot(
        fig,
        "Dashed lines mark the full model. Whiskers show one standard deviation where available. Missing metrics are marked n/a.",
    )
    return fig


def backbones(tables: Tables, source: str) -> Figure:
    rows = tables[13]
    groups = list(dict.fromkeys(row["backbone"] for row in rows))
    names = {
        b: b.replace(" / ", " /\n").replace("Qwen2.5-", "Qwen ").replace("Llama-3.1-", "Llama ")
        for b in groups
    }
    index = {(r["variant"], r["backbone"]): r for r in rows}
    methods = order((row["variant"] for row in rows), ["semfilter_llm", "cordon"])
    fig = canvas(8, "Backbone sensitivity on the Mixed scenario", source, height=6.45, width=15.6)
    legend(
        fig,
        [(label(m), color(m)) for m in methods]
        + [("Invalid records", GOLD), ("Missed deadlines", PURPLE)],
    )
    for j, (key, title) in enumerate(
        (("sr_pct", "Success (%)"), ("cr_pct", "Collisions (%)"), ("", "CORDON diagnostics (%)"))
    ):
        ax = fig.add_axes([0.065 + 0.316 * j, 0.26, 0.263, 0.47])
        panel(ax, "abc"[j], title)
        if j < 2:
            grouped(ax, index, methods, groups, names, key, limit=100 if j == 0 else None)
        else:
            records = {}
            for field in ("invalid_pct", "dmr_pct"):
                for g in groups:
                    row = index.get(("cordon", g), {})
                    records[field, g] = {"rate": row.get(field), "rate_sd": row.get(field + "_sd")}
            grouped(
                ax,
                records,
                ["invalid_pct", "dmr_pct"],
                groups,
                names,
                "rate",
                palette={"invalid_pct": GOLD, "dmr_pct": PURPLE},
            )
        ax.tick_params(axis="x", labelsize=8.7)
    foot(
        fig,
        "Each model pair lists deliberative and reflex sizes. Whiskers show one standard deviation when available.",
    )
    return fig
