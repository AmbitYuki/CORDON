from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from .comparisons import grouped
from .design import (
    ACCENT,
    BLUE,
    CLASS_NAMES,
    GOLD,
    INK,
    LIGHT,
    METHODS,
    MUTED,
    PURPLE,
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

EVENTS = {
    "gust_entry": "Gust entry",
    "intruder": "Intruder",
    "cut_in": "Cut-in",
    "gate_queue": "Gate queue",
    "link_loss": "Link loss",
    "avg": "Average",
}
ENDPOINTS = {
    "remote_pct": ("Remote reflex", BLUE),
    "onboard_pct": ("On-board reflex", PURPLE),
    "deliberative_pct": ("Deliberative", ACCENT),
    "hedge_pct": ("Hedge only", GOLD),
}
DECODE = {
    "mode": ("Mode", SLATE),
    "quantile": ("Quantile", BLUE),
    "conformal": ("Quantile + conformal", ACCENT),
}


def events(tables: Tables, source: str) -> Figure:
    rows = tables.get(7, [])
    routing = {row["kind"]: row for row in tables.get(11, [])}
    groups = order((r["kind"] for r in rows), EVENTS)
    methods = order((r["variant"] for r in rows), METHODS)
    index = {(r["variant"], r["kind"]): r for r in rows}
    fig = canvas(3, "Protection, clearance and dispatch", source, height=7.35, width=15.0)
    legend(fig, [(label(m), color(m)) for m in methods])
    for j, (key, title) in enumerate(
        [("protection_ms", "Time to protection (ms)"), ("dmin_m", "Minimum clearance (m)")]
    ):
        ax = fig.add_axes([0.12 + j * 0.284, 0.235, 0.239, 0.506])
        panel(ax, "ab"[j], title)
        style(ax, "x")
        bounds = []
        for k, m in enumerate(methods):
            y = np.arange(len(groups)) + (k - 0.5 * (len(methods) - 1)) * (0.76 / len(methods))
            val = np.array([number(index.get((m, g), {}).get(key)) for g in groups])
            sd = np.array([number(index.get((m, g), {}).get(key + "_sd")) for g in groups])
            valid = np.isfinite(val)
            if not j:
                valid &= val > 0.0
            bounds.extend(val[valid])
            err = valid & np.isfinite(sd) & (sd > 0)
            if err.any():
                ax.errorbar(
                    val[err],
                    y[err],
                    xerr=sd[err],
                    color=color(m),
                    fmt="none",
                    lw=1.2,
                    capsize=2.4,
                    zorder=3,
                )
                bounds.extend(val[err] + sd[err])
                bounds.extend(val[err] - sd[err])
            ax.plot(
                val[valid],
                y[valid],
                ls="",
                marker="D" if m == "cordon" else "o",
                ms=7.3,
                c=color(m),
                mec="white",
                mew=0.8,
                zorder=4,
                clip_on=False,
            )
            for at in y[~valid]:
                ax.text(
                    0.025,
                    at,
                    "–",
                    transform=ax.get_yaxis_transform(),
                    ha="center",
                    va="center",
                    color=color(m),
                    fontsize=9,
                    weight="bold",
                )
            if m == "cordon":
                for x, s, at in zip(val[valid], sd[valid], y[valid], strict=True):
                    base = x + s if np.isfinite(s) else x
                    ax.annotate(
                        f"{x:.0f}" if not j else f"{x:.2f}",
                        (base, at),
                        xytext=(5, 0),
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        fontsize=8.4,
                        color=ACCENT,
                        weight="bold",
                    )
        if not bounds:
            empty(ax)
            if groups and not j:
                ax.set_yticks(np.arange(len(groups)), [EVENTS.get(g, g) for g in groups])
                ax.set_ylim(len(groups) - 0.48, -0.5)
            continue
        ax.set_yticks(np.arange(len(groups)), [EVENTS.get(g, g) if not j else "" for g in groups])
        ax.set_ylim(len(groups) - 0.48, -0.5)
        for i, g in enumerate(groups):
            if i % 2 or g == "avg":
                ax.axhspan(i - 0.5, i + 0.5, color=LIGHT if g == "avg" else SUBTLE, zorder=-2)
        if not j:
            ax.set_xscale("log")
            minimum = min(v for v in bounds if v > 0)
            maximum = max(bounds)
            ax.set_xlim(0.7 * minimum, maximum * max(1.7, (maximum / minimum) ** 0.23))
            ax.xaxis.set_major_locator(
                LogLocator(base=10, subs=[1, 2, 5] if maximum / minimum < 30 else [1])
            )
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel("Logarithmic scale")
        else:
            ax.set_xlim(min(0, min(bounds) - 0.04), max(0.15, 1.24 * max(bounds)))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    c = fig.add_axes([0.745, 0.235, 0.217, 0.506])
    style(c, "x")
    panel(c, "c", "Endpoint share (%)")
    kinds = order(routing, EVENTS)
    if kinds:
        x = np.arange(len(kinds))
        base = np.zeros(len(kinds))
        valid = np.zeros(len(kinds), dtype=bool)
        for key, (name, tint) in ENDPOINTS.items():
            values = np.array([number(routing[k].get(key)) for k in kinds])
            seen = np.isfinite(values)
            c.barh(
                x[seen],
                values[seen],
                left=base[seen],
                height=0.60,
                label=name,
                color=tint,
                zorder=2,
            )
            for i in np.flatnonzero(seen & (values >= 17.0)):
                c.text(
                    base[i] + values[i] * 0.5,
                    x[i],
                    f"{values[i]:.1f}".removesuffix(".0"),
                    va="center",
                    ha="center",
                    color="white",
                    fontsize=9,
                    weight="bold",
                )
            base[seen] += values[seen]
            valid |= seen & (values > 0)
        for i in np.flatnonzero(~valid):
            c.text(50, i, "n/a", va="center", ha="center", color=MUTED, fontsize=10.5)
        c.set_ylim(len(kinds) - 0.5, -0.5)
        c.set_xlim(0, 100)
        c.set_xticks([0, 25, 50, 75, 100])

        def tick(k):
            t = number(routing[k].get("deadline_ms"))
            deadline = f"{t:.0f} ms" if np.isfinite(t) else "n/a"
            return f"{EVENTS.get(k, k)}\n{deadline}"

        c.set_yticks(x, [tick(k) for k in kinds], fontsize=8.7)
        c.tick_params(axis="y", pad=5)
        c.legend(
            loc="upper center",
            ncols=2,
            bbox_to_anchor=(0.45, -0.12),
            fontsize=8.5,
            columnspacing=0.9,
            handlelength=1,
            handletextpad=0.35,
        )
    else:
        empty(c)
    foot(
        fig,
        "A–B   Diamonds identify CORDON. Dashes mark unavailable data.     C   Labels below event names show median deadlines.",
    )
    return fig


def coverage(tables: Tables, source: str) -> Figure:
    rows = tables[8]
    data = {(row["mode"], row["kind"]): row for row in rows}
    groups = order((row["kind"] for row in rows), CLASS_NAMES)
    methods = order((row["mode"] for row in rows), DECODE)
    fig = canvas(4, "Calibration of the buffer magnitude", source, height=8.7)
    legend(fig, [DECODE[m] for m in methods] + [("90% target", INK)])
    a = fig.add_axes([0.083, 0.595, 0.862, 0.216])
    panel(a, "a", "Held-out coverage by class (%)")
    grouped(
        a,
        data,
        methods,
        groups,
        CLASS_NAMES,
        "coverage_pct",
        palette={m: DECODE[m][1] for m in methods},
        target=90.0,
        limit=100,
        annotate="conformal",
        font_size=9.6,
    )
    b = fig.add_axes([0.083, 0.14, 0.353, 0.287])
    panel(b, "b", "Coverage vs. nominal level")
    style(b)
    measured = {}
    for row in tables.get(14, []):
        nominal = 100.0 * (1 - number(row.get("alpha")))
        actual = number(row.get("coverage_pct"))
        if np.isfinite(actual) and np.isfinite(nominal):
            measured.setdefault(round(nominal, 6), []).append(actual)
    if measured:
        bounds = [*measured, *(v for group in measured.values() for v in group)]
        spread = max(4.0, max(bounds) - min(bounds))
        lo = max(0.0, min(bounds) - 0.1 * spread)
        hi = min(100.5, max(bounds) + 0.1 * spread)
        limits = np.array([lo, hi])
        b.fill_between(limits, limits - 1, limits + 1, color=LIGHT)
        b.plot(limits, limits, lw=1.2, ls="--", color=ACCENT, alpha=0.8)
        for x, values in sorted(measured.items()):
            y = np.mean(values)
            b.errorbar(
                x,
                y,
                yerr=[[max(0.0, y - min(values))], [max(0.0, max(values) - y)]],
                fmt="o",
                ms=7.5,
                color=ACCENT,
                ecolor=INK,
                lw=1.25,
                capsize=5,
                capthick=1.25,
                mec="white",
                mew=1.0,
            )
        b.set(xlim=limits, ylim=limits, xlabel="Nominal coverage (%)", ylabel="Empirical (%)")
        b.xaxis.set_major_locator(MaxNLocator(nbins=5))
    else:
        empty(b)
    c = fig.add_axes([0.536, 0.14, 0.41, 0.287])
    panel(c, "c", "Conformal factor by class")
    style(c, "x")
    values = np.array([number(data.get(("conformal", g), {}).get("q_hat")) for g in groups])
    sd = np.array([number(data.get(("conformal", g), {}).get("q_hat_sd")) for g in groups])
    known = np.isfinite(values)
    if known.any():
        y = np.arange(len(groups))
        c.set_yticks(y, [CLASS_NAMES.get(g, g) for g in groups])
        c.set_ylim(len(groups) - 0.5, -0.5)
        lo = min(1.0, np.nanmin(values - np.nan_to_num(sd)))
        hi = max(1.0, np.nanmax(values + np.nan_to_num(sd)))
        diff = max(0.1, hi - lo)
        c.set_xlim(max(0.0, lo - 0.1 * diff), hi + 0.25 * diff)
        c.axvline(1, color=MUTED, ls="--", lw=1.25)
        for i, value in enumerate(values):
            if not np.isfinite(value):
                c.text(0.45, i, "n/a", transform=c.get_yaxis_transform(), color=MUTED, va="center")
                continue
            err = sd[i] if np.isfinite(sd[i]) and sd[i] > 0 else None
            c.plot([1, value], [i, i], lw=3, color=ACCENT, alpha=0.32)
            c.errorbar(
                value, i, xerr=err, fmt="o", color=ACCENT, lw=1.4, capsize=3, mec="white", ms=8
            )
            c.annotate(
                f"{value:.2f}",
                (value + (err or 0.0), i),
                xytext=(6, 0),
                textcoords="offset points",
                color=ACCENT,
                fontsize=9,
                weight="bold",
                va="center",
            )
        c.xaxis.set_major_locator(MaxNLocator(nbins=6))
        c.set_xlabel("Raw factor before the no-shrink rule")
    else:
        empty(c)
    foot(
        fig,
        "B   Dots show the mean over quantile levels, bars show the range, and shading spans ±1 percentage point.",
    )
    return fig


def sensitivity(tables: Tables, source: str) -> Figure:
    rows = tables[14]
    eps = sorted({float(r["epsilon"]) for r in rows}, reverse=True)
    alpha = sorted({float(r["alpha"]) for r in rows}, reverse=True)
    index = {(float(r["alpha"]), float(r["epsilon"])): r for r in rows}
    fig = canvas(9, "Sensitivity to the risk parameters", source, height=6.16)
    axes = [
        ("coverage_pct", "Coverage (%)", ACCENT),
        ("sr_pct", "Mission success (%)", BLUE),
        ("pi_pct", "Path inefficiency (%)", PURPLE),
    ]
    for j, (key, heading, c) in enumerate(axes):
        ax = fig.add_axes([0.092 + 0.312 * j, 0.245, 0.243, 0.50])
        panel(ax, "abc"[j], heading, pad=16)
        values = np.array([[number(index.get((a, e), {}).get(key)) for e in eps] for a in alpha])
        valid = np.isfinite(values)
        if not valid.any():
            empty(ax, "No measurements")
            continue
        palette = LinearSegmentedColormap.from_list("metric", ["#EBF2F6", c])
        palette.set_bad("#F3F4F6")
        lo, hi = np.nanmin(values), np.nanmax(values)
        if hi == lo:
            lo -= 1
            hi += 1
        ax.pcolormesh(
            np.arange(len(eps) + 1) - 0.5,
            np.arange(len(alpha) + 1) - 0.5,
            values,
            cmap=palette,
            vmin=lo,
            vmax=hi,
            edgecolor="white",
            linewidth=1.4,
        )
        ax.invert_yaxis()
        ax.set_xticks(np.arange(len(eps)), [f"{e:.2f}" for e in eps])
        ax.set_yticks(np.arange(len(alpha)), [f"{a:.2f}" for a in alpha])
        ax.tick_params(axis="both", length=0, pad=7, labelsize=10)
        ax.set_xlabel("Quantile risk  ε")
        if not j:
            ax.set_ylabel("Miscoverage  α")
        for i, a in enumerate(alpha):
            for k, e in enumerate(eps):
                value = values[i, k]
                tint = palette((value - lo) / (hi - lo))
                dark = np.dot(tint[:3], [0.2126, 0.7152, 0.0722]) < 0.56
                ax.text(
                    k,
                    i,
                    f"{value:.1f}" if valid[i, k] else "–",
                    color="white" if dark else INK,
                    va="center",
                    ha="center",
                    weight="bold",
                    fontsize=11,
                )
                if abs(a - 0.1) < 1e-8 and abs(e - 0.1) < 1e-8:
                    ax.add_patch(
                        Rectangle((k - 0.47, i - 0.47), 0.94, 0.94, fc="none", ec=INK, lw=2.0)
                    )
    foot(
        fig,
        "Darker tiles indicate larger values within each panel. The outline marks the paper default, ε = 0.10 and α = 0.10.",
    )
    return fig
