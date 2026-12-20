from __future__ import annotations

import math

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Rectangle

from .design import (
    ACCENT,
    BLUE,
    GOLD,
    GRID,
    INK,
    LIGHT,
    MUTED,
    PURPLE,
    RED,
    SUBTLE,
    Tables,
    canvas,
    foot,
    panel,
    style,
)


def _record(fig: Figure, box: list, letter: str, title: str, lines: list[str], tint: str):
    ax = fig.add_axes(box)
    panel(ax, letter, title, pad=12)
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc=SUBTLE))
    ax.add_patch(Rectangle((0, 0), 0.008, 1, transform=ax.transAxes, fc=tint))
    for i, line in enumerate(lines):
        ax.text(
            0.038,
            1 - (i + 0.75) / (len(lines) + 0.5),
            line,
            transform=ax.transAxes,
            family="DejaVu Sans Mono",
            fontsize=10,
            va="center",
            color=tint if i == 0 else INK,
            weight="bold" if i == 0 else "normal",
        )


def _distribution(ax: Axes, example: dict):
    panel(ax, "c", "Magnitude probabilities and decision thresholds")
    style(ax)
    masses = np.array(example["law"])
    values = np.array(example["lattice"])
    mode = example["mode"]
    q = example["quantile"]
    calibrated = example["calibrated"]
    ax.bar(
        values,
        masses,
        width=0.074,
        color=[BLUE if x == mode else GOLD if x == q else "#BACFE1" for x in values],
    )
    ax.set(
        xlim=(0.94, 3.06),
        ylim=(0, max(masses) * 1.35),
        xlabel="Buffer magnitude  λ",
        ylabel="Probability",
    )
    ax.set_xticks([1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0])
    for at, txt, tint, alignment, level in [
        (mode, f"Mode  {mode:.1f}", BLUE, "right", 0.92),
        (q, f"90th percentile  {q:.1f}", GOLD, "left", 0.59),
        (2.2, "Oracle  2.20", RED, "right", 0.79),
        (calibrated, f"Calibrated  {calibrated:.2f}", ACCENT, "left", 0.92),
    ]:
        ax.axvline(at, ymax=level + 0.015, linewidth=1.6, ls=(0, (3, 2)), color=tint, zorder=2)
        ax.text(
            at + (0.026 if alignment == "left" else -0.026),
            level,
            txt,
            transform=ax.get_xaxis_transform(),
            ha=alignment,
            va="center",
            color=tint,
            weight="bold",
            fontsize=10,
            zorder=4,
            bbox={"pad": 1.8, "fc": "white", "ec": "none"},
        )
    ax.text(
        0.96,
        0.285,
        f"{q:.1f}  ×  {example['factor']:.2f}  =  {calibrated:.3f}",
        transform=ax.transAxes,
        ha="right",
        color=ACCENT,
        weight="bold",
        fontsize=11.4,
        bbox={"boxstyle": "round,pad=.44", "fc": LIGHT, "ec": "none"},
    )


def _ellipsoid(ax: Axes, example: dict):
    panel(ax, "d", "Horizontal projection about D2")
    style(ax, "both")
    ax.set_aspect("equal", adjustable="datalim")
    limit = np.linalg.eigvalsh(example["cap"]).max() ** 0.5
    ax.set_ylim(-limit * 1.1, limit * 1.1)
    for fn, tint, fc, name in [
        ("cap", PURPLE, "#F6F4FB", "Cap"),
        ("compiled", ACCENT, "#C2EBDD", "Compiled"),
        ("floor", INK, "#E1EAF3", "Floor"),
    ]:
        variance, vectors = np.linalg.eigh(np.asarray(example[fn])[:2, :2])
        radii = np.sqrt(variance)
        angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
        patch = Ellipse(
            (0.0, 0.0),
            width=2 * radii[1],
            height=2 * radii[0],
            angle=angle,
            facecolor=fc,
            edgecolor=tint,
            lw=1.8,
            ls="--" if fn == "cap" else "-",
            label=name,
        )
        ax.add_patch(patch)
    ax.set_xlim(-limit * 1.9, limit * 1.9)
    ax.set_xlabel("East offset (m)")
    ax.set_ylabel("North offset (m)")
    ax.text(0.0, 0.0, "D2", fontsize=9, color=INK, weight="bold", ha="center", va="center")
    ax.annotate(
        "",
        xy=(-1.57, -1.57 * 0.5 / 1.4),
        xytext=(-0.27, -0.27 * 0.5 / 1.4),
        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.5},
    )
    ax.legend(
        loc="center right",
        bbox_to_anchor=(1.05, 0.5),
        handlelength=1.5,
        labelspacing=0.8,
        fontsize=9.6,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
        framealpha=1,
    )


def _audit(ax: Axes, example: dict):
    panel(ax, "e", "Audit trail for one buffer", pad=12)
    ax.set_axis_off()
    stages = [
        (
            "Serialize",
            "Rank the scene by salience",
            "D2 ranks first of eight entities",
            "Keep the input bounded",
        ),
        (
            "Decode",
            "Mask tokens outside the grammar",
            f"Mode magnitude {example['mode']:.1f}",
            "Check record structure",
        ),
        (
            "Quantile",
            "Find the first CDF value ≥ 0.90",
            f"Selected magnitude {example['quantile']:.1f}",
            "Read the upper tail",
        ),
        (
            "Calibrate",
            "Multiply by the class factor",
            f"Intruder × {example['factor']:.2f} yields {example['calibrated']:.3f}",
            "Forbid shrinkage",
        ),
        (
            "Compile",
            "Stretch along the heading",
            "Axes  " + "  /  ".join(f"{x:.2f}" for x in example["axis_multipliers"]),
            "Check floor and cap bounds",
        ),
        (
            "Release",
            "Run the feasibility ladder",
            "Illustrative route is feasible",
            "Retain the safety floor",
        ),
        (
            "Enforce",
            "Plan with the compiled buffer",
            "Filter on the physical floor",
            "Check the control constraints",
        ),
    ]
    xs = (0.022, 0.203, 0.49, 0.774)
    for i, row in enumerate([("STAGE", "OPERATION", "RESULT", "CHECK"), *stages]):
        top = 1 - i / 8
        ax.add_patch(
            Rectangle(
                (0, top - 1 / 8),
                1,
                1 / 8,
                transform=ax.transAxes,
                fc=INK if not i else SUBTLE if i % 2 else "white",
            )
        )
        for col, (x, txt) in enumerate(zip(xs, row, strict=True)):
            if col == 0 and i:
                txt = f"{i:02d}    {txt}"
            ax.text(
                x,
                top - 1 / 16,
                txt,
                ha="left",
                va="center",
                fontsize=9.6 if i else 9.2,
                weight="bold" if not (i and col) else "normal",
                color="white" if not i else ACCENT if not col else INK,
            )


def compiler(tables: Tables, source: str) -> Figure:
    from ...experiments.audit import worked_example

    example = worked_example()
    fig = canvas(10, "From an intruder record to a calibrated buffer", "illustrative", height=11.2)
    _record(
        fig,
        [0.06, 0.777, 0.421, 0.105],
        "a",
        "Salience-ordered scene",
        [
            "MIXED  /  QWEN2.5-32B INPUT",
            "D2  intruder     TTC 2.9 s       rank 1/8",
            "position (m)     [ 9.6,  5.8, 1.5]",
            "velocity (m/s)   [-1.4, -0.5, 0.0]",
        ],
        BLUE,
    )
    _record(
        fig,
        [0.52, 0.777, 0.42, 0.105],
        "b",
        "Grammar-constrained output",
        [
            "D2  /  BUFFER RECORD",
            '{"id":"D2", "tier":3, "mag":1.7,',
            ' "shape":"long", "frame":"heading",',
            ' "ttl":1, "mode":"hard"}',
        ],
        ACCENT,
    )
    _distribution(fig.add_axes([0.077, 0.446, 0.438, 0.249]), example)
    _ellipsoid(fig.add_axes([0.594, 0.446, 0.335, 0.249]), example)
    _audit(fig.add_axes([0.06, 0.086, 0.88, 0.236]), example)
    foot(
        fig,
        "The slot probabilities, geometry and oracle are illustrative. The class factor comes from Table 8. Stage results describe the worked example.",
    )
    return fig


def _timeline(fig: Figure, example: dict):
    upper = fig.add_axes([0.149, 0.675, 0.791, 0.166])
    panel(upper, "a", "Qwen2.5 response after the trigger", pad=24)
    deadline = round(example["deadline_seconds"] * 1000)
    lower = fig.add_axes([0.149, 0.473, 0.791, 0.162])
    for ax in (upper, lower):
        style(ax, "")
        ax.set_xlim(0, 2010)
        ax.axvspan(deadline, 2010, fc="#F9F3EB", zorder=-2)
        ax.axvline(deadline, lw=1.6, color=RED, ls=(0, (4, 3)))
        ax.axvline(1800, lw=1.5, color=INK, ls=(0, (2, 3)))
        for tick, tint in ((60, GOLD), (421, BLUE), (1710, ACCENT)):
            ax.axvline(tick, lw=1, color=tint, alpha=0.36, zorder=-1)
    upper.set_ylim(-0.46, 3.52)
    upper.set_yticks(
        [3, 2, 1, 0],
        ["Analytic hedge", "Remote  /  7B", "On-board  /  1.5B", "Deliberative  /  32B"],
    )
    upper.text(
        90,
        1,
        "Standby while the remote link is available",
        va="center",
        ha="left",
        color=MUTED,
        fontsize=9.5,
        bbox={"fc": "white", "ec": "none", "pad": 0.8},
    )
    upper.set_xticks([])
    upper.spines["bottom"].set_visible(False)
    upper.text(
        deadline,
        1.073,
        f"{deadline} ms deadline",
        transform=upper.get_xaxis_transform(),
        color=RED,
        ha="center",
        weight="bold",
        fontsize=10.6,
    )
    upper.text(
        1800,
        1.073,
        "Merge at 1.8 s",
        transform=upper.get_xaxis_transform(),
        color=INK,
        ha="center",
        weight="bold",
        fontsize=10.6,
    )
    for at, y, tint in [(60, 3, GOLD), (421, 2, BLUE), (1710, 0, ACCENT)]:
        upper.barh(y, at, height=0.47, fc=tint)
        upper.plot(at, y, "o", ms=8, color=tint, mec="white", mew=0.8)
        upper.text(
            at + 30 if y else at - 30,
            y,
            f"{at:,} ms",
            ha="left" if y else "right",
            va="center",
            color=tint if y else "white",
            fontsize=10,
            weight="bold",
        )
    hedge = example["hedge_mag"]
    reflex = 1.8 * example["factor"]
    final = example["calibrated"]
    lower.set_ylim(0.85, 2.60)
    lower.set_yticks([1, 1.5, 2, 2.5])
    lower.set_xticks(np.arange(0, 2001, 250))
    lower.set_xlabel("Time since event (ms)")
    lower.set_ylabel("Effective multiplier")
    lower.axhline(1.0, color=INK, lw=1.3)
    lower.text(
        1550, 1.055, "Floor remains active", color=INK, ha="center", va="bottom", fontsize=9.3
    )
    lower.step(
        [0, 60, 421, 1710, 2010], [1, hedge, reflex, final, final], where="post", color=INK, lw=1.45
    )
    for start, end, mu, tint in [
        (60, 421, hedge, GOLD),
        (421, 1710, reflex, BLUE),
        (1710, 2010, final, ACCENT),
    ]:
        lower.fill_between([start, end], 1, mu, color=tint, alpha=0.1)
        lower.plot([start, end], [mu, mu], lw=2.8, color=tint)
        lower.plot(start, mu, "o", ms=7.4, color=tint, mec="white", mew=0.9)
        lower.text(
            start + (120 if start == 1710 else 30),
            mu + 0.085,
            f"{mu:.2f}",
            color=tint,
            weight="bold",
            ha="left",
            va="bottom",
        )


def parallel(tables: Tables, source: str) -> Figure:
    from ...experiments.audit import worked_example

    e = worked_example()
    fig = canvas(11, "Parallel cognition during a closing event", "illustrative", height=9.25)
    _timeline(fig, e)
    _record(
        fig,
        [0.052, 0.096, 0.284, 0.214],
        "b",
        "Reflex response",
        [
            "421 ms  /  214 input tokens",
            "U0 closes on D2 in 1.2 s",
            "Action     SIDESTEP",
            "Buffer     hard, tier 3",
            "Frame      long, heading",
            "Lifetime   1.0 s",
            f"Inflate    1.80 × {e['factor']:.2f} → {1.8 * e['factor']:.2f}",
        ],
        BLUE,
    )
    _record(
        fig,
        [0.358, 0.096, 0.284, 0.214],
        "c",
        "Deliberative context",
        [
            "1,710 ms  /  1,152 input tokens",
            "Periodic cycle every 2 s",
            f"Buffer     {e['calibrated']:.2f}, tier 3",
            "Lifetime   2.0 s",
            "Speed cap  1.6 m/s",
            "Altitude   ≥ 1.2 m",
            "Order      (U2, U0, G1)",
        ],
        ACCENT,
    )
    weight = math.exp(-(1.8 - 1.421) / 2.0)
    _record(
        fig,
        [0.664, 0.096, 0.284, 0.214],
        "d",
        "Merged directive",
        [
            "1,800 ms  /  effective state",
            "Keep the union of buffers",
            "Floor      full authority",
            f"Reflex     weight {weight:.2f}",
            f"Speed cap  {e['hedge_speed_fraction']:.0%} of nominal",
            "Altitude   ≥ 1.2 m",
            "Route      deliberative hint",
        ],
        PURPLE,
    )
    foot(
        fig,
        "The multiplier trace is schematic. The late reply adds context. The timeline uses Appendix E timings and does not measure local inference.",
    )
    return fig
