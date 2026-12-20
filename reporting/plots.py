from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse

from ..core import CLASSES
from ..experiments.episode import Episode

COLORS = ("#1e5b93", "#008777", "#cd5633", "#7550b2", "#0589b3", "#ad4778", "#907120", "#426d43")
INK = "#183048"


def _figure():
    fig = Figure(figsize=(12.4, 7.3), dpi=145, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def _style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, color="#e3eaf0", lw=0.7)
    ax.tick_params(colors="#47637a", length=0, labelsize=9, pad=6)


def _extent(ax, o, pos):
    k = o["kind"]
    xy = np.array(pos[:2])
    if k == "gate":
        n = np.array(o["normal"])
        r = np.array([-n[1], n[0]]) * o["aperture"] / 2
        ax.plot(*np.stack([xy - r, xy + r]).T, color="#1d8268", lw=3, ls="--", alpha=0.8)
    else:
        ev, u = np.linalg.eigh(np.array(o["extent"])[:2, :2])
        angle = np.arctan2(u[1, 0], u[0, 0]) * 180 / np.pi
        x, y = 2 * np.sqrt(ev)
        color = {
            "building": "#74899b",
            "gust": "#d4a03f",
            "ground": "#bc5a26",
            "intruder": "#b53f50",
        }[k]
        ax.add_patch(Ellipse(xy, x, y, angle=angle, ec=color, fc=color + "35", lw=1.2))
    ax.annotate(
        o["id"],
        xy,
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        color=INK,
        fontsize=8,
        weight="bold",
    )


def episode_figure(ep: Episode, path: Path):
    frames, metadata, summary = ep.frames, ep.metadata, ep.summary
    time = np.array([f["t"] for f in frames])
    fig = _figure()
    fig.text(
        0.065, 0.93, "Flight paths and minimum clearance", fontsize=20, weight="bold", color=INK
    )
    fig.text(
        0.065,
        0.884,
        f"{summary['scenario']}   /   {summary['variant']}   /   "
        f"{summary['backend']}   /   seed {summary['seed']}   /   {summary['outcome']}   /   "
        f"{summary['duration']:.2f} s",
        fontsize=11,
        color="#456178",
    )
    ax = fig.add_axes([0.065, 0.38, 0.72, 0.44])
    _style(ax)
    for uid, o in metadata["entities"].items():
        if o["kind"] == "uav":
            continue
        coords = np.stack([frame["p"][uid] for frame in frames])
        if o["kind"] in ("ground", "intruder"):
            ax.plot(*coords[:, :2].T, color="#b84f3f", ls=":", lw=1.4)
            ix = np.argmin(abs(coords[:, 1]))
            _extent(ax, o, coords[ix])
        else:
            _extent(ax, o, o["pos"])
    for i, uid in enumerate(metadata["agents"]):
        traj = np.stack([frame["p"][uid] for frame in frames])
        color = COLORS[i % len(COLORS)]
        ax.plot(*traj[:, :2].T, lw=1.45, color=color, label=uid, alpha=0.9)
        ax.scatter(*traj[0, :2], s=18, facecolor="white", edgecolor=color, zorder=3)
        ax.scatter(*traj[-1, :2], s=18, color=color, zorder=3)
    goals = np.array(list(metadata["goals"].values()))
    ax.set(
        ylim=(-max(7.2, np.abs(goals[:, 1]).max() + 1), max(7.2, np.abs(goals[:, 1]).max() + 1)),
        xlim=(-1.5, goals[:, 0].max() + 1.5),
        ylabel="y (m)",
        xlabel="x (m)",
    )
    ax.set_aspect("equal", adjustable="box")
    labels = fig.add_axes([0.795, 0.38, 0.19, 0.43])
    labels.axis("off")
    labels.legend(
        *ax.get_legend_handles_labels(),
        ncol=2 if summary["n"] <= 12 else 3,
        loc="upper left",
        frameon=False,
        fontsize=9,
        handlelength=1.5,
    )
    if summary["n"] <= 12:
        labels.text(
            0.05,
            0.36,
            "Open circle   Start\nFilled circle   End\nDashed line   Gate\nDotted line   Traffic",
            va="top",
            linespacing=1.55,
            color=INK,
            fontsize=9,
        )
    lower = fig.add_axes([0.085, 0.105, 0.85, 0.165])
    _style(lower)
    y = np.array([f["clearance"] for f in frames])
    lower.fill_between(time, y, 0, color="#117d7a", alpha=0.11)
    lower.plot(time, y, color="#147a78", lw=1.4)
    lower.set(
        xlabel="Elapsed time (s)",
        ylabel="Clearance (m)",
        ylim=(0, max(0.2, y.max() * 1.1)),
        xlim=(0, time[-1]),
    )
    lower.set_title(
        f"Minimum over all integration intervals    {summary['dmin']:.3f} m",
        loc="left",
        fontsize=11,
        color=INK,
        pad=9,
        weight="bold",
    )
    fig.savefig(path)


def coverage_figure(folder: Path):
    with (folder / "coverage.csv").open(encoding="utf-8") as f:
        data = {(r["kind"], r["mode"]): 100 * float(r["coverage"]) for r in csv.DictReader(f)}
    fig = _figure()
    fig.text(
        0.09, 0.905, "Held-out coverage of buffer magnitude", fontsize=20, color=INK, weight="bold"
    )
    fig.text(
        0.09,
        0.85,
        "Reduced closed-loop encounters   /   Coverage before geometric clamping",
        color="#4b657b",
        fontsize=12,
    )
    ax = fig.add_axes([0.09, 0.14, 0.85, 0.6])
    _style(ax)
    groups = (*CLASSES, "overall")
    x = np.arange(len(groups))
    for i, (mode, title) in enumerate(
        zip(
            ("mode", "quantile", "conformal"),
            ("Mode", "Quantile", "Quantile + conformal"),
            strict=True,
        )
    ):
        ax.bar(
            x + (i - 1) * 0.24,
            [data[k, mode] for k in groups],
            width=0.22,
            color=("#96afc3", "#356897", "#078378")[i],
            label=title,
        )
    from ..storage import read_json

    level = 100 * (1 - read_json(folder / "report.json")["alpha"])
    ax.axhline(level, ls="--", color="#ba5435", label=f"Target {level:g}%", lw=1.5)
    ax.set(ylim=(0, 105), ylabel="Coverage (%)")
    ax.set_xticks(x, labels=[k.title() for k in groups])
    ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02))
    fig.savefig(folder / "coverage.png")
