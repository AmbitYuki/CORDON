from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

Tables = dict[int, list[dict]]
INK = "#142E47"
MUTED = "#48637B"
ACCENT = "#007766"
LIGHT = "#E8F5F1"
GRID = "#DBE5EB"
SUBTLE = "#F3F7F9"
GOLD = "#CB751B"
BLUE = "#3365B3"
RED = "#BB4A38"
PURPLE = "#8360A3"
CYAN = "#1589A7"
SLATE = "#7D94A7"

METHODS = {
    "mpc_cbf": ("MPC-CBF", "#57758F"),
    "gcbf_plus": ("GCBF+", "#A8BBCA"),
    "macpo": ("MACPO", PURPLE),
    "llm_waypoints": ("LLM-Waypoints", "#CD6949"),
    "semfilter_llm": ("SemFilter-LLM", CYAN),
    "uavgent": ("UAVGENT*", BLUE),
    "llm2swarm": ("LLM2Swarm*", "#E3A43F"),
    "no_floor": ("Without floor", RED),
    "no_onboard": ("No on-board reflex", "#9585A9"),
    "no_reflex": ("No reflex", SLATE),
    "no_hedge": ("No hedge", "#C16D52"),
    "cordon": ("CORDON", ACCENT),
}
SCENES = {
    "S1": "Static",
    "S2": "Traffic",
    "S3": "Intruder",
    "S4": "Gates",
    "S5": "Gust",
    "S6": "Mixed",
}
CLASS_NAMES = {
    "building": "Building",
    "ground": "Vehicle",
    "intruder": "Intruder",
    "gate": "Gate",
    "gust": "Gust",
    "uav": "UAV",
    "overall": "Overall",
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": GRID,
    "axes.labelpad": 9,
    "axes.axisbelow": True,
    "axes.unicode_minus": True,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "pdf.compression": 6,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}


def number(value) -> float:
    if value in (None, "", "–", "—"):
        return math.nan
    result = float(value)
    return result if math.isfinite(result) else math.nan


def label(method: str) -> str:
    return METHODS.get(method, (method.replace("_", " ").title(), SLATE))[0]


def color(method: str) -> str:
    return METHODS.get(method, (method, SLATE))[1]


def order(values: Iterable[str], normal: Iterable[str]) -> list[str]:
    available = list(dict.fromkeys(values))
    ordered = [name for name in normal if name in available]
    return ordered + [name for name in available if name not in ordered]


def canvas(
    number: int, title: str, source: str, *, height: float = 7.3, width: float = 14.4
) -> Figure:
    fig = Figure(figsize=(width, height), dpi=100)
    FigureCanvasAgg(fig)
    tag = {
        "reported": "PAPER-REPORTED DATA",
        "paper": "PAPER-REPORTED DATA",
        "simulation": "SIMULATION",
        "smoke": "SMOKE TEST    /    SIMULATION",
        "illustrative": "SCHEMATIC    /    APPENDIX E",
    }.get(source, source.replace("_", " ").upper())
    fig.text(
        0.041,
        1 - 0.40 / height,
        f"FIG.  {number:02d}",
        fontsize=12.2,
        va="center",
        color=ACCENT,
        weight="bold",
    )
    fig.text(0.129, 1 - 0.40 / height, title, fontsize=20, weight="bold", va="center")
    fig.text(
        0.96,
        1 - 0.40 / height,
        tag,
        fontsize=9.2,
        color=ACCENT,
        weight="bold",
        va="center",
        ha="right",
        bbox={"boxstyle": "round,pad=0.5", "fc": LIGHT, "ec": "none"},
    )
    fig.add_artist(
        Rectangle(
            (0.04, 1 - 0.74 / height), 0.92, 0.009 / height, transform=fig.transFigure, fc=GRID
        )
    )
    return fig


def foot(fig: Figure, note: str):
    h = fig.get_figheight()
    fig.add_artist(Rectangle((0.04, 0.50 / h), 0.92, 0.009 / h, transform=fig.transFigure, fc=GRID))
    fig.text(0.041, 0.24 / h, note, va="center", fontsize=9.4, color=MUTED)
    fig.text(
        0.96, 0.24 / h, "CORDON", va="center", ha="right", fontsize=10, color=INK, weight="bold"
    )


def panel(ax: Axes, letter: str, title: str, pad: float = 14):
    ax.set_title(
        f"{letter.upper()}    {title}", loc="left", weight="bold", fontsize=13.1, color=INK, pad=pad
    )


def style(ax: Axes, grid: str = "y"):
    ax.tick_params(axis="both", which="both", length=0, pad=6, labelsize=10)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    if grid == "x":
        ax.spines["bottom"].set_visible(False)


def legend(
    fig: Figure,
    items: Sequence[tuple[str, str]],
    *,
    y: float | None = None,
    columns: int | None = None,
    markers: Sequence[str] | None = None,
    size: float = 10.2,
):
    if not items:
        return
    if y is None:
        y = 1 - 1.03 / fig.get_figheight()
    handles = []
    for i, (name, c) in enumerate(items):
        if markers:
            mark = markers[i % len(markers)]
            handles.append(
                Line2D(
                    [],
                    [],
                    linewidth=1.8,
                    marker=mark,
                    markersize=6,
                    markeredgecolor="white",
                    color=c,
                    label=name,
                )
            )
        else:
            handles.append(Patch(facecolor=c, label=name))
    fig.legend(
        handles=handles,
        ncols=columns or len(items),
        loc="center",
        bbox_to_anchor=(0.5, y),
        fontsize=size,
        handlelength=1.25,
        handleheight=0.85,
        handletextpad=0.5,
        columnspacing=1.3,
    )


def empty(ax: Axes, message: str = "No observations"):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        color=MUTED,
        ha="center",
        va="center",
        fontsize=11,
        bbox={"boxstyle": "round,pad=.7", "fc": SUBTLE, "ec": "none"},
    )


def save(fig: Figure, index: int, dest: Path) -> list[Path]:
    files = []
    for ext in ("png", "pdf"):
        path = dest / f"fig{index:02d}.{ext}"
        metadata = (
            {"Creator": "CORDON", "CreationDate": None, "ModDate": None}
            if ext == "pdf"
            else {"Software": "CORDON"}
        )
        fig.savefig(path, dpi=155, metadata=metadata)
        files.append(path)
    fig.clear()
    return files
