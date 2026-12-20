from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from cordon.core import LATTICE
from cordon.storage import read_json


def render(first: Path, second: Path, out: Path):
    data = []
    colors = ("#05766C", "#3764B6")
    for path in (first, second):
        record = read_json(path)
        model = record["checkpoints"]["onboard"]
        audit = record["outputs"]["onboard"]["audit"]
        raw = json.loads(audit["output_json"])
        law = np.array(audit["laws"][raw["id"]])
        if len(law) != len(LATTICE) or law.min() < 0 or not np.isclose(law.sum(), 1):
            raise ValueError(f"Invalid magnitude law in {path}")
        data.append((model, audit, raw, law))
    if any(data[0][1][key] != data[1][1][key] for key in ("scene_json", "system")):
        raise ValueError("The probes must use identical inputs")
    fig = Figure(figsize=(12.4, 5.5), facecolor="#ffffff")
    FigureCanvasAgg(fig)
    fig.text(
        0.054,
        0.922,
        "CORDON    /    LOCAL WEIGHTS                                    ONBOARD REFLEX     •     SINGLE INPUT",
        fontsize=10,
        weight="bold",
        color=colors[0],
    )
    fig.text(
        0.054,
        0.817,
        "How strongly does the model favor each buffer size?",
        fontsize=21,
        weight="bold",
        color="#142E47",
    )
    fig.text(
        0.054,
        0.747,
        "One approaching intruder  /  identical prompt  /  21 admissible magnitudes  /  before calibration",
        fontsize=12,
        color="#506B81",
    )
    ax = fig.add_axes([0.083, 0.158, 0.605, 0.507])
    for j, (model, audit, raw, law) in enumerate(data):
        x = np.asarray(LATTICE) + (0.019 if j else -0.019)
        ax.bar(x, law, width=0.035, color=colors[j], zorder=3)
        name = model["model"].removesuffix("-Instruct")
        y = 0.59 - 0.261 * j
        fig.text(0.74, y, name, fontsize=15, weight="bold", color=colors[j])
        fig.text(
            0.74, y - 0.062, f"{raw['action']}   /   {model['dtype']}", fontsize=11, color="#40576B"
        )
        fig.text(
            0.74,
            y - 0.139,
            f"{max(law):.1%}   at   {LATTICE[int(law.argmax())]:.1f}×",
            fontsize=16,
            weight="bold",
            color="#142E47",
        )
    ax.set_xlim(0.919, 3.08)
    ax.set_ylim(0, 1)
    ax.set_xticks(np.linspace(1, 3, 11))
    ax.set_xlabel("Magnitude multiplier", fontsize=11, color="#40576B", labelpad=10)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(length=0, pad=7, colors="#40576B", labelsize=10)
    ax.grid(axis="y", lw=0.95, color="#DBE5EB")
    for spine in ax.spines.values():
        spine.set_visible(False)
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=158, metadata={"Software": "CORDON"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot two measured onboard probability laws")
    parser.add_argument("--first", type=Path, default=Path("examples/inference/qwen05.json"))
    parser.add_argument("--second", type=Path, default=Path("examples/inference/qwen15.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/assets/qwen_probe.png"))
    render(**vars(parser.parse_args()))
