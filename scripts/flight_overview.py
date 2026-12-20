"""Render the two-gate S6 flight and crossing times directly from the archived frames."""

from __future__ import annotations

import argparse
import json
from math import atan2, degrees
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PALETTE = ("#55dfc3", "#6cbdff", "#ffcd79", "#c9afff", "#f7919b", "#89d7eb", "#f8ae72", "#a9dd8e")
INK, SOFT, GRID = "#eef8ff", "#adcadb", "#243f55"


def node(parent, element, **attrs):
    return ET.SubElement(parent, element, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def label(group, x, y, text, color=SOFT, size=17, weight=500, align="start"):
    node(
        group, "text", x=x, y=y, fill=color, font_size=size, font_weight=weight, text_anchor=align
    ).text = str(text)


def line(group, x1, y1, x2, y2, color=GRID, width=1, **attrs):
    node(group, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width, **attrs)


def xy(pos):
    return round(66 + 25.1 * pos[0], 2), round(299 - 25.1 * pos[1], 2)


def clock(t):
    return round(802 + 5.75 * t, 2)


def motion(group, positions, times, color, radius=6.8):
    marker = node(
        group, "circle", r=radius, fill=color, stroke="#081827", stroke_width=2, opacity=0
    )
    node(
        marker,
        "animate",
        attributeName="opacity",
        values="1;1;0",
        keyTimes="0;0.994;1",
        dur="15s",
        repeatCount="indefinite",
    )
    for dim, axis in enumerate(("cx", "cy")):
        values = ";".join(str(p[dim]) for p in positions)
        node(
            marker,
            "animate",
            attributeName=axis,
            values=values,
            keyTimes=times,
            dur="15s",
            repeatCount="indefinite",
        )


def scene(svg, meta):
    label(svg, 38, 105, "Flight paths", INK, 23, 700)
    label(svg, 669, 104, "Top view  /  metres", align="end")
    for k in (0, 5, 10, 15, 20):
        x, _ = xy([k, 0])
        line(svg, x, 124, x, 468)
        label(svg, x, 494, k, align="middle")
    for k in (-5, 0, 5):
        _, y = xy([0, k])
        line(svg, 52, y, 670, y)
        label(svg, 41, y + 5, k, align="end")
    for obj in meta["entities"].values():
        x, y = xy(obj["pos"])
        if obj["kind"] == "gate":
            nx, ny = obj["normal"][:2]
            r = 25.1 * obj["aperture"] / 2
            line(
                svg,
                x - r * ny,
                y - r * nx,
                x + r * ny,
                y + r * nx,
                "#e7f6ff",
                4,
                stroke_dasharray="5 4",
            )
            label(svg, x, y - r - 16, obj["id"], INK, 18, 700, "middle")
        if obj["kind"] in ("building", "gust"):
            ext, mat = np.linalg.eigh(np.array(obj["extent"])[:2, :2])
            angle = -degrees(atan2(mat[1, 0], mat[0, 0]))
            gust = obj["kind"] == "gust"
            color = "#eab777" if gust else "#7190a5"
            node(
                svg,
                "ellipse",
                rx=25.1 * np.sqrt(ext[0]),
                ry=25.1 * np.sqrt(ext[1]),
                transform=f"translate({x} {y}) rotate({angle})",
                fill=color,
                fill_opacity=0.15,
                stroke=color,
                stroke_width=1.4,
                stroke_dasharray="4 3" if gust else "none",
            )
            label(
                svg,
                x,
                y + 5,
                "Gust" if gust else obj["id"],
                "#fad397" if gust else SOFT,
                15,
                600,
                "middle",
            )


def render(episode: Path, out: Path):
    meta = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((episode / "summary.json").read_text(encoding="utf-8"))
    frames = [
        json.loads(row)
        for row in (episode / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if (summary["scenario"], summary["backend"], summary["n"], summary["gate_passes"]) != (
        "S6",
        "surrogate",
        8,
        16,
    ):
        raise ValueError("Expected an eight-vehicle S6 surrogate flight with both gates cleared")
    times = ";".join(f"{row['t'] / frames[-1]['t']:.7f}" for row in frames)
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1200",
        height="586",
        viewBox="0 0 1200 586",
        role="img",
    )
    node(svg, "title").text = "Eight aircraft cross two gates in the S6 simulation"
    node(
        svg, "desc"
    ).text = "Planar projections of recorded flight paths with the first observed crossing of each gate for each aircraft."
    node(
        svg, "style"
    ).text = "text{font-family:Arial,Helvetica,sans-serif} @media(prefers-reduced-motion:reduce){.moving{display:none}}"
    node(svg, "rect", width=1200, height=586, rx=17, fill="#102536")
    label(svg, 38, 44, "CORDON    /    S6   MIXED", "#70e6cf", 20, 700)
    label(
        svg,
        1160,
        44,
        f"ARCHIVED SIMULATION     •     SURROGATE     /     SEED {summary['seed']}",
        SOFT,
        16,
        600,
        "end",
    )
    line(svg, 38, 65, 1162, 65, "#345164")
    line(svg, 708, 95, 708, 490, "#345164")
    scene(svg, meta)
    label(svg, 750, 105, "Gate crossings", INK, 23, 700)
    label(svg, 1155, 104, "Time  /  s", align="end")
    for k in (0, 15, 30, 45, 60):
        line(svg, clock(k), 124, clock(k), 468)
        label(svg, clock(k), 494, k, align="middle")
    moving = ET.Element("g", {"class": "moving"})
    cursor = node(moving, "g", opacity=0)
    node(
        cursor,
        "animate",
        attributeName="opacity",
        values=".7;.7;0",
        keyTimes="0;0.994;1",
        dur="15s",
        repeatCount="indefinite",
    )
    node(
        cursor,
        "animateTransform",
        attributeName="transform",
        type="translate",
        values=f"{clock(0)} 0;{clock(frames[-1]['t'])} 0",
        dur="15s",
        repeatCount="indefinite",
    )
    line(cursor, 0, 125, 0, 468, INK, 2, stroke_dasharray="5 5")
    for i, (uid, color) in enumerate(zip(meta["agents"], PALETTE, strict=True)):
        track = [xy(row["p"][uid]) for row in frames]
        points = " ".join(f"{x},{y}" for x, y in track)
        node(
            svg,
            "polyline",
            points=points,
            fill="none",
            stroke=color,
            stroke_width=2.4,
            opacity=0.85,
            stroke_linejoin="round",
        )
        for (x, y), fill in ((track[0], "#102536"), (track[-1], color)):
            node(svg, "circle", cx=x, cy=y, r=4.3, fill=fill, stroke=color, stroke_width=2.3)
        motion(moving, track, times, color)
        row_y = 150 + i * 41
        label(svg, 778, row_y + 6, uid, color, 18, 700, "end")
        line(svg, 802, row_y, 1160, row_y)
        g1, g2 = [
            next(row["t"] for row in frames if gate in row["passed"][uid]) for gate in ("G1", "G2")
        ]
        line(svg, clock(g1), row_y, clock(g2), row_y, color, 4)
        for time, fill in ((g1, "#102536"), (g2, color)):
            node(
                svg,
                "circle",
                cx=clock(time),
                cy=row_y,
                r=5.6,
                fill=fill,
                stroke=color,
                stroke_width=2.4,
            )
        label(svg, clock(g1) - 12, row_y + 6, f"{g1:.1f}", INK, 16, 500, "end")
        label(svg, clock(g2) + 12, row_y + 6, f"{g2:.1f}", INK, 16)
    svg.append(moving)
    line(svg, 38, 516, 1162, 516, "#345164")
    label(svg, 38, 560, f"{summary['duration']:.2f} s", INK, 25, 700)
    label(svg, 139, 559, "mission time", SOFT, 18)
    label(svg, 311, 560, f"{summary['dmin']:.3f} m", INK, 25, 700)
    label(svg, 435, 559, "minimum clearance", SOFT, 18)
    for x, fill, title in ((765, "#102536", "First gate"), (971, "#70e6cf", "Second gate")):
        node(svg, "circle", cx=x, cy=552, r=6, fill=fill, stroke="#70e6cf", stroke_width=2.4)
        label(svg, x + 18, 559, title, INK, 18)
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(svg)
    ET.ElementTree(svg).write(out, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, default=ROOT / "examples/results/full")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/assets/flight.svg")
    render(**vars(parser.parse_args()))
