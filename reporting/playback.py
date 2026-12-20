from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import numpy as np

from ..experiments.episode import Episode
from ..storage import atomic_text, dump_json, write_rows
from .events import event_rows, event_table


def _map(ep: Episode) -> dict:
    features = {}
    for key, obj in ep.metadata["entities"].items():
        if obj["kind"] == "uav":
            continue
        eig, vectors = np.linalg.eigh(np.asarray(obj["extent"])[:2, :2])
        features[key] = {
            "kind": obj["kind"],
            "normal": obj["normal"],
            "diameter": obj["aperture"],
            "rx": float(np.sqrt(eig[0])),
            "ry": float(np.sqrt(eig[1])),
            "angle": float(np.arctan2(vectors[1, 0], vectors[0, 0])),
        }
    return features


def _slim(frame):
    def rounded(x):
        return round(float(x), 4) if np.isfinite(float(x)) else None

    return {
        "time": round(frame["t"], 5),
        "p": {k: [rounded(x) for x in v] for k, v in frame["p"].items()},
        "clearance": rounded(frame["clearance"]),
        "pilots": {
            key: {
                "phase": pilot["phase"],
                "cap": rounded(pilot["speed_cap"]),
                "filter": pilot["filter"],
                "plan": pilot["plan"],
                "h": rounded(pilot["h"]),
                "correction": rounded(pilot["correction"]),
                "slack": rounded(pilot["max_slack"]),
                "target": [rounded(x) for x in pilot["target"]],
            }
            for key, pilot in frame["pilots"].items()
        },
    }


def export_reports(episode: Episode, folder: Path):
    events = event_rows(episode)
    write_rows(folder / "event_details.csv", events)
    write_rows(folder / "event_summary.csv", event_table(events))
    data = {
        "summary": episode.summary,
        "goals": episode.metadata["goals"],
        "agents": episode.metadata["agents"],
        "features": _map(episode),
        "events": events,
        "frames": [_slim(row) for row in episode.frames],
    }
    template = (files("cordon.resources") / "replay.html").read_text(encoding="utf-8")
    payload = (
        dump_json(data).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    atomic_text(folder / "replay.html", template.replace("__FLIGHT_RECORDS__", payload))
    from .plots import episode_figure

    episode_figure(episode, folder / "flight.png")
