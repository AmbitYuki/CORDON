from __future__ import annotations

from collections import Counter, defaultdict
from statistics import fmean
from ..experiments.episode import Episode


def event_rows(episode: Episode):
    rows = {}
    by_job = {}
    for item in episode.events:
        tag = item["type"]
        eid = item.get("event_id")
        if tag == "event":
            rows[eid] = {
                k: item.get(k)
                for k in (
                    "event_id",
                    "kind",
                    "entity_class",
                    "time",
                    "subject",
                    "object",
                    "ttc",
                    "dmin_m",
                    "endpoint",
                )
            }
            rows[eid].update(
                budget_ms=1000 * (item["deadline"] - item["time"]),
                protect_ms=None,
                control_read_ms=None,
                model_ms=None,
                first_source=None,
                missed=None,
            )
        elif tag == "dispatch" and eid is not None:
            by_job[item["job_id"]] = eid
        elif tag == "reply" and item["job_id"] in by_job:
            row = rows[by_job[item["job_id"]]]
            row["missed"] = item["missed"] or not item["accepted"]
        elif tag == "event_result" and eid in rows:
            rows[eid]["missed"] = item["missed"]
        elif tag == "protection":
            row = rows[eid]
            delay = 1000 * item["latency"]
            if row["protect_ms"] is None or delay < row["protect_ms"]:
                row["protect_ms"] = delay
                row["control_read_ms"] = 1000 * (item["read_at"] - row["time"])
                row["first_source"] = item["source"]
            if item["source"] != "hedge" and (row["model_ms"] is None or delay < row["model_ms"]):
                row["model_ms"] = delay
    return list(rows.values())


def event_table(rows: list[dict]):
    groups = defaultdict(list)
    for row in rows:
        groups[row["kind"]].append(row)
    result = []
    for label, items in sorted(groups.items()):
        routing = Counter(item["endpoint"] for item in items)
        cell = {
            "kind": label,
            "n": len(items),
            "remote": routing["remote"],
            "local": routing["local"],
            "onboard": routing["onboard"],
            "deliberative": routing["deliberative"],
            "not_dispatched": routing[None],
            "unprotected": sum(i["protect_ms"] is None for i in items),
        }
        for field in ("budget_ms", "protect_ms", "control_read_ms", "model_ms"):
            values = [item[field] for item in items if item[field] is not None]
            cell[field] = fmean(values) if values else None
        result.append(cell)
    return result
