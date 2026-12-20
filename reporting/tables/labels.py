from __future__ import annotations

SOURCES = {
    "reported": "Paper-reported data",
    "simulation": "Simulation results",
    "smoke": "Smoke test only",
}

COLUMNS = {
    "n": "UAVs",
    "scenario": "ID",
    "variant": "Method",
    "kind": "Event",
    "alpha": "Alpha / epsilon",
    "sr_pct": "SR (%)",
    "cr_pct": "CR (%)",
    "dmin_m": "Clearance (m)",
    "goal_s": "Goal time (s)",
    "pi_pct": "PI (%)",
    "dmr_pct": "DMR (%)",
    "fv": "FV",
    "coverage_pct": "Coverage (%)",
    "mean_magnitude": "Mean magnitude",
    "mean_ratio": "Mean ratio",
    "q_hat": "Factor",
    "prompt_tokens": "Input tokens",
    "output_tokens": "Output tokens",
    "median_ms": "Median (ms)",
    "p95_ms": "P95 (ms)",
    "tokens_s": "Tokens/s",
    "deadline_ms": "Deadline (ms)",
    "remote_pct": "Remote (%)",
    "onboard_pct": "Onboard (%)",
    "deliberative_pct": "Deliberative (%)",
    "hedge_pct": "Hedge (%)",
    "calls": "Calls",
    "plan_ms": "Plan (ms)",
    "filter_ms": "Filter (ms)",
    "invalid_pct": "Invalid (%)",
    "backbone": "Deliberative / reflex",
}

METRIC_TITLES = {
    "sr_pct": "Success rate (%)",
    "cr_pct": "Collision rate (%)",
    "dmin_m": "Minimum clearance (m)",
    "goal_s": "Time to goal (s)",
    "protection_ms": "Time to protection (ms)",
    "model_ms": "Time to a model directive (ms)",
    "coverage_pct": "Empirical coverage (%)",
    "pi_pct": "Path inefficiency (%)",
}

METHODS = {
    "mpc_cbf": "MPC-CBF",
    "gcbf_plus": "GCBF+",
    "macpo": "MACPO",
    "llm_waypoints": "LLM-Waypoints",
    "semfilter_llm": "SemFilter-LLM",
    "uavgent": "UAVGENT",
    "llm2swarm": "LLM2Swarm",
    "cordon": "CORDON",
    "hedge_only": "Floor + hedge only",
    "no_dominance": "No floor dominance",
    "no_filter": "No floor filter",
    "no_floor": "No safety floor",
    "quantile": "No conformal correction",
    "mode": "Mode decoding",
    "no_grammar": "No grammar constraint",
    "no_ladder": "No feasibility ladder",
    "no_salience": "No salience selection",
    "no_hedge": "No hedge",
    "no_reflex": "No reflex tier",
    "no_deliberation": "No deliberative tier",
    "fixed_dispatch": "Fixed dispatch",
    "lww": "Last writer wins",
    "no_reanchor": "No re-anchoring",
    "no_decay": "No authority decay",
    "no_onboard": "No onboard reflex",
}

DIMENSIONS = {
    "scenario": {
        "S1": "S1 Static",
        "S2": "S2 Traffic",
        "S3": "S3 Intruder",
        "S4": "S4 Gates",
        "S5": "S5 Gust",
        "S6": "S6 Mixed",
    },
    "variant": METHODS,
    "endpoint": {
        **METHODS,
        "deliberative": "Deliberative",
        "remote": "Remote reflex",
        "onboard": "Onboard reflex",
        "hedge": "Hedge",
    },
    "kind": {
        "gust_entry": "Gust entry",
        "intruder": "Intruder",
        "cut_in": "Cut-in",
        "gate_queue": "Gate queue",
        "link_loss": "Link loss",
        "building": "Building",
        "ground": "Ground vehicle",
        "gate": "Gate",
        "gust": "Gust zone",
        "uav": "UAV",
        "overall": "Overall",
    },
    "fault": {
        "none": "None",
        "shrink": "Shrink",
        "inject": "Inject",
        "corrupt": "Corrupt",
        "latency": "Latency",
        "outage": "Outage",
    },
    "mode": {
        "mode": "Mode decoding",
        "quantile": "Quantile decoding",
        "conformal": "Quantile decoding with conformal correction",
    },
}

NOTES = {
    2: "LWW selects the most recent write.",
    3: "Entity counts are per scene. Speeds are in m/s and accelerations in m/s squared.",
    5: "Goal time is conditional on success.",
    6: "SR and CR measure success and collision rates. PI measures path inefficiency. "
    "DMR measures missed deadlines for model directives. FV counts floor violations per episode.",
    7: "Protection can precede the first active model directive.",
    8: "A mean ratio above one indicates larger buffers than the oracle. "
    "The conformal factor is dimensionless.",
    10: "Reliability entries are fractions on a scale from zero to one.",
    11: "Shares are percentages of events dispatched to each endpoint.",
    12: "SR and CR measure success and collision rates. Calls are counted per episode.",
    13: "SR and CR measure success and collision rates. DMR measures deadline misses. "
    "Invalid measures grammar failures in unconstrained decoding.",
    14: "Alpha controls conformal miscoverage. Epsilon sets the quantile tail probability.",
}


def dimension_label(field: str, value: object, table: int) -> str:
    if value is None:
        return "—"
    if field in {"alpha", "epsilon"}:
        return f"{value:.2f}" if round(value, 2) == value else f"{value:g}"
    if field in {"scenario", "kind", "fault"} and value == "avg":
        return "Average"
    if table == 3 and field == "scenario":
        return str(value)
    return DIMENSIONS.get(field, {}).get(value, str(value))
