from __future__ import annotations

from html import escape
from pathlib import Path

from ..storage import atomic_text, read_json, write_json

FIGURES = (
    (
        "Mission outcomes by scenario",
        (4,),
        "Success and collision rates for eight methods across S1–S6.",
    ),
    (
        "Ablations in the mixed scenario",
        (6,),
        "Full CORDON and seventeen variants, evaluated on S6.",
    ),
    (
        "Response and dispatch",
        (7, 11),
        "Time to protection, time to a model directive and routing decisions.",
    ),
    ("Magnitude calibration", (8, 14), "Held-out coverage by class and decoding rule."),
    (
        "Fleet size and computation",
        (12,),
        "Outcomes and computational cost for fleets of four to twenty-four vehicles.",
    ),
    (
        "Clearance and arrival time",
        (4, 5),
        "Minimum separation and arrival times across the six scenarios.",
    ),
    ("Robustness to faults", (9,), "Five disruptions compared with normal operation in S6."),
    (
        "Backbone sensitivity",
        (13,),
        "Outcomes and unconstrained decoding errors by model configuration.",
    ),
    (
        "Sensitivity to risk parameters",
        (14,),
        "A four-by-four grid of quantile tails and conformal miscoverage levels.",
    ),
    (
        "Compiling an intruder record",
        (),
        "Appendix E • Worked example of a magnitude distribution and a bounded ellipsoid.",
    ),
    (
        "Parallel event response",
        (),
        "Appendix E • Illustrative timeline of the analytic hedge and the model response.",
    ),
)
TABLES = (
    "Notation and defaults",
    "Directive merge rules",
    "Scenario definitions",
    "Mission outcomes",
    "Clearance and arrival",
    "Component ablations",
    "Event response",
    "Calibration",
    "Fault injection",
    "Service profiles",
    "Dispatch statistics",
    "Fleet size",
    "Model configurations",
    "Risk parameter sweep",
)
INFO = {
    "reported": (
        "Manuscript figures and tables",
        "Redrawn from the supplied manuscript. Values and error bars reproduce the tabulated means and standard deviations.",
    ),
    "smoke": (
        "Short simulation checks",
        "These short runs check the software. The reduced time limit can end a mission before it reaches the goal, so success rates cannot rank the methods.",
    ),
    "simulation": (
        "Local simulation results",
        "The tables contain completed runs only. A missing value means that an observation was unavailable or the metric did not apply.",
    ),
}
STYLE = """
*{box-sizing:border-box}
:root{font:16px/1.55 system-ui,-apple-system,sans-serif;color:#162d43;background:#f1f5f6}
body{margin:0 auto;padding:30px 24px;max-width:1220px}header{border-radius:15px;background:#102536;
padding:32px 38px;color:white;border-bottom:5px solid #179689}header p{max-width:800px;color:#cce1ea}
small{color:#7ae1d1;font-weight:650;letter-spacing:.09em}
h1{font-size:clamp(25px,4vw,38px);line-height:1.22;margin:16px 0}h2{font-size:22px;margin:30px 0 14px}
a{color:#006c66;text-underline-offset:.18em}header a{color:#83e5d7}a:hover{color:#1d71a4}
nav,.tabular{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(239px,100%),1fr));gap:10px}
nav a,.tabular div,article{border:1px solid #d7e3e7;background:#fff;padding:14px 16px;border-radius:10px}
nav a{font-size:15px;text-decoration:none;display:flex;gap:12px;font-weight:600}
nav a:hover{border-color:#179689}span{color:#607e92;font-variant-numeric:tabular-nums}
.tabular div{font-size:15px}.tabular span{margin-right:10px}
.tabular a,aside a{display:inline-block;font-weight:600;margin-right:14px;font-size:14px}
.tabular a{margin-top:8px}article{margin:20px 0;padding:22px;scroll-margin-top:10px}
article h2{margin:0 0 6px;line-height:1.3}article p{color:#41617a;margin:4px 0 12px}
article img{width:100%;display:block;margin-top:12px}aside{display:flex;align-items:center;flex-wrap:wrap}
aside a:last-child{margin-left:auto;margin-right:0}footer{margin:30px 0}
@media(max-width:650px){body{padding:10px}header,article{padding:17px}small{font-size:11px}article{padding:12px}}
@media print{nav,aside,footer{display:none}header{color:#1b364c;background:white}header a,header p,small{color:inherit}article{break-inside:avoid}}
"""


def gallery(index: dict) -> str:
    title, desc = INFO[index["source"]]
    nav = []
    panels = []
    for n in index["figures"]:
        label, tables, caption = FIGURES[n - 1]
        nav.append(f'<a href="#f{n}"><span>{n:02d}</span>{label}</a>')
        path = f"figures/fig{n:02d}"
        sources = "".join(
            f'<a href="tables/table{k:02d}.md">Table {k}</a>'
            for k in tables
            if k in index["tables"]
        )
        panels.append(
            f'<article id="f{n}"><h2>Figure {n} · {label}</h2><p>{caption}</p>'
            f'<aside><a href="{path}.pdf">PDF</a><a href="{path}.png">PNG</a>{sources}'
            f'<a href="#top">Back to top ↑</a></aside>'
            f'<a href="{path}.png"><img src="{path}.png" alt="{label}. {caption}"></a></article>'
        )
    cells = []
    for n in index["tables"]:
        links = "".join(
            f'<a href="tables/table{n:02d}.{ext}">{label}</a>'
            for ext, label in (("csv", "CSV"), ("md", "Markdown"), ("tex", "LaTeX"))
        )
        cells.append(f"<div><span>{n:02d}</span>{TABLES[n - 1]}<br>{links}</div>")
    tags = ("CORDON", index.get("profile", index["source"]), index.get("backend"))
    category = " &nbsp; / &nbsp; ".join(escape(t.upper()) for t in tags if t)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CORDON · {title}</title><style>{STYLE}</style></head>
<body id="top"><header><small>{category}</small>
<h1>{title}</h1><p>{desc} Figures 10 and 11 illustrate Appendix E.</p>
<b>{len(nav)} figures &nbsp; · &nbsp; {len(cells)} tables</b> &nbsp; · &nbsp; <a href="provenance.json">View provenance</a></header>
<h2>Figures</h2><nav aria-label="Figure index">{"".join(nav)}</nav>
<h2>Data and typesetting</h2><section class="tabular">{"".join(cells)}</section>
{"".join(panels)}<footer>CORDON &nbsp; · &nbsp; <a href="#top">Back to top</a></footer></body></html>"""


def publish(root: Path, *, reported: bool = False):
    from ..reporting.figures import render_figures
    from ..reporting.tables import observed_tables, reported_tables, render_tables

    if reported:
        if (root / "run.json").exists() or (root / "demo.json").exists():
            raise ValueError("Choose a separate --out directory for reported tables")
        tables = reported_tables()
        source = "reported"
        metadata = {"origin": "Supplied manuscript, Tables 1-14"}
    else:
        if not (root / "run.json").exists():
            raise ValueError("No simulation run.json in --out. Run a study first.")
        inputs = read_json(root / "run.json")["inputs"]
        profile = inputs["profile"]["name"]
        source = "smoke" if profile == "smoke" else "simulation"
        metadata = {"profile": profile, "backend": inputs["config"]["model"]["backend"]}
        tables = observed_tables(root)
        if not tables:
            raise ValueError("No completed experimental tables in --out")
    existing = root / "provenance.json"
    if existing.exists() and read_json(existing)["source"] != source:
        raise ValueError("Output already belongs to a different data source")
    tab = render_tables(tables, root / "tables", source)
    figs = render_figures(tables, root / "figures", source)
    index = {
        **metadata,
        "source": source,
        "tables": sorted(tables),
        "figures": sorted(int(p.stem[3:]) for p in figs if p.suffix == ".png"),
        "illustrative": [10, 11],
        "table_rows": {str(n): len(rows) for n, rows in tables.items()},
        "files": [str(p.relative_to(root).as_posix()) for p in tab + figs],
    }
    write_json(existing, index)
    atomic_text(root / "index.html", gallery(index))
    return {
        "source": source,
        "figures": len(index["figures"]),
        "tables": len(tables),
        "index": root / "index.html",
    }
