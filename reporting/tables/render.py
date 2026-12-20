from __future__ import annotations

from html import escape
from pathlib import Path

from cordon.storage import atomic_text, write_rows

from .catalog import CATALOG, PAPER_ONLY
from .labels import NOTES, SOURCES
from .layout import Cell, Panel, panels_for


def _note(number: int, panels: list[Panel]) -> str:
    cells = [cell for panel in panels for row in panel.rows for cell in row]
    notes = []
    if any("±" in cell.text for cell in cells):
        notes.append("Values are means with SD where available.")
    if any(cell.text == "—" for cell in cells):
        notes.append("A dash indicates an unavailable or inapplicable entry.")
    if any(cell.rank for cell in cells):
        notes.append("Bold and underline mark the best and second distinct means in each column.")
    if number in NOTES:
        notes.append(NOTES[number])
    return " ".join(notes)


def _markdown_cell(cell: Cell) -> str:
    text = escape(cell.text, quote=False).replace("\n", " ")
    for char in ("\\", "|", "*", "_", "[", "]", chr(96)):
        text = text.replace(char, "\\" + char)
    if cell.rank == 1:
        return f"**{text}**"
    if cell.rank == 2:
        return f"<ins>{text}</ins>"
    return text


def _markdown(number: int, source: str, panels: list[Panel]) -> str:
    lines = [
        f"# Table {number} · {CATALOG[number].title}",
        "",
        f"**{SOURCES[source]}** · [CSV](table{number:02d}.csv) · [LaTeX](table{number:02d}.tex)",
        "",
    ]
    for panel in panels:
        if panel.heading:
            lines.extend([f"## {panel.heading}", ""])
        columns = [_markdown_cell(Cell(column)) for column in panel.columns]
        aligns = [":---" if code == "l" else "---:" for code in panel.alignment]
        lines.extend(["| " + " | ".join(columns) + " |", "| " + " | ".join(aligns) + " |"])
        for row in panel.rows:
            lines.append("| " + " | ".join(map(_markdown_cell, row)) + " |")
        lines.append("")
    if note := _note(number, panels):
        lines.append(note)
    return "\n".join(lines).rstrip() + "\n"


_LATEX_ESCAPES = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
        "|": r"\textbar{}",
        "±": r"$\pm$",
        "—": r"\textemdash{}",
        "\n": " ",
    }
)


def _latex_cell(cell: Cell) -> str:
    text = cell.text.translate(_LATEX_ESCAPES)
    if cell.rank == 1:
        return rf"\textbf{{{text}}}"
    if cell.rank == 2:
        return rf"\underline{{{text}}}"
    return text


def _latex_panel(panel: Panel) -> list[str]:
    lines = []
    if panel.heading:
        lines.append(rf"\textbf{{{panel.heading.translate(_LATEX_ESCAPES)}}}\par\smallskip")
    lines.extend(
        [
            r"\sbox{0}{%",
            rf"\begin{{tabular}}{{@{{}}{panel.alignment}@{{}}}}",
            r"\toprule",
            " & ".join(_latex_cell(Cell(c)) for c in panel.columns) + r" \\",
            r"\midrule",
        ]
    )
    for row in panel.rows:
        lines.append(" & ".join(map(_latex_cell, row)) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}}%",
            r"\ifdim\wd0>\linewidth\resizebox{\linewidth}{!}{\usebox{0}}\else\usebox{0}\fi\par",
        ]
    )
    return lines


def _latex(number: int, source: str, panels: list[Panel]) -> str:
    caption = f"{CATALOG[number].title}. {SOURCES[source]} (paper table {number})."
    lines = [
        r"\begin{table*}[tbp]",
        r"\centering",
        rf"\caption{{{caption.translate(_LATEX_ESCAPES)}}}",
        rf"\label{{tab:cordon:{source}:{number:02d}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\smallskip",
    ]
    for index, panel in enumerate(panels):
        if index:
            lines.append(r"\medskip")
        lines.extend(_latex_panel(panel))
    if note := _note(number, panels):
        lines.extend(
            [
                r"\smallskip",
                r"\begin{minipage}{\linewidth}\raggedright\footnotesize",
                note.translate(_LATEX_ESCAPES),
                r"\end{minipage}",
            ]
        )
    lines.append(r"\end{table*}")
    return "\n".join(lines) + "\n"


def render_tables(tables: dict[int, list[dict]], out: Path, source: str) -> list[Path]:
    """Export the supplied observations without imputing missing cells or aggregates."""
    if source not in SOURCES:
        raise ValueError(f"Unknown table source {source!r}; expected one of {tuple(SOURCES)}")
    normalized = {}
    for number, rows in sorted(tables.items()):
        if not rows:
            continue
        if number not in CATALOG:
            raise ValueError(f"Unknown paper table {number}")
        if source != "reported" and number in PAPER_ONLY:
            raise ValueError(f"Table {number} is available only for the reported source")
        if any(row.get("source", source) != source for row in rows):
            raise ValueError(f"Mixed data sources for table {number}")
        normalized[number] = CATALOG[number].normalize(rows)

    paths = []
    for number, rows in normalized.items():
        stem = Path(out) / f"table{number:02d}"
        panels = panels_for(number, rows, source == "reported")
        csv, md, tex = [stem.with_suffix(ext) for ext in (".csv", ".md", ".tex")]
        write_rows(csv, [{"source": source, **row} for row in rows])
        atomic_text(md, _markdown(number, source, panels))
        atomic_text(tex, _latex(number, source, panels))
        paths.extend([csv, md, tex])
    return paths
