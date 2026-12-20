from __future__ import annotations

import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

STYLE = """
*{box-sizing:border-box}
:root{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
color:#172f49;background:#edf3f5;font-size:16px}
body{margin:auto;line-height:1.68}
main{margin:24px auto 70px;max-width:1140px;background:white;border:1px solid #dce6eb;border-radius:18px;
box-shadow:0 10px 40px #12334908;overflow:hidden}
header{background:#132f4a;color:#f4faff;display:flex;align-items:center;justify-content:space-between;
padding:20px 6%;letter-spacing:1.6px;font-size:13px;border-bottom:4px solid #18b69d}
header b{color:#79e1cf}
section{padding:0 6% 38px}
h1{font-size:clamp(25px,3vw,37px);line-height:1.35;margin:40px 0 12px;letter-spacing:-.6px}
h2{border-top:1px solid #dae5e9;padding-top:36px;margin-top:44px;line-height:1.45;letter-spacing:-.35px}
h3{margin-top:28px}
section>h1{font-size:clamp(38px,6vw,60px);letter-spacing:-2px;margin:30px 0 0}section>h1+p{color:#056e64;font-size:clamp(18px,2vw,23px);line-height:1.45;margin:0 0 18px}section>h1+p strong{color:#27475c}section>h1+p+p{padding-bottom:18px;border-bottom:1px solid #dce6ea}
p,li{color:#35536a}
b,strong{color:#163f57}
p strong{color:#07685e}
img{width:100%;display:block;border:1px solid #d9e6e9;border-radius:10px;
margin:26px auto 20px;box-shadow:0 4px 16px #25445708}
a,a:visited,button{color:#006d65;text-decoration:none}
button{font:inherit;background:none;border:none;cursor:pointer;padding:0;border-bottom:1px dotted #579d92}
a:hover,button:hover{color:#1d589c;text-decoration:underline}
pre{background:#102b43;color:#daf5ef;padding:17px 20px;overflow:auto;border-radius:9px;line-height:1.65;font-size:14px}
code{font: .92em/1.65 "SFMono-Regular",Consolas,monospace;overflow-wrap:anywhere;color:#1d506a;
background:#eff5f7;border-radius:4px;padding:.12em .25em}
pre code{color:inherit;background:none;font-size:inherit;padding:0}
.table{overflow-x:auto;border-radius:9px;border:1px solid #dce6ea;margin:20px 0}
table{border-spacing:0;width:100%;text-align:left;min-width:580px;font-size:14px}
td,th{padding:11px 14px;vertical-align:top;border-bottom:1px solid #e2ebee}
tr:nth-child(even){background:#f6fafb}
tr:last-child td{border-bottom:0}th{background:#e4f2f0;color:#0b574f}
td:first-child{font-weight:600;min-width:116px}
footer{padding:18px 6%;font-size:14px;color:#5c768a;border-top:1px solid #dae6ea}
dialog{max-width:min(1100px,96vw);width:100%;padding:0;border:1px solid #d3e1e5;border-radius:16px;color:#18364b}
dialog::backdrop{background:rgba(7,28,47,.55)}
dialog aside{display:flex;align-items:center;justify-content:space-between;gap:14px;padding:14px 24px;background:#ecf6f4}
dialog aside code{color:#095e54}dialog aside button{white-space:nowrap}#content{padding:0 24px 22px;max-height:78vh;overflow:auto}
#content pre{white-space:pre-wrap;overflow-wrap:anywhere}
.eq{overflow:auto;background:#f6f9fa;border-radius:8px;padding:15px;margin:12px 0}.eq math{min-width:max-content}
.diagram img{max-height:605px;object-fit:contain}.diagram{max-width:970px;margin:auto}.diagram summary{color:#067765;cursor:pointer}iframe{width:100%;height:71vh;border:0}button{text-align:inherit}a,li,p,td,button{overflow-wrap:anywhere}
.return{display:inline-block;float:right}
@media(max-width:700px){main{border:0;border-radius:0;margin:0}section{padding:0 5% 30px}
h1{margin-top:22px}header{letter-spacing:0;font-size:12px}p{font-size:15px}h2{margin-top:30px;padding-top:25px}}
@media print{main{box-shadow:none;border:none;margin:0}header{background:white;color:#132f4a}tr,pre,img{break-inside:avoid}
pre{white-space:pre-wrap;color:#152f49;background:#f0f5f6}h2{break-after:avoid}}
"""

SCRIPT = """
const files = JSON.parse(document.getElementById("resources").textContent);
const overlay = document.querySelector("dialog");
const target = document.querySelector("#content");
const back = document.getElementById("back");
const nav = [];
function show(key,fragment="",scroll=0){
  const item=files[key];
  document.getElementById("filename").textContent=key;
  target.replaceChildren();
  back.hidden=nav.length===0;
  if(item.kind==="markdown")target.innerHTML=item.text;
  else if(item.kind==="replay"){
    const frame=document.createElement("iframe");
    frame.setAttribute("sandbox","allow-scripts");
    frame.title="Archived flight replay";
    frame.srcdoc=item.text;
    target.appendChild(frame);
  }else if(item.kind==="picture"){
    const image=document.createElement("img");image.src=item.text;
    image.alt=key;target.appendChild(image);
  }else{
    const para=document.createElement("p");para.textContent=item.message;
    target.appendChild(para);
    if(item.text){const code=document.createElement("pre");code.textContent=item.text;target.appendChild(code)}
  }
  if(!overlay.open)overlay.showModal();
  target.scrollTop=scroll;
  if(fragment)target.querySelector("#"+CSS.escape(fragment))?.scrollIntoView();
}
document.addEventListener("click",event=>{
  const trigger=event.target.closest("[data-file]");
  if(!trigger)return;
  if(overlay.open)nav.push([document.getElementById("filename").textContent,"",target.scrollTop]);
  show(trigger.dataset.file,trigger.dataset.fragment||"");
});
back.addEventListener("click",()=>{if(nav.length)show(...nav.pop())});
overlay.addEventListener("close",()=>{nav.length=0;target.replaceChildren()});
overlay.addEventListener("click",e=>{if(e.target===overlay)overlay.close()});
"""


def picture(path: Path) -> str:
    mime = {".svg": "image/svg+xml", ".png": "image/png"}[path.suffix]
    return f"data:{mime};base64," + b64encode(path.read_bytes()).decode("ascii")


def flowchart(text: str) -> str | None:
    from shutil import which
    from subprocess import run
    from textwrap import fill

    dot = which("dot")
    if not dot or not text.startswith("flowchart TD"):
        return None
    nodes = {}
    edges = []
    for line in text.strip().splitlines()[1:]:
        for key, shape, description in re.findall(r'(\w+)([\[{])"([^"]+)"[\]}]', line):
            nodes[key] = (shape, description)
        stripped = re.sub(r'[\[{]"[^"]+"[\]}]', "", line)
        match = re.fullmatch(r"\s*(\w+)\s*-->(?:\|([^|]+)\|)?\s*(\w+)\s*", stripped)
        if not match:
            return None
        edges.append(match.groups())
    graph = [
        "digraph G {",
        'graph [bgcolor="transparent",pad=0.12,nodesep=0.30,ranksep=0.35]',
        'node [shape=box,style="rounded,filled",color="#9ebdcb",fillcolor="#eaf3f7",fontname="DejaVu Sans",fontsize=12,fontcolor="#163452",margin="0.14,0.09"]',
        'edge [color="#637e97",fontname="DejaVu Sans",fontsize=10,arrowsize=0.67,fontcolor="#43627a"]',
    ]
    for key, (shape, label) in nodes.items():
        decision = ',shape=diamond,fillcolor="#e5f5ee",color="#138575"' if shape == "{" else ""
        graph.append(f"{key} [label={json.dumps(fill(label, 25))}{decision}]")
    for src, label, dst in edges:
        graph.append(f"{src} -> {dst} [label={json.dumps(label or '')}]")
    graph.append("}")
    result = run(
        [dot, "-Tsvg"], input="\n".join(graph).encode(), capture_output=True, timeout=10, check=True
    )
    diagram = result.stdout.decode()
    diagram = re.sub(r"<!--.*?-->", "", diagram[diagram.index("<svg") :], flags=re.S)
    encoded = b64encode(diagram.encode()).decode("ascii")
    return f'<figure class="diagram"><img src="data:image/svg+xml;base64,{encoded}" alt="Process diagram"><details><summary>Diagram source</summary><pre>{escape(text)}</pre></details></figure>'


def elements(text: str):
    from latex2mathml.converter import convert

    slots = {}
    pattern = re.compile(r"^```.*?^```[ \t]*$|`[^`\n]*`|\$\$.*?\$\$|\$[^\n$]+\$", re.M | re.S)

    def replace(match):
        raw = match[0]
        if raw.startswith("```mermaid\n"):
            rendered = flowchart(raw.split("\n", 1)[1][:-3])
            if not rendered:
                return raw
        elif raw.startswith("`"):
            return raw
        else:
            block = raw.startswith("$$")
            size = 2 if block else 1
            eq = raw[size:-size].strip()
            rendered = convert(eq, display="block" if block else "inline")
            if block:
                rendered = '<div class="eq">' + rendered + "</div>"
        key = f"CORDONELEMENT{len(slots):05d}END"
        slots[key] = rendered
        return key

    return pattern.sub(replace, text), slots


def build(out: Path):
    import markdown
    from markdown.extensions.toc import slugify_unicode

    entries = {}

    def render(path: Path):
        text, slots = elements(path.read_text(encoding="utf-8"))
        page = markdown.markdown(
            text,
            extensions=["tables", "fenced_code", "sane_lists", "toc"],
            extension_configs={"toc": {"slugify": slugify_unicode}},
        )

        def asset(match):
            source = (path.parent / match[1]).resolve()
            source.relative_to(ROOT)
            return f'src="{picture(source)}"'

        def crossref(match):
            href, label = match.groups()
            if href.startswith(("https://", "http://")) or (
                href.startswith("#") and path == ROOT / "README.md"
            ):
                return match[0]
            name, _, fragment = href.partition("#")
            target = (path.parent / name).resolve() if name else path
            key = target.relative_to(ROOT).as_posix()
            if target == ROOT / "README.md":
                return f"<button onclick=\"this.closest('dialog').close()\">{label}</button>"
            if not target.exists():
                raise FileNotFoundError(key)
            if key not in entries:
                entries[key] = {}
                if target.suffix == ".md":
                    entries[key] = {"kind": "markdown", "text": render(target)}
                elif target.is_dir():
                    entries[key] = {
                        "kind": "directory",
                        "message": "Directory in the repository. Open the extracted project for the full files.",
                        "text": "\n".join(
                            sorted(
                                i.name + ("/" if i.is_dir() else "")
                                for i in target.iterdir()
                                if i.name != "__pycache__" and i.suffix != ".pt"
                            )
                        ),
                    }
                elif target.suffix in {
                    ".json",
                    ".jsonl",
                    ".csv",
                    ".py",
                    ".toml",
                    ".txt",
                    ".yml",
                    ".tex",
                }:
                    body = target.read_text(encoding="utf-8")
                    message = (
                        "Preview of the first 85,000 characters."
                        if len(body) > 85000
                        else "File from the repository."
                    )
                    entries[key] = {"kind": "text", "message": message, "text": body[:85000]}
                elif target.suffix in {".svg", ".png"}:
                    entries[key] = {"kind": "picture", "text": picture(target)}
                elif target.name == "replay.html":
                    entries[key] = {"kind": "replay", "text": target.read_text(encoding="utf-8")}
                else:
                    entries[key] = {
                        "kind": "path",
                        "message": "Open this path in the extracted repository to view the complete file and its local resources.",
                        "text": "",
                    }
            return f'<button data-file="{escape(key)}" data-fragment="{escape(fragment)}">{label}</button>'

        page = re.sub(r'src="([^"]+)"', asset, page)
        page = re.sub(r'<a href="([^"]+)">(.*?)</a>', crossref, page, flags=re.S)
        for key, value in slots.items():
            page = page.replace(f"<p>{key}</p>", value).replace(key, value)
        return page.replace("<table>", '<div class="table"><table>').replace(
            "</table>", "</table></div>"
        )

    content = render(ROOT / "README.md")
    data = json.dumps(entries, ensure_ascii=False).replace("<", r"\u003c")
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CORDON · Research artifact</title><style>{STYLE}</style></head>
<body id="top"><main><header><b>CORDON &nbsp; / &nbsp; 2.0</b><span>RESEARCH ARTIFACT &nbsp; · &nbsp; OFFLINE EDITION</span></header>
<section>{content}</section><footer><a class="return" href="#top">Back to top ↑</a>Follow the links to explore the documentation, data, and flight replay.</footer></main>
<dialog aria-labelledby="filename"><aside><button type="button" id="back" hidden>← Back</button><code id="filename"></code><form method="dialog"><button>Close ✕</button></form></aside><div id="content"></div></dialog>
<script id="resources" type="application/json">{data}</script><script>{SCRIPT}</script></body></html>"""
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Export a portable illustrated README with packaged data previews"
    )
    p.add_argument("--out", type=Path, default=Path("runs/README.html"))
    build(p.parse_args().out)
