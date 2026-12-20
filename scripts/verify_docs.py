"""Verify the documentation, diagrams and browser entry points without a network."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$")
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)]+)\)")
NON_ENGLISH = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]")


@dataclass
class Page:
    path: Path
    anchors: set[str] = field(default_factory=set)
    links: list[tuple[int, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def report(self, line: int, message: str) -> None:
        self.errors.append(f"{self.path.relative_to(ROOT)}:{line}: {message}")

    def markdown(self, source: str) -> None:
        names: Counter[str] = Counter()
        marker = ""
        opened_at = 0
        for line, value in enumerate(source.splitlines(), 1):
            if marker:
                if value.strip().startswith(marker) and not value.strip().strip(marker[0]):
                    marker = ""
                continue
            if match := FENCE.match(value):
                marker = match.group(1)
                opened_at = line
                continue
            if heading := HEADING.match(value):
                name = re.sub(r"[^\w -]", "", heading.group(1).lower()).replace(" ", "-")
                self.anchors.add(name if not names[name] else f"{name}-{names[name]}")
                names[name] += 1
            for image, label, target in LINK.findall(value):
                if image and not label.strip():
                    self.report(line, "image has no text alternative")
                self.links.append((line, target))
        if marker:
            self.report(opened_at, "unclosed code fence")

    def check_links(self, pages: dict[Path, Page]) -> None:
        for line, target in self.links:
            url = urlsplit(target)
            if url.scheme in {"https", "http", "mailto", "data"}:
                continue
            if url.scheme or url.netloc or url.path.startswith("/"):
                self.report(line, f"non-portable link {target}")
                continue
            path = (self.path.parent / unquote(url.path)).resolve() if url.path else self.path
            if not path.is_relative_to(ROOT) or not path.exists():
                self.report(line, f"missing local target {target}")
            elif (
                path in pages and url.fragment and unquote(url.fragment) not in pages[path].anchors
            ):
                self.report(line, f"unknown anchor {target}")


class BrowserPage(HTMLParser):
    def __init__(self, page: Page):
        super().__init__()
        self.page = page
        self.language = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        line = self.getpos()[0]
        if tag == "html":
            self.language = values.get("lang") or ""
        if tag == "img" and not values.get("alt"):
            self.page.report(line, "image has no text alternative")
        if anchor := values.get("id"):
            if anchor in self.page.anchors:
                self.page.report(line, f"duplicate id {anchor}")
            self.page.anchors.add(anchor)
        for key in ("href", "src"):
            if target := values.get(key):
                self.page.links.append((line, target))


def main() -> None:
    sources = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "cordon/resources/replay.html"]
    for folder in ("docs", "examples"):
        for pattern in ("*.md", "*.html", "*.svg"):
            sources.extend(sorted((ROOT / folder).rglob(pattern)))
    pages = {source: Page(source) for source in sources}
    for source, page in pages.items():
        text = source.read_text(encoding="utf-8")
        if match := NON_ENGLISH.search(text):
            page.report(text.count("\n", 0, match.start()) + 1, "check English localization")
        if source.suffix == ".md":
            page.markdown(text)
        elif source.suffix == ".html":
            parser = BrowserPage(page)
            parser.feed(text)
            parser.close()
            if parser.language != "en":
                page.report(1, "expected English document language")
        else:
            root = ElementTree.fromstring(text)
            if not root.tag.endswith("}svg") or "viewBox" not in root.attrib:
                page.report(1, "expected scalable SVG with a viewBox")
    for page in pages.values():
        page.check_links(pages)
    errors = [issue for page in pages.values() for issue in page.errors]
    if errors:
        raise SystemExit("\n".join(errors))
    links = sum(len(page.links) for page in pages.values())
    print(f"Verified {len(pages)} documentation files and {links} references.")


if __name__ == "__main__":
    main()
