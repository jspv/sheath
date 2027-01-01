"""Links between the README, the docs and the changelog lead somewhere."""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
HOSTED = "https://github.com/jspv/sheath/blob/main/"
PAGES = [README, REPO / "CHANGELOG.md", REPO / "evals" / "README-screen.md",
         *sorted((REPO / "docs").glob("*.md"))]


def prose(page):
    """The text of a page without its code blocks."""
    return re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.M | re.S)


def links(page):
    return re.findall(r"\]\(([^)\s]+)\)", prose(page))


def anchors(page):
    """The anchors GitHub gives the headings of a page."""
    found = set()
    for heading in re.findall(r"^#+ (.+)$", prose(page), re.M):
        text = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", heading)
        found.add(re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-"))
    return found


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(REPO).as_posix())
def test_links_lead_somewhere(page):
    broken = []
    for link in links(page):
        local = REPO / link.removeprefix(HOSTED) if link.startswith(HOSTED) else None
        if local is None and re.match(r"[a-z]+:", link):
            continue      # another site
        path, _, anchor = str(local or link).partition("#")
        target = page if not path else (page.parent / path).resolve()
        if not target.exists() or (
                anchor and target.suffix == ".md" and anchor not in anchors(target)):
            broken.append(link)
    assert not broken


def test_readme_links_work_on_pypi():
    """PyPI shows the README without the repository, so a relative link is dead there."""
    assert [link for link in links(README) if not link.startswith(("https://", "#"))] == []
