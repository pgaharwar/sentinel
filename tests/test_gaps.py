"""docs/GAPS.md and the `GAP Gn` markers in the code must agree, so the list stays honest."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
MARKER = re.compile(r"GAP (G\d+)\b")
SEARCHED = ["src/**/*.py", "src/**/*.sql", "scripts/*.py", "docker-compose.yml"]


def open_gaps() -> set[str]:
    """Ids in the "Open" table of docs/GAPS.md."""
    text = (ROOT / "docs" / "GAPS.md").read_text(encoding="utf-8")
    open_section = text.split("## Open", 1)[1].split("\n## ", 1)[0]
    return set(re.findall(r"^\| (G\d+) \|", open_section, flags=re.MULTILINE))


def markers() -> dict[str, list[str]]:
    """Gap id -> the files that mention it in a GAP marker."""
    found: dict[str, list[str]] = {}
    for pattern in SEARCHED:
        for path in ROOT.glob(pattern):
            for gap in MARKER.findall(path.read_text(encoding="utf-8")):
                found.setdefault(gap, []).append(str(path.relative_to(ROOT)))
    return found


def test_every_marker_names_an_open_gap() -> None:
    unknown = {gap: files for gap, files in markers().items() if gap not in open_gaps()}
    assert not unknown, f"markers for gaps not open in docs/GAPS.md: {unknown}"


def test_every_open_gap_is_marked_in_the_code() -> None:
    unmarked = open_gaps() - set(markers())
    assert not unmarked, f"open gaps with no `GAP Gn` marker in the code: {sorted(unmarked)}"
