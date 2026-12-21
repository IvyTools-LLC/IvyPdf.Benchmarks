"""Copy a directory of Markdown files with table-cell formatting removed, so scorers compare content.

Usage:
    python -I normalize_md.py <in_dir> <out_dir>

pymupdf4llm marks bold cells "**3,732**" and joins a cell's lines with "<br>". The EDGAR scorer
reads a figure only from a cell that is a figure, so "**3,732**" counts as text and every bold
total would be scored as lost - formatting, not content. Only lines that are table rows (start
with "|") are touched: emphasis markers are removed and "<br>" becomes a space. Headings and prose
are left alone, because the narrative scorer reads Markdown headings. Applied to every engine's
output alike, so the comparison stays symmetric.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
EMPHASIS = re.compile(r"(\*\*|__|(?<![\w*])\*(?!\s)|(?<!\S)_(?!\s))")


def clean_row(line: str) -> str:
    line = BR.sub(" ", line)
    return EMPHASIS.sub("", line)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    src, dst = Path(argv[0]), Path(argv[1])
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src.glob("*.md")):
        lines = f.read_text(encoding="utf-8").splitlines()
        out = [clean_row(l) if l.lstrip().startswith("|") else l for l in lines]
        (dst / f.name).write_text("\n".join(out) + "\n", encoding="utf-8")
        n += 1
    print(f"normalised {n} file(s) into {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
