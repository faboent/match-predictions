"""Assemble the static site (for GitHub Pages) into ./site from the frontend and the generated JSON."""
from __future__ import annotations

import shutil

from data import ROOT

SITE = ROOT / "site"


def build() -> None:
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "data").mkdir(parents=True)
    html = (ROOT / "frontend" / "index.html").read_text()
    assert "window.STATIC_SITE = false;" in html
    (SITE / "index.html").write_text(html.replace("window.STATIC_SITE = false;", "window.STATIC_SITE = true;"))
    for src, dst in [("predictions.json", "football.json"), ("basketball.json", "basketball.json")]:
        p = ROOT / "data" / src
        if p.exists():
            shutil.copy(p, SITE / "data" / dst)
    (SITE / ".nojekyll").write_text("")
    print("built", SITE, [f.name for f in (SITE / "data").iterdir()])


if __name__ == "__main__":
    build()
