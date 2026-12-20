#!/usr/bin/env python3
"""E12: render the 80 Brown et al. methods with the paper's RQ1 main renderer.

  e12_render.py verify   re-render all 552 RQ1 snippets in the RQ1 main condition
                         (Monokai dark, 20 px, wrap 80, line numbers) and compare the
                         SHA-256 of every PNG with the archived grid metadata.
  e12_render.py render   render blinded_inputs/code.json (language java) into images/.

Reads only blinded_inputs/code.json (method id -> source).  Never reads pairs labels,
heldout.csv or the original CSVs.  The renderer module is imported read-only from the
original_archive package and hash-pinned.
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
PKG = Path(_REPRO_ROOT + "/original_archive")
RENDERER = PKG / "code/01_rendering/token_preserving_renderer.py"
FONT = PKG / "code/01_rendering/fonts/DejaVuSansMono.ttf"
GRID = PKG / "data/render_metadata/grid_render_metadata.csv"
SNIPPETS = PKG / "data/snippets/snippets_552_with_human_ratings.csv"
CONDITION = "monokai_dark__fs20__wrap80__lnon"
# RQ1 main condition; tab width, padding and line gap as in prepare_grounded_rendering.py
SETTINGS = dict(style_name="monokai", font_size=20, wrap_column=80, line_numbers=True,
                tab_width=4, image_pad=10, line_gap=6)
csv.field_size_limit(10**9)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_renderer():
    spec = importlib.util.spec_from_file_location("token_preserving_renderer", RENDERER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["token_preserving_renderer"] = module  # needed by @dataclass
    spec.loader.exec_module(module)
    return module


def render(mod, code: str, language: str, out: Path) -> dict:
    s = SETTINGS
    return mod.render_code(code, language, out, FONT, s["style_name"], s["font_size"],
                           s["wrap_column"], line_numbers=s["line_numbers"],
                           tab_width=s["tab_width"], image_pad=s["image_pad"],
                           line_gap=s["line_gap"])


def verify(mod) -> int:
    with open(GRID, newline="", encoding="utf-8") as f:
        grid = {r["rq0_id"]: r for r in csv.DictReader(f) if r["condition"] == CONDITION}
    with open(SNIPPETS, newline="", encoding="utf-8-sig") as f:
        snippets = {r["rq0_id"]: (r["raw_code"], r["language"]) for r in csv.DictReader(f)}
    assert len(grid) == 552 and set(grid) == set(snippets)
    tmp = RUN / "audit/rq1_rerender"
    tmp.mkdir(parents=True, exist_ok=True)
    rows, same = [], 0
    for rid in sorted(grid):
        code, lang = snippets[rid]
        out = tmp / f"{rid}.png"
        layout = render(mod, code, lang, out)
        digest = sha256_file(out)
        ok = digest == grid[rid]["image_sha256"]
        same += ok
        rows.append({"rq0_id": rid, "language": lang, "identical": ok, "rerender_sha256": digest,
                     "archived_sha256": grid[rid]["image_sha256"],
                     "size_match": (str(layout["image_width"]), str(layout["image_height"])) ==
                                   (grid[rid]["image_width"], grid[rid]["image_height"])})
        out.unlink()
    tmp.rmdir()
    with open(RUN / "audit/rq1_rerender_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by_lang = {}
    for r in rows:
        by_lang.setdefault(r["language"], [0, 0])
        by_lang[r["language"]][0] += r["identical"]
        by_lang[r["language"]][1] += 1
    print(f"RQ1 re-render byte-identical {same}/{len(rows)} by language {by_lang}")
    return 0 if same == len(rows) else 1


def render_all(mod) -> int:
    code = json.loads((RUN / "blinded_inputs/code.json").read_text())
    assert len(code) == 80
    out_dir = RUN / "images"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for mid in sorted(code):
        out = out_dir / f"{mid}.png"
        layout = render(mod, code[mid], "java", out)
        norm = mod.normalize_code(code[mid])
        rows.append({"method": mid, **layout,
                     "source_chars": len(norm), "max_line_chars": max(len(l.expandtabs(4)) for l in norm.split("\n")),
                     "source_sha256": hashlib.sha256(norm.encode()).hexdigest(),
                     "image_sha256": sha256_file(out),
                     "image_path": str(out)})
    with open(RUN / "images/images.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"rendered {len(rows)} images; continuation rows in "
          f"{sum(r['continuation_rows'] > 0 for r in rows)} methods; "
          f"height {min(r['image_height'] for r in rows)}-{max(r['image_height'] for r in rows)} px; "
          f"width {sorted(set(r['image_width'] for r in rows))}")
    return 0


def main() -> int:
    mod = load_renderer()
    print(json.dumps({"renderer": str(RENDERER), "renderer_sha256": sha256_file(RENDERER),
                      "font_sha256": sha256_file(FONT), "settings": SETTINGS,
                      "python": sys.version.split()[0],
                      "pygments": __import__("pygments").__version__,
                      "pillow": __import__("PIL").__version__}))
    if sys.argv[1] == "verify":
        return verify(mod)
    if sys.argv[1] == "render":
        return render_all(mod)
    raise SystemExit("usage: e12_render.py verify|render")


if __name__ == "__main__":
    raise SystemExit(main())
