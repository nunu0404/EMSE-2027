#!/usr/bin/env python3
"""E10: separate glyph cues from layout cues.

Re-renders the 552 RQ2 snippets with the RQ2 baseline renderer settings (Monokai dark, 20 px,
wrap 80, line numbers on, tab 4, pad 10, line gap 6) in three ways:

  identity  the renderer's own cells, unchanged.  Every PNG must be byte-identical to the
            package baseline image (grid metadata sha256); this proves that the hook below
            does not change anything else.
  mask      every non-whitespace character cell is replaced by U+25A0 (BLACK SQUARE, in
            DejaVu Sans Mono, advance 12 px = the grid cell).  Colour of every cell is kept.
  shuffle   inside each logical source line, the non-whitespace characters are permuted with
            random.Random("E10|<rq0_id>|<line index>"); whitespace cells and the colour of every
            cell position stay where they were.

The hook wraps token_preserving_renderer.tokenized_lines (called by render_code for the
layout and for the line count), after tab expansion and before wrapping, so line lengths,
wrap points, indentation, blank lines, line numbers, canvas size and colours are unchanged.
Line numbers are drawn by render_code from the line count and are not touched.

Automatic checks (all must hold, otherwise exit 1 without the OK marker):
  identity: 552/552 byte-identical to the package baseline images.
  mask/shuffle vs identity, per snippet: same layout record (width, height, source lines,
    visual rows, continuation rows, char width, row height); per logical line the same
    length, the same whitespace positions and the same colour per position; shuffle keeps
    the multiset of characters per line; mask has only U+25A0 in non-whitespace cells.
  rendered pixels: same image size as the package baseline; the line-number gutter (x <
    pad + gutter width) is pixel-identical to the baseline image; in the mask image a grid
    cell has ink exactly when the source cell is non-whitespace.

Reads only rq0_id, language and raw_code of the snippets file.  Prints E10_RENDER_OK.
usage: e10_render.py
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root

import csv
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
PKG = Path(_REPRO_ROOT + "/original_archive")
RENDERER = PKG / "code/01_rendering/token_preserving_renderer.py"
RENDERER_SHA = "a10adafec4f7ffe23cd674f25ccd7ec5b42cd411055e71c56fc0b96ae5fc0027"
FONT = PKG / "code/01_rendering/fonts/DejaVuSansMono.ttf"
FONT_SHA = "39c29931201f08dd89fdba4129c76288e6baeecf7c94fe4f6a757f2b50718b1b"
GRID = PKG / "data/render_metadata/grid_render_metadata.csv"
SNIPPETS = PKG / "data/snippets/snippets_552_with_human_ratings.csv"
BASE = "monokai_dark__fs20__wrap80__lnon"
BASE_DIR = PKG / "images/rq2_rendering_grid" / BASE
SETTINGS = dict(style_name="monokai", font_size=20, wrap_column=80, line_numbers=True,
                tab_width=4, image_pad=10, line_gap=6)
MASK = "\u25a0"
LAYOUT_KEYS = ["image_width", "image_height", "source_lines", "visual_rows", "continuation_rows",
               "char_width", "glyph_height", "row_height", "background"]
csv.field_size_limit(10**9)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_renderer():
    assert sha256_file(RENDERER) == RENDERER_SHA, "renderer drift"
    assert sha256_file(FONT) == FONT_SHA, "font drift"
    spec = importlib.util.spec_from_file_location("token_preserving_renderer", RENDERER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["token_preserving_renderer"] = module  # needed by @dataclass
    spec.loader.exec_module(module)
    return module


class Hook:
    """Replaces mod.tokenized_lines; mode and snippet id are set before each render."""

    def __init__(self, mod):
        self.mod, self.orig = mod, mod.tokenized_lines
        self.mode, self.rid, self.last = "identity", None, None
        mod.tokenized_lines = self

    def __call__(self, code, language, style_name, tab_width=4):
        lines = self.orig(code, language, style_name, tab_width)
        self.last = transform(self.mod.Cell, lines, self.mode, self.rid)
        return self.last


def transform(Cell, lines, mode, rid):
    out = []
    for li, cells in enumerate(lines):
        cells = list(cells)
        if mode == "identity":
            out.append(cells)
        elif mode == "mask":
            out.append([c if c.char.isspace() else Cell(MASK, c.color) for c in cells])
        elif mode == "shuffle":
            pos = [k for k, c in enumerate(cells) if not c.char.isspace()]
            chars = [cells[k].char for k in pos]
            random.Random(f"E10|{rid}|{li}").shuffle(chars)
            new = list(cells)
            for k, ch in zip(pos, chars):
                new[k] = Cell(ch, cells[k].color)
            out.append(new)
        else:
            raise ValueError(mode)
    return out


def render(mod, code, language, out: Path) -> dict:
    s = SETTINGS
    return mod.render_code(code, language, out, FONT, s["style_name"], s["font_size"], s["wrap_column"],
                           line_numbers=s["line_numbers"], tab_width=s["tab_width"],
                           image_pad=s["image_pad"], line_gap=s["line_gap"])


def cell_checks(orig, new, mode) -> list[str]:
    errs = []
    if len(orig) != len(new):
        return [f"line count {len(orig)} != {len(new)}"]
    for li, (a, b) in enumerate(zip(orig, new)):
        if len(a) != len(b):
            errs.append(f"line {li} length"); continue
        if [c.char.isspace() for c in a] != [c.char.isspace() for c in b]:
            errs.append(f"line {li} whitespace positions")
        if [c.char for c in a if c.char.isspace()] != [c.char for c in b if c.char.isspace()]:
            errs.append(f"line {li} whitespace characters")
        if [c.color for c in a] != [c.color for c in b]:
            errs.append(f"line {li} colours")
        if mode == "shuffle" and sorted(c.char for c in a) != sorted(c.char for c in b):
            errs.append(f"line {li} character multiset")
        if mode == "mask" and any(c.char != MASK for c in b if not c.char.isspace()):
            errs.append(f"line {li} mask symbol")
    return errs


def pixel_checks(mod, img: np.ndarray, base: np.ndarray, layout: dict, lines, mode) -> list[str]:
    errs = []
    if img.shape != base.shape:
        return [f"image size {img.shape} != baseline {base.shape}"]
    s = SETTINGS
    digits = max(2, len(str(layout["source_lines"])))
    cw, rh, pad = layout["char_width"], layout["row_height"], s["image_pad"]
    x0 = pad + (digits + 2) * cw
    if not np.array_equal(img[:, :x0], base[:, :x0]):
        errs.append("gutter pixels differ from baseline")
    if mode == "mask":
        bg = np.array(mod.ImageColor(layout["background"]), dtype=img.dtype)
        ink = (img != bg).any(axis=2)
        rows = [cells[k:k + s["wrap_column"]] for cells in lines
                for k in range(0, max(len(cells), 1), s["wrap_column"])]
        assert len(rows) == layout["visual_rows"]
        for r, cells in enumerate(rows):
            y = pad + r * rh
            for k in range(s["wrap_column"]):
                has = bool(ink[y:y + rh, x0 + k * cw:x0 + (k + 1) * cw].any())
                want = k < len(cells) and not cells[k].char.isspace()
                if has != want:
                    errs.append(f"mask ink row {r} col {k}: ink={has} nonspace={want}"); break
        right = ink[:, x0 + s["wrap_column"] * cw:]
        if right.any():
            errs.append("ink right of the wrap column")
    return errs


def main() -> int:
    mod = load_renderer()
    hook = Hook(mod)
    with open(GRID, newline="", encoding="utf-8") as f:
        grid = {r["rq0_id"]: r for r in csv.DictReader(f) if r["condition"] == BASE}
    with open(SNIPPETS, newline="", encoding="utf-8-sig") as f:
        snippets = {r["rq0_id"]: (r["raw_code"], r["language"]) for r in csv.DictReader(f)}
    assert len(grid) == 552 and set(grid) == set(snippets)
    tmp = RUN / "audit/identity_rerender"
    tmp.mkdir(parents=True, exist_ok=True)
    meta, failures, identical = [], [], 0
    unchanged_lines = shufflable_lines = moved = nonspace_total = 0
    for rid in sorted(grid):
        code, lang = snippets[rid]
        base_path = BASE_DIR / f"{rid}.png"
        assert sha256_file(base_path) == grid[rid]["image_sha256"], rid
        base = np.asarray(Image.open(base_path).convert("RGB"))
        hook.mode, hook.rid = "identity", rid
        out = tmp / f"{rid}.png"
        lay_id = render(mod, code, lang, out)
        lines_id = hook.last
        same = sha256_file(out) == grid[rid]["image_sha256"]
        identical += same
        if not same:
            failures.append(f"{rid} identity: not byte-identical to the baseline image")
        out.unlink()
        for mode in ("mask", "shuffle"):
            hook.mode, hook.rid = mode, rid
            path = RUN / "images" / mode / f"{rid}.png"
            lay = render(mod, code, lang, path)
            lines = hook.last
            errs = [f"layout {k}" for k in LAYOUT_KEYS if lay[k] != lay_id[k]]
            errs += cell_checks(lines_id, lines, mode)
            img = np.asarray(Image.open(path).convert("RGB"))
            errs += pixel_checks(mod, img, base, lay, lines, mode)
            failures += [f"{rid} {mode}: {e}" for e in errs]
            n_ns = sum(not c.char.isspace() for cells in lines for c in cells)
            row = dict(rq0_id=rid, language=lang, condition=mode, image_sha256=sha256_file(path),
                       image_path=str(path.relative_to(RUN)), **{k: lay[k] for k in LAYOUT_KEYS},
                       n_nonspace=n_ns, checks_passed=not errs)
            if mode == "shuffle":
                n_moved = n_shuf = n_unch = 0
                for a, b in zip(lines_id, lines):
                    ns = [c.char for c in a if not c.char.isspace()]
                    n_moved += sum(x.char != y.char for x, y in zip(a, b))
                    if len(set(ns)) >= 2:
                        n_shuf += 1
                        n_unch += [c.char for c in a] == [c.char for c in b]
                row.update(n_moved=n_moved, lines_total=len(lines), lines_shufflable=n_shuf,
                           lines_shufflable_unchanged=n_unch)
                moved += n_moved; nonspace_total += n_ns; shufflable_lines += n_shuf; unchanged_lines += n_unch
            meta.append(row)
    tmp.rmdir()
    fields = list(dict.fromkeys(k for r in meta for k in r))
    with open(RUN / "audit/render_metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(meta)
    with open(RUN / "images/inputs.sha256", "w") as f:
        for r in sorted(meta, key=lambda r: r["image_path"]):
            f.write(f"{r['image_sha256']}  {r['image_path']}\n")
    summary = dict(renderer_sha256=RENDERER_SHA, font_sha256=FONT_SHA, settings=SETTINGS, mask_symbol="U+25A0",
                   snippets=len(grid), identity_byte_identical=identical, images_written=len(meta),
                   failures=failures[:200], n_failures=len(failures),
                   shuffle_nonspace_cells=nonspace_total, shuffle_cells_changed=moved,
                   shuffle_share_cells_changed=moved / nonspace_total,
                   shuffle_lines_with_two_or_more_distinct_chars=shufflable_lines,
                   shuffle_such_lines_left_unchanged=unchanged_lines)
    (RUN / "audit/render_checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2))
    for x in failures[:20]:
        print("FAIL", x)
    if failures or identical != 552:
        print("E10_RENDER_FAIL"); return 1
    print("E10_RENDER_OK"); return 0


if __name__ == "__main__":
    sys.exit(main())
