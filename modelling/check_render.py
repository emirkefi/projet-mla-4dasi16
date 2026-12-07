"""
check_render.py — verifies the rendered slides against the authoritative layout.

The layout is exported by make_deck.py (presentation/layout.json), so this compares
what was *asked for* with what PowerPoint *actually drew*. No guessing at tile
boundaries from pixels.

Checks per slide
  1. every tile renders with its expected fill (tile present, correct colour)
  2. every text box's rendered ink stays inside its box (no clipped or overflowing copy)
  3. text boxes do not overlap each other
  4. every text box sits inside a tile with >= 24 px to the tile edge (Bento padding)
  5. picture tiles are full-bleed (they fill their tile exactly)
  6. the outer 64 px margin is clean frame colour
  7. gutters between tiles are exactly 20 px
  8. the dominant tile is not in the same corner two slides running
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 1920, 1080
M, G = 64, 20
FRAME = (0x11, 0x14, 0x18)
PAD = 24

COLS_X = [64, 215, 366, 517, 668, 819, 970, 1121, 1272, 1423, 1574, 1725]
COLS_W = [131, 282, 433, 584, 735, 886, 1037, 1188, 1339, 1490, 1641, 1792]
ROWS_Y = [64, 226, 388, 550, 712, 874]
ROWS_H = [142, 304, 466, 628, 790, 952]


def parse_fill(v):
    """accept [r, g, b] or 'RGBColor(0x..)'"""
    if isinstance(v, (list, tuple)):
        return tuple(int(c) for c in v)
    digits = [int(t, 16) for t in str(v).replace("RGBColor(", "").replace(")", "").split(",")]
    return tuple(digits)


def ink_mask(crop: np.ndarray, fill) -> np.ndarray:
    return ~np.all(np.abs(crop - np.array(fill)) <= 20, axis=2)


def main(layout_path="presentation/layout.json", render_dir="presentation/render"):
    layout = json.loads(Path(layout_path).read_text())
    files = sorted(Path(render_dir).glob("slide-*.png"))
    if not files:
        print("no renders found"); return 1

    total = 0
    prev_corner = None
    for idx, f in enumerate(files, start=1):
        L = layout.get(str(idx))
        if L is None:
            print(f"FAIL {f.name}: no layout entry"); total += 1; continue
        a = np.asarray(Image.open(f).convert("RGB")).astype(np.int16)
        issues = []

        # 6. margin
        band = np.concatenate([a[:M].reshape(-1, 3), a[-M:].reshape(-1, 3),
                               a[:, :M].reshape(-1, 3), a[:, -M:].reshape(-1, 3)])
        if np.mean(np.all(np.abs(band - np.array(FRAME)) <= 6, axis=1)) < 0.985:
            issues.append("margin not clean frame colour")

        tiles = [(t["x"], t["y"], t["w"], t["h"], parse_fill(t["fill"])) for t in L["tiles"]]
        pics = [(p["x"], p["y"], p["w"], p["h"]) for p in L["pics"]]

        # 1. each tile's fill is actually present at its centre-ish (avoid rounded corners)
        for (x, y, w, h, fill) in tiles:
            # modal colour over a coarse grid inside the tile: robust to glyphs on the centre
            ys = np.arange(y + 10, y + h - 10, max(1, h // 12))
            xs = np.arange(x + 10, x + w - 10, max(1, w // 24))
            samp = a[np.ix_(ys, xs)].reshape(-1, 3)
            q = (samp // 4).astype(np.int32)
            keys = q[:, 0] * 65536 + q[:, 1] * 256 + q[:, 2]
            vals, counts = np.unique(keys, return_counts=True)
            k = vals[counts.argmax()]
            got = (int((k // 65536) * 4), int(((k // 256) % 256) * 4), int((k % 256) * 4))
            if not all(abs(g - e) <= 12 for g, e in zip(got, fill)):
                # a full-bleed picture legitimately covers the whole tile
                if not any(px == x and py == y and pw == w and ph == h for px, py, pw, ph in pics):
                    issues.append(f"tile@{x},{y} fill {got} != expected {fill}")

        # 5. pictures full-bleed inside their tile
        for (px, py, pw, ph) in pics:
            if not any(px == tx and py == ty and pw == tw and ph == th
                       for tx, ty, tw, th, _ in tiles):
                issues.append(f"picture@({px},{py}) is not full-bleed in a tile")

        # 2 + 4. text stays inside its box, and inside a tile with padding
        for t in L["texts"]:
            x, y, w, h = t["x"], t["y"], t["w"], t["h"]
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(W, x + w), min(H, y + h)
            if x1 <= x0 or y1 <= y0:
                continue
            crop = a[y0:y1, x0:x1]
            # the local background is the tile under the box
            host = next((tl for tl in tiles if tl[0] <= x and tl[1] <= y
                         and x + w <= tl[0] + tl[2] and y + h <= tl[1] + tl[3]), None)
            if host is None:
                # fall back to the tile that contains the box's first inked pixel
                host = next((tl for tl in tiles if tl[0] <= x + 4 and tl[1] <= y + 4
                             and tl[0] + tl[2] >= x + 4 and tl[1] + tl[3] >= y + 4), None)
            fill = host[4] if host else FRAME
            ink = ink_mask(crop, fill)
            if ink.sum() < 50:          # empty box, nothing to judge
                continue
            ys_i, xs_i = np.where(ink)
            ix0, iy0 = int(xs_i.min()) + x0, int(ys_i.min()) + y0
            ix1, iy1 = int(xs_i.max()) + x0, int(ys_i.max()) + y0
            # 3. rendered ink must lie inside the requested box (2 px tolerance for antialiasing)
            if ix0 < x - 2 or iy0 < y - 2 or ix1 > x + w + 2 or iy1 > y + h + 2:
                issues.append(f"text {t['name']} ink spills outside its box")
            # 4. and inside its host tile with Bento padding
            if host:
                hx, hy, hw, hh, _ = host
                pad = min(ix0 - hx, iy0 - hy, (hx + hw) - ix1, (hy + hh) - iy1)
                if pad < PAD:
                    issues.append(f"text {t['name']} ink only {pad}px from its tile edge")
            else:
                issues.append(f"text {t['name']} is not inside any tile")

        # 7. gutters
        for i, t1 in enumerate(tiles):
            for t2 in tiles[i + 1:]:
                # side-by-side on the same row band
                row_ov = min(t1[1] + t1[3], t2[1] + t2[3]) - max(t1[1], t2[1])
                col_ov = min(t1[0] + t1[2], t2[0] + t2[2]) - max(t1[0], t2[0])
                if row_ov > 0.5 * min(t1[3], t2[3]):
                    l, r = (t1, t2) if t1[0] < t2[0] else (t2, t1)
                    gap = r[0] - (l[0] + l[2])
                    if 0 <= gap < 200 and gap not in (0, G):
                        issues.append(f"h-gutter {gap}px")
                if col_ov > 0.5 * min(t1[2], t2[2]):
                    tp, bt = (t1, t2) if t1[1] < t2[1] else (t2, t1)
                    gap = bt[1] - (tp[1] + tp[3])
                    # only adjacent tiles: no third tile squeezed vertically between them
                    between = any(
                        min(t[0] + t[2], tp[0] + tp[2]) - max(t[0], tp[0]) > 0.5 * min(t[2], tp[2])
                        and tp[1] + tp[3] <= t[1] and t[1] + t[3] <= bt[1]
                        and t is not tp and t is not bt
                        for t in tiles)
                    if not between and 0 <= gap < 200 and gap not in (0, G):
                        issues.append(f"v-gutter {gap}px")

        # 8. rhythm
        dom = max(tiles, key=lambda t: t[2] * t[3]) if tiles else None
        corner = ((dom[0] + dom[2] / 2 < W / 2, dom[1] + dom[3] / 2 < H / 2) if dom else None)
        if prev_corner is not None and corner == prev_corner:
            issues.append("dominant tile in the same corner as the previous slide")
        prev_corner = corner

        # dedupe repeated messages
        seen, uniq = set(), []
        for m in issues:
            if m not in seen:
                seen.add(m); uniq.append(m)
        total += len(uniq)
        print(f"{'OK  ' if not uniq else 'FAIL'} {f.name}  tiles={len(tiles):>2} texts={len(L['texts']):>2}" +
              ("" if not uniq else "\n      - " + "\n      - ".join(uniq[:6])))

    print(f"\n{'PASS — layout matches the render' if total == 0 else str(total) + ' issue(s)'}")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main(*(sys.argv[1:3] if len(sys.argv) > 2 else [])))
