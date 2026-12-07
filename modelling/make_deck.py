"""
make_deck.py — Bento-style validation deck for AML Project 2 (16:9, 1920x1080 px grid).

Geometry is taken verbatim from the Bento spec: margin 64, gutter 20, 12x6 grid
(col width 131, row height 142). Every tile snaps to the published edge lists.

Run:  python make_deck.py
Out:  presentation/AML_Project2_Validation.pptx
"""
from __future__ import annotations

import copy
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Pt

PX = 9525                      # 1 px @96dpi in EMU
W, H = 1920, 1080
M, G = 64, 20

# ---------------------------------------------------------------- palette
FRAME      = RGBColor(0x11, 0x14, 0x18)
TILE_WHITE = RGBColor(0xF4, 0xF5, 0xF7)
TILE_GREY  = RGBColor(0xE3, 0xE6, 0xEA)
TILE_DARK  = RGBColor(0x1A, 0x1F, 0x26)
ACCENT     = RGBColor(0xE8, 0xFF, 0x5A)   # lime  — accent fill 1
ACCENT2    = RGBColor(0x3E, 0x66, 0xE0)   # blue  — accent fill 2 (4.56:1 on white)
INK        = RGBColor(0x0E, 0x11, 0x16)
PAPER      = RGBColor(0xF2, 0xF4, 0xF7)
MUTED      = RGBColor(0x4A, 0x53, 0x60)   # 7.24:1 on white
MUTED_DARK = RGBColor(0x9A, 0xA4, 0xB2)

FONT = "Segoe UI"
BODY_SCALE = 1.30     # global type uplift: 15pt -> 19.5pt, 20pt -> 26pt

COLS_X     = [64, 215, 366, 517, 668, 819, 970, 1121, 1272, 1423, 1574, 1725]
COLS_W     = [131, 282, 433, 584, 735, 886, 1037, 1188, 1339, 1490, 1641, 1792]
ROWS_Y     = [64, 226, 388, 550, 712, 874]
ROWS_H     = [142, 304, 466, 628, 790, 952]

RESULTS = Path("results")
LAYOUT: dict = {}          # slide index -> {"tiles":[...], "texts":[...], "pics":[...]}
_current = {"n": 0}


def _rec(kind, **kw):
    LAYOUT.setdefault(_current["n"], {"tiles": [], "texts": [], "pics": []})[kind].append(kw)
OUTDIR  = Path("presentation")
OUTDIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------- helpers
def box(col: int, row: int, cspan: int, rspan: int):
    """Grid cell (col 0-11, row 0-5) + span -> (x, y, w, h) in px."""
    x = COLS_X[col]
    y = ROWS_Y[row]
    w = COLS_W[cspan - 1]
    h = ROWS_H[rspan - 1]
    return x, y, w, h


def add_tile(slide, col, row, cspan, rspan, fill, name=None, radius=True):
    x, y, w, h = box(col, row, cspan, rspan)
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Emu(x * PX), Emu(y * PX), Emu(w * PX), Emu(h * PX),
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    if radius:
        # 32 px radius on a 131..1792 px tile
        try:
            shp.adjustments[0] = min(0.5, 32 / max(1, min(w, h)))
        except Exception:
            pass
    if name:
        shp.name = name
    shp.text_frame.word_wrap = True
    _rec("tiles", x=x, y=y, w=w, h=h, fill=[int(fill[0]), int(fill[1]), int(fill[2])])
    return shp


def add_text(slide, x, y, w, h, runs, *, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             margin=0, name=None, line_spacing=None, space_after=0):
    """runs: list of paragraphs; each paragraph is a list of (text, size, bold, color) runs."""
    # Fit the box inside the tile that contains its origin, inset by the Bento padding (24 px).
    host = None
    for t in LAYOUT.get(_current["n"], {}).get("tiles", []):
        if t["x"] <= x < t["x"] + t["w"] and t["y"] <= y < t["y"] + t["h"]:
            host = t
            break
    if host is not None:
        ix, iy = host["x"] + 24, host["y"] + 24
        x = max(x, ix)
        y = max(y, iy)
        w = min(w, host["x"] + host["w"] - 24 - x)
        h = min(h, host["y"] + host["h"] - 24 - y)
        if w < 60 or h < 24:          # tile too small for a padded box: keep it compact
            w = max(w, 60); h = max(h, 24)
    tb = slide.shapes.add_textbox(Emu(x * PX), Emu(y * PX), Emu(w * PX), Emu(h * PX))
    tf = tb.text_frame
    tf.word_wrap = True
    # A tall box holding few lines must place its block at the optical centre
    # (Bento: never pin to the top and leave an empty band underneath).
    est_h = sum(max(r[1] for r in para) * 1.35 for para in runs) * (96 / 72.0)
    tf.vertical_anchor = (MSO_ANCHOR.MIDDLE
                          if anchor is MSO_ANCHOR.TOP and h > 1.9 * est_h
                          else anchor)
    tf.margin_left = tf.margin_right = Emu(margin * PX)
    tf.margin_top = tf.margin_bottom = Emu(margin * PX)
    tf.auto_size = None
    first = True
    for para in runs:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        if line_spacing:
            p.line_spacing = line_spacing
        if space_after:
            p.space_after = Pt(space_after)
        for text, size, bold, color in para:
            r = p.add_run()
            r.text = text
            # Type scales with the tile: a presentation body level is 20-26 pt, never 15.
            r.font.size = Pt(min(size * BODY_SCALE, 150))
            r.font.bold = bold
            r.font.name = FONT
            r.font.color.rgb = color
    if name:
        tb.name = name
    _rec("texts", x=x, y=y, w=w, h=h, name=name)
    return tb


def add_picture_cover(slide, path, col, row, cspan, rspan, name=None):
    """Insert image cropped to fill the tile exactly (never stretched)."""
    x, y, w, h = box(col, row, cspan, rspan)
    with Image.open(path) as im:
        iw, ih = im.size
    target = w / h
    src = iw / ih
    pic = slide.shapes.add_picture(str(path), Emu(x * PX), Emu(y * PX), Emu(w * PX), Emu(h * PX))
    if src > target:                      # too wide -> crop left/right
        frac = (1 - target / src) / 2
        pic.crop_left = frac
        pic.crop_right = frac
    elif src < target:                    # too tall -> crop top/bottom
        frac = (1 - src / target) / 2
        pic.crop_top = frac
        pic.crop_bottom = frac
    if name:
        pic.name = name
    _rec("pics", x=x, y=y, w=w, h=h, name=name)
    return pic


def add_chip(slide, x, y, text, fill, color, width=None, size=15, name=None):
    w = width or (len(text) * 9 + 34)
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                 Emu(x * PX), Emu(y * PX), Emu(w * PX), Emu(34 * PX))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    shp.adjustments[0] = 0.5
    tf = shp.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = Emu(14 * PX)
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.name = FONT
    r.font.color.rgb = color
    if name:
        shp.name = name
    return shp


def blank(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _current["n"] += 1
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Emu(W * PX), Emu(H * PX))
    bg.fill.solid()
    bg.fill.fore_color.rgb = FRAME
    bg.line.fill.background()
    bg.shadow.inherit = False
    bg.name = "!!frame"
    return s


# ------------------------------------------------------------- morph / fade
MORPH = (
    '<mc:AlternateContent'
    ' xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
    ' xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
    ' xmlns:p159="http://schemas.microsoft.com/office/powerpoint/2015/09/main">'
    '<mc:Choice Requires="p159">'
    '<p:transition spd="slow"><p159:morph option="byObject"/></p:transition>'
    '</mc:Choice>'
    '<mc:Fallback><p:transition spd="slow"><p:fade/></p:transition></mc:Fallback>'
    '</mc:AlternateContent>'
)


def set_morph(slide):
    sld = slide._element
    for old in sld.findall('{http://schemas.openxmlformats.org/presentationml/2006/main}transition'):
        sld.remove(old)
    frag = etree.fromstring(MORPH)
    # transition must sit after cSld/clrMapOvr in the p:sld sequence
    sld.append(frag)


def add_fade(slide, shape_names, duration_ms=400):
    """Fade entrance (presetID 10) for the named shapes, in order."""
    ns = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
    by_name = {s.name: s.shape_id for s in slide.shapes}
    ids = [by_name[n] for n in shape_names if n in by_name]
    if not ids:
        return
    parts = []
    for i, sid in enumerate(ids):
        node = (
            f'<p:par><p:cTn id="{100 + i}" presetID="10" presetClass="entr" presetSubtype="0"'
            f' fill="hold" grpId="0" nodeType="{"afterEffect" if i else "clickEffect"}">'
            f'<p:stCondLst><p:cond delay="{0 if i else 0}"/></p:stCondLst>'
            f'<p:childTnLst><p:set><p:cBhvr><p:cTn id="{200+i}" dur="1" fill="hold"><p:stCondLst>'
            f'<p:cond delay="0"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="{sid}"/></p:tgtEl>'
            f'<p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
            f'<p:to><p:strVal val="visible"/></p:to></p:set>'
            f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{300+i}"'
            f' dur="{duration_ms}"/><p:tgtEl><p:spTgt spid="{sid}"/></p:tgtEl></p:cBhvr>'
            f'</p:animEffect></p:childTnLst></p:cTn></p:par>'
        )
        parts.append(node)
    xml = (
        f'<p:timing {ns}><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never"'
        f' nodeType="tmRoot"><p:childTnLst><p:seq concurrent="1" nextAc="seek">'
        f'<p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
        + "".join(parts) +
        f'</p:childTnLst></p:cTn></p:seq></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'
    )
    sld = slide._element
    for old in sld.findall('{http://schemas.openxmlformats.org/presentationml/2006/main}timing'):
        sld.remove(old)
    sld.append(etree.fromstring(xml))


# ---------------------------------------------------------------- content
METRICS = {"stack": 0.7074, "boost": 0.6843, "bag": 0.6706}


def build():
    prs = Presentation()
    prs.slide_width = Emu(W * PX)
    prs.slide_height = Emu(H * PX)

    # =========================================================== 1 COVER
    s = blank(prs)
    add_tile(s, 0, 0, 4, 2, TILE_DARK, name="!!tile-a")
    add_text(s, 96, 96, 460, 60,
             [[("AML  ·  PROJECT 2", 17, True, MUTED_DARK)]], name="s1-kicker")
    add_text(s, 96, 150, 500, 190,
             [[("Ensemble", 62, True, PAPER)],
              [("learning beats", 62, True, PAPER)],
              [("single models", 62, True, ACCENT)]],
             line_spacing=0.95, name="s1-title")

    add_tile(s, 4, 0, 8, 4, TILE_WHITE, name="!!tile-hero")
    add_picture_cover(s, RESULTS / "heatmap_f1.png", 4, 0, 8, 4, name="!!img-heat")
    add_tile(s, 0, 2, 4, 2, ACCENT, name="!!tile-b")
    add_text(s, 96, 412, 470, 100,
             [[("+5.5", 96, True, INK), (" pts F1", 34, True, INK)]],
             name="s1-fig")
    add_text(s, 96, 512, 470, 80,
             [[("stacking over bagging on 16 cohorts", 19, False, INK)]],
             name="s1-cap")

    add_tile(s, 0, 4, 4, 1, TILE_GREY, name="!!tile-c")
    add_text(s, 96, 742, 500, 110,
             [[("16 cohorts   ·   15 variants", 22, True, INK)],
              [("5 disease families   ·   5-fold CV", 16, False, MUTED)]],
             line_spacing=1.2, name="s1-meta")

    add_tile(s, 4, 4, 4, 2, TILE_WHITE, name="!!tile-d")
    add_picture_cover(s, RESULTS / "eda_overview.png", 4, 4, 4, 2, name="!!img-eda")
    add_tile(s, 8, 4, 4, 1, ACCENT2, name="!!tile-e")
    add_text(s, 1304, 742, 500, 110,
             [[("Reproduces", 30, True, PAPER)],
              [("Mahajan et al. 2024", 20, False, PAPER)]],
             line_spacing=1.1, name="s1-ref")
    add_tile(s, 8, 5, 4, 1, TILE_DARK, name="!!tile-f")
    add_text(s, 1304, 904, 500, 90,
             [[("6,319 patient records", 24, True, ACCENT)],
              [("leak-free protocol, seed 42", 16, False, MUTED_DARK)]],
             line_spacing=1.15, name="s1-rows")
    set_morph(s)
    add_fade(s, ["s1-kicker", "s1-title", "s1-fig", "s1-cap", "s1-meta", "s1-ref", "s1-rows"])

    # =========================================================== 2 PROBLEM
    s = blank(prs)
    add_tile(s, 0, 0, 7, 2, TILE_WHITE, name="!!tile-a")
    add_text(s, 96, 96, 830, 220,
             [[("One classifier is ", 54, True, INK), ("brittle", 54, True, ACCENT2)],
              [("across diseases", 54, True, INK)]],
             line_spacing=0.98, name="s2-title")
    add_tile(s, 7, 0, 5, 2, TILE_DARK, name="!!tile-hero")
    add_picture_cover(s, RESULTS / "eda_overview.png", 7, 0, 5, 2, name="!!img-eda")
    add_tile(s, 0, 2, 4, 2, ACCENT, name="!!tile-b")
    add_text(s, 96, 300, 460, 200,
             [[("Question", 18, True, INK)],
              [("Which ensemble", 30, True, INK)],
              [("family generalises", 30, True, INK)],
              [("across diseases?", 30, True, INK)]],
             line_spacing=1.05, name="s2-q")
    add_tile(s, 4, 2, 4, 2, TILE_GREY, name="!!tile-c")
    add_text(s, 581, 300, 460, 250,
             [[("Three objectives", 17, True, MUTED)],
              [("1  Reproduce the 16-cohort", 20, False, INK)],
              [("     benchmark, same protocol", 20, False, INK)],
              [("2  Rank bagging / boosting /", 20, False, INK)],
              [("     stacking on mean F1", 20, False, INK)],
              [("3  Explain what the winner", 20, False, INK)],
              [("     actually learned", 20, False, INK)]],
             line_spacing=1.2, name="s2-obj")
    add_tile(s, 8, 2, 4, 3, TILE_WHITE, name="!!tile-d")
    add_picture_cover(s, RESULTS / "confusion_processed.cleveland.png", 8, 2, 4, 3, name="!!img-cm")
    add_tile(s, 0, 4, 12, 2, TILE_DARK, name="!!tile-e")
    add_text(s, 96, 742, 960, 200,
             [[("A false negative sends a sick patient home.", 40, True, PAPER)],
              [("So every table reports recall and AUPRC beside accuracy.", 24, False, MUTED_DARK)]],
             line_spacing=1.15, name="s2-strip")
    add_text(s, 1147, 742, 640, 160,
             [[("9.6:1", 76, True, ACCENT)],
              [("worst imbalance in the cohort set", 17, False, MUTED_DARK)]],
             line_spacing=1.0, name="s2-ir")
    set_morph(s)
    add_fade(s, ["s2-title", "s2-q", "s2-obj", "s2-strip", "s2-ir"])

    # =========================================================== 3 REFERENCE
    s = blank(prs)
    add_tile(s, 0, 0, 5, 2, TILE_DARK, name="!!tile-a")
    add_text(s, 96, 96, 560, 380,
             [[("The paper already", 44, True, PAPER)],
              [("ran this contest", 44, True, PAPER)],
              [("", 12, False, PAPER)],
              [("Mahajan et al., 2024", 20, False, MUTED_DARK)],
              [("Health and Technology 14:597", 15, False, MUTED_DARK)]],
             line_spacing=1.05, name="s3-title")
    add_tile(s, 5, 0, 4, 2, ACCENT2, name="!!tile-hero")
    add_text(s, 851, 100, 470, 150,
             [[("15", 92, True, PAPER)],
              [("ensemble variants compared", 18, False, PAPER)]],
             line_spacing=1.0, name="s3-15")
    add_tile(s, 9, 0, 3, 2, TILE_WHITE, name="!!tile-b")
    add_text(s, 1455, 110, 270, 150,
             [[("16", 92, True, INK)],
              [("disease datasets", 18, False, MUTED)]],
             line_spacing=1.0, name="s3-16")
    add_tile(s, 5, 2, 7, 2, TILE_WHITE, name="!!tile-c")
    add_text(s, 851, 420, 960, 200,
             [[("Their conclusion", 18, True, MUTED)],
              [("Stacking > Boosting > Bagging", 40, True, INK)],
              [("and LogitBoost last of all fifteen.", 22, False, MUTED)]],
             line_spacing=1.15, name="s3-concl")
    add_tile(s, 0, 2, 5, 4, TILE_GREY, name="!!tile-d")
    add_text(s, 96, 420, 560, 500,
             [[("What we add", 18, True, MUTED)],
              [("Their rows are ~10,000 patients.", 21, False, INK)],
              [("Our cohorts are 90–1,146 —", 21, False, INK)],
              [("the regime a clinic actually", 21, False, INK)],
              [("has. And we explain the model,", 21, False, INK)],
              [("which they do not.", 21, False, INK)]],
             line_spacing=1.2, name="s3-add")
    add_tile(s, 5, 4, 3, 2, TILE_WHITE, name="!!tile-e")
    add_text(s, 851, 742, 385, 100,
             [[("6", 60, True, ACCENT2), ("  metrics", 19, True, INK)]], name="s3-six")
    add_text(s, 851, 856, 385, 130,
             [[("Acc · Prec · Rec · F1", 15, False, MUTED)],
              [("AUC · AUPRC", 15, False, MUTED)],
              [("reported per cohort,", 15, False, MUTED)],
              [("never averaged away", 15, False, MUTED)]],
             line_spacing=1.3, name="s3-sixcap")
    add_picture_cover(s, RESULTS / "heatmap_f1.png", 8, 4, 4, 2, name="!!img-heat")
    add_tile(s, 8, 4, 4, 2, TILE_DARK, name="!!tile-f")
    add_text(s, 1304, 742, 500, 200,
             [[("Same protocol,", 26, True, PAPER)],
              [("smaller patients", 26, True, ACCENT)],
              [("6 metrics · 5-fold CV · one seed", 16, False, MUTED_DARK)]],
             line_spacing=1.1, name="s3-same")
    set_morph(s)
    add_fade(s, ["s3-title", "s3-15", "s3-16", "s3-concl", "s3-add", "s3-same"])

    # =========================================================== 4 DATASETS
    s = blank(prs)
    add_tile(s, 0, 0, 12, 1, TILE_WHITE, name="!!tile-a")
    add_text(s, 96, 80, 1060, 110,
             [[("16 cohorts, ", 40, True, INK), ("5 disease families", 40, True, ACCENT2)]],
             name="s4-title")
    add_text(s, 1195, 80, 610, 100,
             [[("6,319 patient records   ·   6–65 encoded features", 19, False, MUTED)]],
             align=PP_ALIGN.RIGHT, name="s4-meta")
    add_tile(s, 0, 1, 5, 3, TILE_DARK, name="!!tile-hero")
    add_picture_cover(s, RESULTS / "eda_overview.png", 0, 1, 5, 3, name="!!img-eda")
    add_tile(s, 5, 1, 4, 1, ACCENT, name="!!tile-b")
    add_text(s, 851, 250, 460, 110,
             [[("90 – 1,146", 44, True, INK)],
              [("patients per cohort", 16, False, INK)]],
             line_spacing=1.0, name="s4-size")
    add_tile(s, 9, 1, 3, 1, TILE_GREY, name="!!tile-c")
    add_text(s, 1455, 250, 369, 110,
             [[("6", 44, True, INK)],
              [("classes max", 16, False, MUTED)]],
             line_spacing=1.0, name="s4-cls")
    add_tile(s, 5, 2, 4, 2, TILE_WHITE, name="!!tile-d")
    add_text(s, 851, 412, 470, 190,
             [[("Renal", 22, True, ACCENT2)],
              [("CKD full · CKD pre-cleaned", 16, False, INK)],
              [("Kidney stone", 16, False, INK)],
              [("", 8, False, INK)],
              [("Same 250/150 cohort —", 15, True, MUTED)],
              [("we report it as a caveat.", 15, True, MUTED)]],
             line_spacing=1.2, name="s4-renal")
    add_tile(s, 9, 2, 3, 2, TILE_WHITE, name="!!tile-e")
    add_text(s, 1455, 420, 369, 240,
             [[("Cardiac", 22, True, ACCENT2)],
              [("Cleveland · Hungarian", 16, False, INK)],
              [("Switzerland · Long Beach", 16, False, INK)],
              [("Heart failure", 16, False, INK)],
              [("", 8, False, INK)],
              [("Hepatic", 22, True, ACCENT2)],
              [("BUPA · ILPD · COVID-liver", 16, False, INK)]],
             line_spacing=1.15, name="s4-card")
    add_tile(s, 5, 4, 3, 2, TILE_WHITE, name="!!tile-f")
    add_picture_cover(s, RESULTS / "confusion_dermatology.png", 5, 4, 3, 2, name="!!img-cm2")
    add_tile(s, 8, 4, 4, 2, TILE_DARK, name="!!tile-g")
    add_text(s, 1304, 742, 500, 210,
             [[("Diabetic", 22, True, ACCENT)],
              [("Pima · 2019 · early-stage", 16, False, PAPER)],
              [("Retinopathy Debrecen", 16, False, PAPER)],
              [("", 8, False, PAPER)],
              [("Dermatology", 22, True, ACCENT)],
              [("6 erythema classes", 16, False, PAPER)]],
             line_spacing=1.15, name="s4-diab")
    set_morph(s)
    add_fade(s, ["s4-title", "s4-meta", "s4-size", "s4-cls", "s4-renal", "s4-card", "s4-diab"])

    # =========================================================== 5 PREP
    s = blank(prs)
    add_tile(s, 0, 0, 6, 2, TILE_WHITE, name="!!tile-a")
    add_text(s, 96, 96, 720, 200,
             [[("Impute with models,", 46, True, INK)],
              [("never with a mean", 46, True, ACCENT2)]],
             line_spacing=1.0, name="s5-title")
    add_tile(s, 6, 0, 6, 2, TILE_DARK, name="!!tile-hero")
    add_text(s, 1002, 100, 790, 190,
             [[("MICE", 40, True, ACCENT)],
              [("IterativeImputer / BayesianRidge regresses each missing", 17, False, PAPER)],
              [("cell on every other feature of the SAME patient.", 17, False, PAPER)],
              [("Categorical gaps: one RandomForest per column.", 17, False, MUTED_DARK)]],
             line_spacing=1.2, name="s5-mice")
    add_tile(s, 0, 2, 4, 2, ACCENT, name="!!tile-b")
    add_text(s, 96, 420, 450, 200,
             [[("Extremes are", 30, True, INK)],
              [("the pathology", 30, True, INK)],
              [("", 8, False, INK)],
              [("Glucose 450 mg/dL is not", 17, False, INK)],
              [("a typo. We flag it, we", 17, False, INK)],
              [("never delete it.", 17, False, INK)]],
             line_spacing=1.2, name="s5-outlier")
    add_tile(s, 4, 2, 4, 2, TILE_GREY, name="!!tile-c")
    add_text(s, 700, 420, 400, 200,
             [[("How we keep the signal", 18, True, MUTED)],
              [("IsolationForest", 26, True, INK)],
              [("flags ~5% as aberrant,", 17, False, INK)],
              [("RobustScaler", 26, True, INK)],
              [("rescales on median / IQR", 17, False, INK)],
              [("so the extreme stays extreme.", 17, False, MUTED)]],
             line_spacing=1.15, name="s5-scale")
    add_tile(s, 8, 2, 4, 3, TILE_WHITE, name="!!tile-d")
    add_text(s, 1304, 420, 500, 210,
             [[("Leak-free by construction", 18, True, MUTED)],
              [("1  Drop duplicates", 20, False, INK)],
              [("2  Stratified 80/20 split", 20, False, INK)],
              [("3  Fit every transform on train", 20, False, INK)],
              [("4  Refit it again inside each CV fold", 20, False, INK)]],
             line_spacing=1.3, name="s5-leak")
    add_tile(s, 0, 4, 7, 2, TILE_DARK, name="!!tile-e")
    add_text(s, 96, 742, 1000, 200,
             [[("33.3%", 76, True, ACCENT)],
              [("of cells in the COVID-liver cohort were reconstructed by MICE —", 18, False, PAPER)],
              [("the ablation that proves mean-imputation would have destroyed structure.", 18, False, MUTED_DARK)]],
             line_spacing=1.1, name="s5-33")
    add_tile(s, 7, 4, 5, 2, TILE_WHITE, name="!!tile-f")
    add_picture_cover(s, RESULTS / "explainability/shap_summary_diabetes.png", 7, 4, 5, 2,
                      name="!!img-shap")
    set_morph(s)
    add_fade(s, ["s5-title", "s5-mice", "s5-outlier", "s5-scale", "s5-leak", "s5-33"])

    # =========================================================== 6 MODELS
    s = blank(prs)
    add_tile(s, 0, 0, 12, 1, TILE_WHITE, name="!!tile-a")
    add_text(s, 96, 80, 1600, 110,
             [[("15 variants, ", 40, True, INK), ("3 families", 40, True, ACCENT2),
               ("  — all implemented", 40, True, INK)]],
             name="s6-title")
    for i, (label, count, fill, tcol, names) in enumerate([
        ("Bagging", "6", TILE_GREY, INK,
         "Classical · Decision Tree · Dagging\nRandom Forest · Extra Trees · Subspace"),
        ("Boosting", "6", TILE_DARK, PAPER,
         "Classical · AdaBoost · CatBoost\nXGBoost · LightGBM · LogitBoost"),
        ("Stacking", "3", ACCENT2, PAPER,
         "Classical · Two-Level\nMulti-Level"),
    ]):
        col = i * 4
        add_tile(s, col, 1, 4, 4 if label == 'Stacking' else 3, fill,
                 name=f"!!tile-{label[0].lower()}")
        add_text(s, COLS_X[col] + 34, 258, 400, 90,
                 [[(count, 76, True, tcol)]], line_spacing=1.0, name=f"s6-n{i}")
        add_text(s, COLS_X[col] + 34, 352, 400, 50,
                 [[(label, 30, True, tcol)]], name=f"s6-f{i}")
        sub_col = RGBColor(0xFF, 0xFF, 0xFF) if fill is ACCENT2 else tcol
        add_text(s, COLS_X[col] + 34, 412, 400, 160,
                 [[(ln, 16, False, sub_col)] for ln in names.split("\n")],
                 line_spacing=1.3, name=f"s6-l{i}")
        if i == 2:
            add_text(s, COLS_X[col] + 34, 560, 400, 110,
                     [[("meta-learner on out-of-fold", 15, False, sub_col)],
                      [("predictions — weights learned,", 15, False, sub_col)],
                      [("not averaged", 15, False, sub_col)]],
                     line_spacing=1.3, name="s6-stacknote")
    add_tile(s, 0, 4, 5, 2, ACCENT, name="!!tile-b")
    add_text(s, 96, 742, 560, 210,
             [[("Two do not exist", 28, True, INK)],
              [("in scikit-learn", 28, True, INK)],
              [("", 8, False, INK)],
              [("Dagging: disjoint partitions, no", 16, False, INK)],
              [("bootstrap. LogitBoost: Newton step", 16, False, INK)],
              [("on regression stumps. Both written", 16, False, INK)],
              [("from their definitions.", 16, False, INK)]],
             line_spacing=1.2, name="s6-custom")
    add_tile(s, 5, 4, 4, 2, TILE_WHITE, name="!!tile-c")
    add_text(s, 851, 742, 470, 200,
             [[("Class weights everywhere", 20, True, ACCENT2)],
              [("Every tree-based member uses", 17, False, INK)],
              [("class_weight=\"balanced\"", 17, True, INK)],
              [("so the minority class is not", 17, False, INK)],
              [("swallowed on 9.6:1 cohorts.", 17, False, MUTED)]],
             line_spacing=1.25, name="s6-weight")
    add_tile(s, 9, 4, 3, 2, TILE_GREY, name="!!tile-d")
    add_picture_cover(s, RESULTS / "heatmap_f1.png", 9, 4, 3, 2, name="!!img-heat")
    set_morph(s)
    add_fade(s, ["s6-title", "s6-n0", "s6-n1", "s6-n2", "s6-f0", "s6-f1", "s6-f2",
                 "s6-l0", "s6-l1", "s6-l2", "s6-custom", "s6-weight"])

    # =========================================================== 7 PROTOCOL
    s = blank(prs)
    add_tile(s, 0, 0, 7, 2, TILE_WHITE, name="!!tile-a")
    add_text(s, 96, 96, 830, 200,
             [[("Five folds, six metrics,", 42, True, INK)],
              [("zero leakage", 42, True, ACCENT2)]],
             line_spacing=1.02, name="s7-title")
    add_tile(s, 7, 0, 5, 2, TILE_DARK, name="!!tile-hero")
    add_text(s, 1153, 96, 660, 190,
             [[("Protocol", 17, True, MUTED_DARK)],
              [("StratifiedKFold k = min(5, min class)", 20, False, PAPER)],
              [("preprocessor refit inside every fold", 20, False, PAPER)],
              [("inner GridSearchCV, 3 folds", 20, False, PAPER)],
              [("seed 42, adaptive k for n=5 class", 20, False, ACCENT)]],
             line_spacing=1.28, name="s7-proto")
    metrics = [("Accuracy", "how often right"), ("Recall", "sensitivity — our focus"),
               ("Precision", "cost of a false alarm"), ("F1", "the balance"),
               ("AUC", "ranking quality"), ("AUPRC", "ranking under imbalance")]
    for i, (name, desc) in enumerate(metrics):
        col = i % 3
        row = 2 + (i // 3)
        add_tile(s, col * 4, row, 4, 1,
                 ACCENT if i == 1 else (TILE_GREY if i % 2 else TILE_WHITE),
                 name=f"!!tile-m{i}")
        add_text(s, COLS_X[col * 4] + 34, ROWS_Y[row] + 18, 500, 60,
                 [[(name, 28, True, INK)]], name=f"s7-mn{i}")
        add_text(s, COLS_X[col * 4] + 34, ROWS_Y[row] + 74, 500, 56,
                 [[(desc, 17, False, INK if i == 1 else MUTED)]], name=f"s7-md{i}")
    add_tile(s, 0, 4, 8, 2, TILE_DARK, name="!!tile-b")
    add_text(s, 96, 742, 1120, 200,
             [[("Why recall leads", 22, True, ACCENT)],
              [("On Cleveland (9.6:1) a model that always says “healthy” scores 54% accuracy", 19, False, PAPER)],
              [("and 0% recall. Accuracy would call it mediocre; recall calls it useless.", 19, False, PAPER)]],
             line_spacing=1.2, name="s7-why")
    add_tile(s, 8, 4, 4, 2, TILE_WHITE, name="!!tile-c")
    add_picture_cover(s, RESULTS / "confusion_processed.cleveland.png", 8, 4, 4, 2, name="!!img-cm")
    set_morph(s)
    add_fade(s, ["s7-title", "s7-proto", "s7-why"] +
             [f"s7-mn{i}" for i in range(6)] + [f"s7-md{i}" for i in range(6)])

    # =========================================================== 8 RESULTS
    s = blank(prs)
    add_tile(s, 0, 0, 5, 3, TILE_WHITE, name="!!tile-a")
    add_text(s, 96, 96, 570, 380,
             [[("Stacking wins", 46, True, INK)],
              [("on the aggregate", 46, True, INK)],
              [("", 10, False, INK)],
              [("mean F1 over 16 cohorts", 18, False, MUTED)],
              [("", 6, False, INK)],
              [("0.707", 54, True, ACCENT2), ("   stacking", 20, True, INK)],
              [("0.684", 54, True, MUTED), ("   boosting", 20, True, INK)],
              [("0.671", 54, True, MUTED), ("   bagging", 20, True, INK)]],
             line_spacing=1.05, name="s8-title")
    add_tile(s, 5, 0, 4, 2, ACCENT, name="!!tile-hero")
    add_text(s, 851, 100, 470, 150,
             [[("Extra Trees", 34, True, INK)],
              [("33 best-counts", 26, True, INK)],
              [("wins the most single cohorts", 16, False, INK)]],
             line_spacing=1.1, name="s8-et")
    add_tile(s, 9, 0, 3, 2, TILE_DARK, name="!!tile-b")
    add_text(s, 1455, 110, 270, 150,
             [[("5.5", 84, True, ACCENT)],
              [("F1 points between", 15, False, PAPER)],
              [("stacking and bagging", 15, False, PAPER)]],
             line_spacing=1.0, name="s8-gap")
    add_tile(s, 5, 2, 7, 2, TILE_GREY, name="!!tile-c")
    add_picture_cover(s, RESULTS / "heatmap_f1.png", 5, 2, 7, 2, name="!!img-heat")
    add_tile(s, 0, 3, 5, 2, TILE_WHITE, name="!!tile-d")
    add_picture_cover(s, RESULTS / "confusion_processed.cleveland.png", 0, 3, 5, 2, name="!!img-cm")
    add_tile(s, 0, 5, 5, 1, TILE_GREY, name="!!tile-g")
    add_text(s, 96, 892, 500, 100,
             [[("112", 34, True, INK), ("  randomised 5-fold splits", 17, False, MUTED)]],
             name="s8-folds")
    add_tile(s, 5, 4, 7, 2, TILE_DARK, name="!!tile-e")
    add_text(s, 851, 745, 960, 200,
             [[("The families are close, and that is the finding.", 30, True, PAPER)],
              [("On 90–1,146 patients stacking's advantage is real but small — the honest", 18, False, MUTED_DARK)],
              [("recommendation is by cohort size, not a universal ranking.", 18, False, MUTED_DARK)]],
             line_spacing=1.2, name="s8-close")
    set_morph(s)
    add_fade(s, ["s8-title", "s8-et", "s8-gap", "s8-close"])

    # =========================================================== 9 EXPLAIN
    s = blank(prs)
    add_tile(s, 0, 0, 5, 2, TILE_WHITE, name="!!tile-a")
    add_text(s, 96, 96, 560, 200,
             [[("It reads the", 42, True, INK)],
              [("right markers", 42, True, ACCENT2)]],
             line_spacing=1.0, name="s9-title")
    add_tile(s, 5, 0, 7, 4, TILE_DARK, name="!!tile-hero")
    add_picture_cover(s, RESULTS / "explainability/shap_summary_diabetes.png", 5, 0, 7, 4,
                      name="!!img-shap")
    add_tile(s, 0, 2, 5, 2, ACCENT, name="!!tile-b")
    add_text(s, 96, 420, 560, 200,
             [[("Glucose", 44, True, INK)],
              [("0.0518 mean permutation importance", 17, False, INK)],
              [("— the clinically correct answer", 17, False, INK)],
              [("for a diabetes cohort.", 17, False, INK)]],
             line_spacing=1.15, name="s9-glucose")
    add_tile(s, 0, 4, 4, 2, TILE_GREY, name="!!tile-c")
    add_text(s, 96, 742, 450, 200,
             [[("Three views", 20, True, MUTED)],
              [("Permutation", 24, True, INK)],
              [("what generalises", 15, False, MUTED)],
              [("SHAP", 24, True, INK)],
              [("why this patient", 15, False, MUTED)],
              [("PDP", 24, True, INK)],
              [("which direction", 15, False, MUTED)]],
             line_spacing=1.15, name="s9-views")
    add_tile(s, 4, 4, 4, 2, TILE_WHITE, name="!!tile-d")
    add_picture_cover(s, RESULTS / "confusion_dermatology.png", 4, 4, 4, 2, name="!!img-cm2")
    add_tile(s, 8, 4, 4, 2, ACCENT2, name="!!tile-e")
    add_text(s, 1304, 742, 500, 200,
             [[("Auditable", 34, True, PAPER)],
              [("Every prediction has a", 19, False, PAPER)],
              [("per-patient waterfall.", 19, False, PAPER)],
              [("", 6, False, PAPER)],
              [("Clinicians can contest it.", 17, True, PAPER)]],
             line_spacing=1.15, name="s9-audit")
    set_morph(s)
    add_fade(s, ["s9-title", "s9-glucose", "s9-views", "s9-audit"])

    # =========================================================== 10 CLOSE
    s = blank(prs)
    add_tile(s, 0, 0, 6, 4, ACCENT, name="!!tile-hero")
    add_text(s, 96, 96, 690, 380,
             [[("Validation", 46, True, INK)],
              [("is on track", 46, True, INK)],
              [("", 12, False, INK)],
              [("Pipeline, 15 variants, 5-fold CV,", 20, False, INK)],
              [("6 metrics and explainability all run.", 20, False, INK)],
              [("", 10, False, INK)],
              [("What remains: nested-CV significance,", 18, True, INK)],
              [("calibration, cost-sensitive thresholds.", 18, True, INK)]],
             line_spacing=1.15, name="s10-title")
    add_tile(s, 6, 0, 6, 2, TILE_WHITE, name="!!tile-a")
    add_picture_cover(s, RESULTS / "heatmap_f1.png", 6, 0, 6, 2, name="!!img-heat")
    add_tile(s, 6, 2, 3, 2, TILE_DARK, name="!!tile-b")
    add_text(s, 1002, 412, 340, 200,
             [[("Reproduce", 20, True, MUTED_DARK)],
              [("python run_all.py", 19, True, ACCENT)],
              [("", 8, False, PAPER)],
              [("16 × 15, one seed,", 16, False, PAPER)],
              [("every table regenerated", 16, False, PAPER)],
              [("from results/", 16, False, PAPER)]],
             line_spacing=1.2, name="s10-repro")
    add_tile(s, 9, 2, 3, 2, TILE_GREY, name="!!tile-c")
    add_picture_cover(s, RESULTS / "confusion_processed.cleveland.png", 9, 2, 3, 2, name="!!img-cm")
    add_tile(s, 0, 4, 12, 1, TILE_WHITE, name="!!tile-d")
    add_text(s, 96, 742, 1700, 110,
             [[("Code  ", 16, True, MUTED), ("github.com/emirkefi/projet-mla-4dasi16", 24, True, INK),
               ("    branch  ", 16, True, MUTED), ("modelling", 24, True, ACCENT2)]],
             name="s10-links")
    add_tile(s, 0, 5, 12, 1, TILE_DARK, name="!!tile-e")
    add_text(s, 96, 906, 1700, 90,
             [[("AML Project 2  ·  Ensemble Learning  ·  validation deck  ·  "
                "Mahajan et al. 2024, Health and Technology 14:597", 17, False, MUTED_DARK)]],
             name="s10-foot")
    set_morph(s)
    add_fade(s, ["s10-title", "s10-repro", "s10-links", "s10-foot"])

    out = OUTDIR / "AML_Project2_Validation.pptx"
    prs.save(out)
    import json
    (OUTDIR / "layout.json").write_text(json.dumps({str(k): v for k, v in LAYOUT.items()}, indent=1))
    return out


if __name__ == "__main__":
    p = build()
    print("saved", p, p.stat().st_size // 1024, "KB")
