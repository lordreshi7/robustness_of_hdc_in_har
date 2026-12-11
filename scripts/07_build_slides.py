"""Build the slide deck (python-pptx, 16:9) from saved figures and the report's number macros.

Every number on a slide comes from report/generated/numbers.json (written from results/ by
scripts/06_tables_and_numbers.py), so the slides cannot drift from the report.
Writes slides/EECE5644_Final_Presentation.pptx. Speaker notes go into each slide's notes.
Usage: python scripts/07_build_slides.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

from hdfault.utils import ROOT, record_runtime, timer  # noqa: E402

FONT = "Arial"
INK = RGBColor(0x19, 0x19, 0x19)
INK2 = RGBColor(0x55, 0x55, 0x55)
NAVY = RGBColor(0x14, 0x21, 0x3D)
HDC = RGBColor(0x25, 0x7D, 0xE0)
FAULT = RGBColor(0xEC, 0x46, 0x47)
TINT = RGBColor(0xEE, 0xF4, 0xFC)
GRAY = RGBColor(0xC2, 0xC2, 0xC2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)
N_SLIDES = 12
FIG = ROOT / "figures"


def E(v) -> Emu:
    """Coordinates must be integer EMU in OOXML (a float such as 2263140.0 is invalid)."""
    return Emu(int(round(v)))


# ----------------------------------------------------------------------------------------------------------------------
def load_numbers() -> dict[str, str]:
    """Macro values from the report, converted from LaTeX to plain text."""
    raw = json.loads((ROOT / "report" / "generated" / "numbers.json").read_text())
    def clean(v: str) -> str:
        v = v.replace("{,}", ",")
        v = re.sub(r"\\ensuremath\{(.*)\}", r"\1", v)
        v = v.replace("$", "")
        v = re.sub(r"10\^\{-(\d+)\}", r"10^{−\1}", v)          # true minus sign in exponents
        v = v.replace("\\times", " × ").replace("\\geq", "≥ ").replace("<", "< ").replace("\\to", "→")
        return re.sub(r"\s+", " ", v).strip()

    return {k: clean(v) for k, v in raw.items()}


N = load_numbers()


def split_scripts(text: str) -> list[tuple[str, int]]:
    """Split '3.4 × 10^{36}' or 'e_{i}' into (text, baseline) pieces: 30000 = superscript, -25000 = subscript."""
    out, pos = [], 0
    for m in re.finditer(r"([\^_])\{([^}]*)\}", text):
        if m.start() > pos:
            out.append((text[pos:m.start()], 0))
        out.append((m.group(2), 30000 if m.group(1) == "^" else -25000))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], 0))
    return out or [("", 0)]


def text_box(slide, x, y, w, h, paras, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             bullets=False, space_after=8, name=None):
    """A text box with one paragraph per item. An item is a string or a list of (text, {bold, color, size}) runs."""
    tb = slide.shapes.add_textbox(E(x), E(y), E(w), E(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, item in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        runs = item if isinstance(item, list) else [(item, {})]
        pieces = [(txt, base, opt) for txt0, opt in runs for txt, base in split_scripts(txt0)]
        for txt, base, opt in pieces:
            r = p.add_run()
            r.text = txt
            if base:
                r._r.get_or_add_rPr().set("baseline", str(base))
            f = r.font
            f.name = FONT
            f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold)
            f.italic = opt.get("italic", False)
            f.color.rgb = opt.get("color", color)
        if bullets:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(Inches(0.32))))
            pPr.set("indent", str(-Emu(Inches(0.32))))
            buClr = pPr.makeelement(qn("a:buClr"), {})
            clr = buClr.makeelement(qn("a:srgbClr"), {"val": "257DE0"})
            buClr.append(clr)
            pPr.append(buClr)
            pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": FONT}))
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
    return tb


def title(slide, txt: str, dark: bool = False) -> None:
    """Fill the layout's title placeholder at a fixed position and style."""
    t = slide.shapes.title
    t.left, t.top, t.width, t.height = E(Inches(0.6)), E(Inches(0.35)), E(Inches(12.1)), E(Inches(1.05))
    tf = t.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    for piece, base in split_scripts(txt):
        r = p.add_run()
        r.text = piece
        if base:
            r._r.get_or_add_rPr().set("baseline", str(base))
        r.font.name = FONT
        r.font.size = Pt(32)
        r.font.bold = True
        r.font.color.rgb = WHITE if dark else INK


def card(slide, x, y, w, h, fill=TINT, line=None, name=None):
    """Rounded rectangle used as a card background (subtle tint, no border)."""
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, E(x), E(y), E(w), E(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.5)
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def arrow(slide, x0, y0, x1, y1, color=INK2):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, E(x0), E(y0), E(x1), E(y1))
    c.line.color.rgb = color
    c.line.width = Pt(2)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def bit_row(slide, x, y, n, size, flipped=(), gap=Inches(0.04), color=GRAY, labels=None, dark=False):
    """The deck's motif: a row of stored bits, flipped ones in the fault color."""
    for i in range(n):
        s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, E(x + i * (size + gap)), E(y), E(size), E(size))
        s.fill.solid()
        s.fill.fore_color.rgb = FAULT if i in flipped else color
        s.line.fill.background()
        s.shadow.inherit = False


def picture(slide, path: Path, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(str(path), E(x), E(y), width=None if w is None else E(w),
                                   height=None if h is None else E(h))
    if name:
        pic.name = name
    return pic


def stat(slide, x, y, w, big, label, color=HDC, big_size=40):
    text_box(slide, x, y, w, Inches(0.75), [big], size=big_size, color=color, bold=True)
    text_box(slide, x, y + Inches(0.78), w, Inches(0.7), [label], size=16, color=INK2)


def footer(slide, idx: int, dark: bool = False):
    text_box(slide, Inches(11.9), Inches(7.0), Inches(0.9), Inches(0.3), [f"{idx} / {N_SLIDES}"], size=12,
             color=GRAY if not dark else RGBColor(0x9C, 0x9C, 0x9C), align=PP_ALIGN.RIGHT)


def background(slide, rgb: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb


def notes(slide, txt: str):
    slide.notes_slide.notes_text_frame.text = txt


# ----------------------------------------------------------------------------------------------------------------------
NOTES: dict[int, str] = {}


def build() -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    title_only = prs.slide_layouts[5]
    blank = prs.slide_layouts[6]

    # 1 ---- title (dark)
    s = prs.slides.add_slide(blank)
    background(s, NAVY)
    bit_row(s, Inches(0.6), Inches(0.75), 32, Inches(0.3), flipped={1}, color=RGBColor(0x3A, 0x4A, 0x6B))
    text_box(s, Inches(0.6), Inches(1.6), Inches(12.1), Inches(1.2), ["How Many Bits Can You Lose?"], size=48,
             color=WHITE, bold=True, name="Title")
    text_box(s, Inches(0.6), Inches(2.75), Inches(12.1), Inches(1.1),
             ["Robustness of hyperdimensional computing to memory errors in human activity recognition"], size=26,
             color=RGBColor(0xCA, 0xDC, 0xFC))
    text_box(s, Inches(0.6), Inches(4.5), Inches(12.1), Inches(0.5),
             ["Tanay Mihani  ·  Saket Ram Santhanam  ·  Shubham Bagdare  ·  Mohammad Ahmed"], size=22, color=WHITE)
    text_box(s, Inches(0.6), Inches(5.15), Inches(12.1), Inches(0.9),
             ["EECE 5644 Introduction to Machine Learning and Pattern Recognition", "Northeastern University · Fall 2026"],
             size=18, color=RGBColor(0x9C, 0xB0, 0xD0), space_after=2)
    NOTES[1] = ("[Speaker A] Hello, we are Tanay, Saket, Shubham and Mohammad. Our project asks: how many bits can a "
                "classifier lose before it stops working? The row of squares is a stored number in memory; the red "
                "square is one flipped bit. We show what such flips do to standard classifiers and to "
                "hyperdimensional computing, and where the difference comes from. (About 25 seconds.)")

    # 2 ---- motivation
    s = prs.slides.add_slide(title_only)
    title(s, "One flipped bit can turn 0.01 into 3.4 × 10^{36}")
    card(s, Inches(0.6), Inches(1.65), Inches(6.2), Inches(4.9))
    text_box(s, Inches(0.9), Inches(1.9), Inches(5.6), Inches(0.5), ["A float32 value in memory"], size=20, bold=True)
    bit_row(s, Inches(0.9), Inches(2.6), 32, Inches(0.135), flipped={1}, gap=Inches(0.035))
    text_box(s, Inches(0.9), Inches(2.85), Inches(5.6), Inches(0.4),
             [[("sign", {"color": INK2}), ("   exponent (8 bits)", {"color": INK2}),
               ("          mantissa (23 bits)", {"color": INK2})]], size=14)
    text_box(s, Inches(0.9), Inches(3.55), Inches(5.6), Inches(2.6),
             [[("0.01", {"bold": True, "size": 40, "color": INK})],
              [("flip bit 30  →  ", {"size": 22, "color": FAULT}),
               ("3.4 × 10^{36}", {"bold": True, "size": 40, "color": FAULT})],
              [("No crash, no warning: just a wrong number.", {"size": 18, "color": INK2})]], size=20)
    text_box(s, Inches(7.3), Inches(1.75), Inches(5.4), Inches(4.8),
             ["Wearables save energy by running memory at low voltage, but then stored bits flip at random",
              "The model stays in memory for the life of the device",
              "In deep networks, single high-order bit flips can cause wrong predictions",
              "Hyperdimensional computing (HDC) is said to tolerate such errors"],
             size=22, bullets=True, space_after=16)
    footer(s, 2)
    NOTES[2] = ("[Speaker A] Wearable devices can save energy by running their memory at a lower voltage, but then "
                "stored bits flip at random, and silently. A 32-bit float has a sign bit, 8 exponent bits and 23 "
                "mantissa bits. If bit 30, the top exponent bit, flips in the value 0.01, the value becomes about 3.4 "
                "times 10 to the 36. Nothing crashes; the model just computes with a huge wrong weight. Work on deep "
                "networks showed that such flips can change predictions. HDC, which stores long vectors of bits, is "
                "said to tolerate them. We tested that claim fairly. (About 45 seconds.)")

    # 3 ---- research question
    s = prs.slides.add_slide(title_only)
    title(s, "Our question: how robust is HDC, and why?")
    text_box(s, Inches(0.6), Inches(1.55), Inches(12.1), Inches(1.3),
             ["How robust is binary HDC to random bit flips in its stored model, compared with standard classifiers "
              "under the same fault model, and which design choice makes it robust?"], size=24, color=INK)
    labels = [("High dimension", "D = 256 … 20,000 bits per hypervector"),
              ("1-bit storage", "each prototype element is one bit"),
              ("Averaged prototype", "one mean vector per class"),
              ("Lifting", "nearest mean in a random high-dimensional space")]
    for i, (h, d) in enumerate(labels):
        x = Inches(0.6) + i * Inches(3.1)
        card(s, x, Inches(3.3), Inches(2.85), Inches(2.35))
        text_box(s, x + Inches(0.15), Inches(3.5), Inches(2.6), Inches(0.45), [h], size=19, bold=True, color=HDC)
        text_box(s, x + Inches(0.15), Inches(4.1), Inches(2.6), Inches(1.4), [d], size=18, color=INK)
    text_box(s, Inches(0.6), Inches(6.0), Inches(12.1), Inches(0.6),
             ["Our controls change one of these factors at a time."], size=20, color=INK2)
    footer(s, 3)
    NOTES[3] = ("[Speaker A] [5-minute version: skip this slide and state the question on slide 2.] Our question has "
                "two parts. How robust is binary HDC to random bit flips in its stored model, compared with standard "
                "classifiers under exactly the same faults? And which design choice makes it robust? HDC differs from "
                "logistic regression in four ways at once: a high dimension, one bit per element, one averaged "
                "prototype per class, and nearest mean after a random lifting. Our controls change one factor at a "
                "time. (About 35 seconds.)")

    # 4 ---- HDC in one picture
    s = prs.slides.add_slide(title_only)
    title(s, "HDC = random lifting + nearest class mean")
    steps = [("window x", "561 features"), ("project", "P(x − μ), P = ±1"), ("sign", "h: D bits of ±1"),
             ("6 prototypes", "stored: 6·D bits"), ("nearest", "Hamming → activity")]
    bw, bh, gap, y0 = Inches(2.05), Inches(1.45), Inches(0.42), Inches(1.75)
    for i, (h, d) in enumerate(steps):
        x = Inches(0.6) + i * (bw + gap)
        card(s, x, y0, bw, bh, fill=RGBColor(0xFD, 0xEC, 0xEC) if i == 3 else TINT, line=FAULT if i == 3 else None)
        text_box(s, x + Inches(0.15), y0 + Inches(0.2), bw - Inches(0.3), Inches(0.5), [h], size=20, bold=True,
                 align=PP_ALIGN.CENTER)
        text_box(s, x + Inches(0.1), y0 + Inches(0.78), bw - Inches(0.2), Inches(0.55), [d], size=16, color=INK2,
                 align=PP_ALIGN.CENTER)
        if i < len(steps) - 1:
            arrow(s, x + bw + Inches(0.05), y0 + bh / 2, x + bw + gap - Inches(0.05), y0 + bh / 2)
    text_box(s, Inches(7.1), y0 + bh + Inches(0.1), Inches(2.6), Inches(0.4), ["bit flips hit here"], size=16,
             color=FAULT, align=PP_ALIGN.CENTER)
    card(s, Inches(0.6), Inches(4.0), Inches(5.9), Inches(2.55))
    text_box(s, Inches(0.85), Inches(4.2), Inches(5.4), Inches(2.3),
             [[("Nearest centroid", {"bold": True})],
              "Gaussian classes with equal priors and a shared covariance σ²I give the Bayes rule: nearest class mean",
              [("This is the same rule without lifting", {"color": INK2})]], size=19, space_after=10)
    card(s, Inches(6.8), Inches(4.0), Inches(5.9), Inches(2.55))
    text_box(s, Inches(7.05), Inches(4.2), Inches(5.4), Inches(2.3),
             [[("HDC", {"bold": True, "color": HDC})],
              "Train: add the hypervectors of each class and keep the signs; retrain on mistakes",
              "For ±1 vectors, |a − b|² = 4·Ham(a, b): the nearest prototype is the nearest mean"],
             size=19, space_after=10)
    footer(s, 4)
    NOTES[4] = ("[Speaker B] Here is HDC in one picture. A window of 561 features is centered and multiplied by a fixed "
                "random plus-or-minus-one matrix P; keeping only the signs gives a hypervector of D bits. Each class "
                "keeps the signs of its summed hypervectors as one binary prototype, and retraining corrects "
                "mistakes. A new window gets the class of the nearest prototype in Hamming "
                "distance. The course connection: nearest class mean is the Bayes rule for Gaussian classes with equal "
                "priors and a shared isotropic covariance. For plus-or-minus-one vectors, the squared distance is four "
                "times the Hamming distance, so single-pass HDC is that rule after a random lifting, and nearest "
                "centroid on the raw features is the same rule without lifting. Only the six prototypes are stored, "
                "and that is where the faults go. (About 60 seconds.)")

    # 5 ---- data and protocol
    s = prs.slides.add_slide(title_only)
    title(s, "UCI HAR, split by volunteer; the test set only at the end")
    stats_ = [("30", "volunteers, phone on the waist"), (N["NFeat"], "features per 2.56-s window"),
              ("6", "activities"), (f"{N['NTrain']} / {N['NTest']}", f"windows: {N['NTrainVol']} / {N['NTestVol']} "
                                                                         "volunteers")]
    for i, (big, lab) in enumerate(stats_):
        stat(s, Inches(0.6) + i * Inches(3.1), Inches(1.6), Inches(2.9), big, lab, big_size=30)
    flow = ["Tune on 7 volunteer folds", f"Fix D* = {N['Dstar']} by a pre-set rule", "Refit on all training data",
            "Test at the end (access logged)"]
    fw, fh, fy = Inches(2.7), Inches(1.25), Inches(3.75)
    for i, f in enumerate(flow):
        x = Inches(0.6) + i * (fw + Inches(0.4))
        card(s, x, fy, fw, fh)
        text_box(s, x + Inches(0.2), fy + Inches(0.18), fw - Inches(0.4), fh - Inches(0.3), [f], size=20,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if i < len(flow) - 1:
            arrow(s, x + fw + Inches(0.04), fy + fh / 2, x + fw + Inches(0.36), fy + fh / 2)
    text_box(s, Inches(0.6), Inches(5.3), Inches(12.1), Inches(1.55),
             ["Models: binary HDC (D = 256 … 20,000), nearest centroid, LDA, logistic regression, linear SVM, MLP",
              f"Validation predicted test: D* is {N['DstarTestGap']} points below the best D on test"],
             size=20, bullets=True, space_after=8)
    footer(s, 5)
    NOTES[5] = ("[Speaker B] [5-minute version: skip this slide.] We use the UCI Human Activity Recognition data: 30 "
                "volunteers, six activities, and 561 features per window. The official split is by volunteer: "
                f"{N['NTrainVol']} people for training and {N['NTestVol']} others for testing. As our instructor advised, we tuned every hyperparameter, including D, on "
                "seven validation folds of three volunteers. A rule fixed in advance chose D-star, the smallest D "
                f"within half a point of the best: {N['Dstar']}. Only then did we touch the test set, and our code logs "
                f"every access. Validation predicted the test well: D-star is {N['DstarTestGap']} points below the best "
                "D on test. (About 40 seconds.)")

    # 6 ---- fault model
    s = prs.slides.add_slide(title_only)
    title(s, "One fault model for every model")
    card(s, Inches(0.6), Inches(1.6), Inches(6.3), Inches(1.6))
    text_box(s, Inches(0.85), Inches(1.75), Inches(5.9), Inches(1.4),
             [[("b′ = b XOR e", {"bold": True, "size": 32})],
              [("each stored bit i flips independently: e_{i} ~ Bernoulli(p)", {"size": 18, "color": INK2})]],
             size=20)
    text_box(s, Inches(0.6), Inches(3.5), Inches(6.3), Inches(3.2),
             [f"Same p, {N['NTrials']} trials per p, same {N['NTest']} test windows for every model",
              "Storage: float32 (32 bits per value), int8 (8 bits), HDC prototypes (1 bit)",
              "S1: faults in prototypes or weights.  S2: also in a stored copy of P"],
             size=20, bullets=True, space_after=12)
    card(s, Inches(7.3), Inches(1.6), Inches(5.4), Inches(4.75))
    text_box(s, Inches(7.55), Inches(1.8), Inches(5.0), Inches(0.5), ["Stored bits per model"], size=20, bold=True)
    rows = [("HDC 1-bit, D = 5,000", N["BitsHdcFiveK"]), ("Logistic regression, int8", N["BitsLrInt"]),
            ("Logistic regression, float32", N["BitsLrFp"]), ("MLP, float32", N["BitsMlpFp"])]
    for i, (lab, val) in enumerate(rows):
        yy = Inches(2.55) + i * Inches(0.85)
        text_box(s, Inches(7.55), yy, Inches(3.3), Inches(0.5), [lab], size=18)
        text_box(s, Inches(10.6), yy, Inches(1.9), Inches(0.5), [val], size=20, bold=True, align=PP_ALIGN.RIGHT,
                 color=HDC if i == 0 else INK)
    text_box(s, Inches(7.55), Inches(5.65), Inches(5.0), Inches(0.6),
             ["More stored bits means more flips at the same p"], size=16, color=INK2)
    footer(s, 6)
    NOTES[6] = ("[Speaker B] Every model faces one fault model: a pattern e flips each stored bit independently with "
                f"probability p, and the faulty model stores b XOR e. Every model gets the same p, {N['NTrials']} "
                "trials per p, and the same test windows. The baselines are stored as 32-bit floats and as 8-bit "
                "integers; HDC stores one bit per prototype element. A model with more stored bits suffers more flips "
                "at the same p, as in real faulty memory. Scenario S1 hits the prototypes or weights; S2 also hits a "
                "stored copy of P. (About 45 seconds.)")

    # 7 ---- main result
    s = prs.slides.add_slide(title_only)
    title(s, f"HDC survives a {N['RatioPFiveFlagVsBestInt']}× higher flip rate than any baseline")
    picture(s, FIG / "S1_main_result.png", Inches(0.95), Inches(1.4), w=Inches(11.4))
    stat(s, Inches(0.6), Inches(5.85), Inches(3.9), f"{N['AccPcHdcTenK']}%", "HDC (D = 10,000) at p = 0.1",
         big_size=28)
    stat(s, Inches(4.75), Inches(5.85), Inches(3.9), f"{N['BestBaseAtPc']}%", f"best baseline at p = 0.1 "
         f"({N['BestBaseAtPcName']})", color=INK, big_size=28)
    stat(s, Inches(8.9), Inches(5.85), Inches(3.9), "p@5 ≤ 10^{−4}", "for every float32 baseline", color=FAULT,
         big_size=28)
    footer(s, 7)
    NOTES[7] = ("[Speaker C] Here is the main result: test accuracy against the flip probability p, averaged over "
                f"{N['NTrials']} trials. The bold blue curves are binary HDC. On the left the baselines are float32: "
                "they collapse at p of 10 to the minus 4 or earlier. On the right they are int8: they last longer, "
                f"but each loses 5 points before p reaches 1 percent. HDC stays flat: at D = 10,000 it keeps "
                f"{N['AccPcHdcTenK']} percent at p = 0.1, where the best baseline has {N['BestBaseAtPc']}. HDC loses 5 "
                f"points only at p of about {N['PFiveIHdcTenK']}, {N['RatioPFiveFlagVsBestInt']} times the rate the "
                "most robust baseline tolerates. One honest detail: at p = 10 to the minus 3 the int8 MLP is still "
                "more accurate, because its clean accuracy is higher. (About 55 seconds.)")

    # 8 ---- what makes HDC robust
    s = prs.slides.add_slide(title_only)
    title(s, "1-bit storage makes HDC robust; MSB flips break floats")
    picture(s, FIG / "S2_controls_msb.png", Inches(0.6), Inches(1.45), w=Inches(12.1))
    stat(s, Inches(0.6), Inches(5.95), Inches(3.9), N["PFiveIHdcEightFiveK"], "p@5 of 8-bit HDC (1-bit: "
         f"{N['PFiveIHdcFiveK']})", color=RGBColor(0x6A, 0x4C, 0xE2), big_size=28)
    stat(s, Inches(4.75), Inches(5.95), Inches(3.9), f"{N['AucHdcTwoFiftySix']} → {N['AucHdcTwentyK']}",
         "robustness AUC, D = 256 → 20,000", big_size=28)
    stat(s, Inches(8.9), Inches(5.95), Inches(3.9), f"{N['AccLrFp']}% → {N['ETwoExpLrKOne']}%",
         "logistic regression after one bit-30 flip", color=FAULT, big_size=28)
    footer(s, 8)
    NOTES[8] = ("[Speaker C] Where does the robustness come from? On the left we keep the same HDC model and only "
                f"change how the prototypes are stored. With 8 bits it fails at p of about {N['PFiveIHdcEightFiveK']}, "
                "like the int8 baselines. So 1-bit storage is the key: a flipped prototype bit changes a dot product "
                "by only 2, while a flipped high-order int8 bit moves a value by 128 steps. A larger D adds robustness "
                "on top, as the middle number shows. On the right is our instructor's prediction about the most significant bit: one top-exponent "
                f"flip in a random float32 weight drops logistic regression from {N['AccLrFp']} to "
                f"{N['ETwoExpLrKOne']} percent, while HDC hardly notices 500 flips. The same flip in a float32 input "
                "feature breaks every model, HDC included: its robustness protects the stored model, not the input. "
                "(About 60 seconds.)")

    # 9 ---- theory vs experiment
    s = prs.slides.add_slide(title_only)
    title(s, "A simple Gaussian model predicts HDC's accuracy")
    picture(s, FIG / "S3_theory.png", Inches(0.6), Inches(1.5), w=Inches(7.3))
    card(s, Inches(8.2), Inches(1.6), Inches(4.5), Inches(4.9))
    text_box(s, Inches(8.45), Inches(1.8), Inches(4.05), Inches(4.6),
             [[("Flipped prototype bits:", {"bold": True})],
              "E[Ham′] = Ham·(1 − 2p) + Dp",
              "Var[Ham′] = Dp(1 − p)",
              [("The gap shrinks by 1 − 2p; the noise grows only like √D", {"color": INK2})],
              [(f"Prediction within {N['EThreeMaxGapGaussAll']} points of the measurement", {"bold": True,
                                                                                            "color": HDC})]],
             size=20, space_after=14)
    footer(s, 9)
    NOTES[9] = ("[Speaker C] [5-minute version: skip this slide.] We also wanted to understand the curves. When each "
                "prototype bit flips with probability p, the Hamming distance to a prototype becomes a sum of two "
                "binomials. The gap between the right and a wrong class shrinks by the factor 1 minus 2p, and the "
                "noise grows like the square root of D while the gap grows like D, so the signal-to-noise ratio grows "
                "with the square root of D. This Gaussian model, fed with each window's clean distances, predicts the "
                f"measured accuracy within {N['EThreeMaxGapGaussAll']} points at every p and D. (About 45 seconds.)")

    # 10 ---- accuracy-memory trade-off
    s = prs.slides.add_slide(title_only)
    title(s, f"The price: {N['GapHdcAllMin']}–{N['GapHdcAllMax']} points of clean accuracy")
    picture(s, FIG / "S4_memory.png", Inches(0.6), Inches(1.55), w=Inches(7.5))
    text_box(s, Inches(0.6), Inches(6.75), Inches(7.5), Inches(0.4),
             [f"Diamond = float32, circle = int8. LDA int8 ({N['AccLdaInt']}%) lies below the axis."], size=14,
             color=INK2)
    text_box(s, Inches(8.5), Inches(1.7), Inches(4.2), Inches(4.9),
             [f"Clean: HDC {N['AccHdcFiveK']}–{N['AccHdcTenK']}%, baselines {N['AccBaseMin']}–{N['AccBaseMax']}%",
              f"Nearest mean: {N['NmRaw']}% on raw features, {N['NmKernel']}% after lifting (D\u00a0→\u00a0∞)",
              f"HDC at D* stores {N['BitsHdcFiveK']} bits, like an int8 linear model",
              "Corrupted inputs: HDC has no consistent advantage"],
             size=20, bullets=True, space_after=14)
    footer(s, 10)
    NOTES[10] = ("[Speaker D] [5-minute version: skip this slide.] Robustness has a price. On clean data HDC reaches "
                 f"{N['AccHdcFiveK']} to {N['AccHdcTenK']} percent, the linear models and the MLP {N['AccBaseMin']} to "
                 f"{N['AccBaseMax']}. Our instructor asked how a nearest-mean classifier in a high dimension compares "
                 f"with other methods. With real-valued class means it reaches {N['NmRealTenK']} percent at D = 10,000 "
                 f"and {N['NmKernel']} percent in the limit of infinite D: better than nearest centroid's {N['NmRaw']} "
                 f"percent, but still {N['NmKernelToBest']} points below LDA. In memory, HDC at D-star needs about as "
                 "much as an int8 logistic regression. And corrupting the inputs instead of the model is a different "
                 "problem: there HDC has no consistent advantage. (About 45 seconds.)")

    # 11 ---- takeaways and limitations
    s = prs.slides.add_slide(title_only)
    title(s, "Takeaways")
    takeaways = [f"Binary HDC keeps its accuracy up to p ≈ {N['PFiveIHdcTenK']}; the best baseline only to "
                 f"{N['PFiveINcInt']}",
                 "Robustness comes from 1-bit storage first and dimension second",
                 f"Lifted nearest mean beats nearest centroid but stays {N['NmKernelToBest']} points behind LDA, "
                 "even as D\u00a0→\u00a0∞",
                 "One exponent-bit flip can halve a float32 model's accuracy; in a float32 input it breaks every model"]
    for i, t in enumerate(takeaways):
        y = Inches(1.5) + i * Inches(1.25)
        text_box(s, Inches(0.6), y, Inches(0.7), Inches(0.8), [str(i + 1)], size=36, bold=True, color=HDC)
        text_box(s, Inches(1.35), y + Inches(0.05), Inches(7.0), Inches(1.1), [t], size=20)
    card(s, Inches(8.7), Inches(1.6), Inches(4.0), Inches(3.3))
    text_box(s, Inches(8.95), Inches(1.8), Inches(3.55), Inches(3.0),
             [[("Limitations", {"bold": True})], "Simulated, independent flips", "One dataset",
              "Scales and code protected", f"Only {N['NTestVol']} test volunteers"],
             size=20, space_after=12)
    footer(s, 11)
    NOTES[11] = ("[Speaker D] Four takeaways. First, binary HDC keeps its accuracy up to a flip rate about "
                 f"{N['RatioPFiveFlagVsBestInt']} times higher than the best standard classifier. Second, 1-bit storage "
                 "matters most, and the dimension adds robustness on top. Third, to answer our instructor: the lifted "
                 f"nearest-mean rule beats nearest centroid but stays {N['NmKernelToBest']} points behind LDA, even with "
                 "infinite D. Fourth, he was right about off-the-shelf models: one flipped exponent bit can halve a "
                 "float32 model's accuracy, and in a float32 input it breaks every model. Our limits: simulated "
                 "independent flips, one dataset, protected scales and code, and only nine test volunteers. "
                 "(About 45 seconds.)")

    # 12 ---- closing (dark); the talk is a recorded video, so no live questions
    s = prs.slides.add_slide(blank)
    background(s, NAVY)
    bit_row(s, Inches(0.6), Inches(0.75), 32, Inches(0.3), flipped={1}, color=RGBColor(0x3A, 0x4A, 0x6B))
    text_box(s, Inches(0.6), Inches(2.3), Inches(12.1), Inches(1.3), ["Thank you"], size=48, color=WHITE, bold=True)
    text_box(s, Inches(0.6), Inches(3.8), Inches(12.1), Inches(1.4),
             ["Tanay Mihani  ·  Saket Ram Santhanam  ·  Shubham Bagdare  ·  Mohammad Ahmed",
              "Every result is in the report; the code is submitted with it (code.zip)"], size=22,
             color=RGBColor(0xCA, 0xDC, 0xFC), space_after=10)
    footer(s, 12, dark=True)
    NOTES[12] = ("[Speaker D] Thank you for watching. The report has every result in detail, and our code is "
                 "submitted with it. (About 10 seconds.)")

    for i, sl in enumerate(prs.slides, start=1):
        notes(sl, NOTES[i])
    return prs


SLIDE_TITLES = {1: "Title and team", 2: "Motivation", 3: "Research question", 4: "HDC in one picture",
                5: "Data and protocol", 6: "Fault model", 7: "Main result", 8: "What makes HDC robust",
                9: "Theory vs experiment", 10: "Accuracy-memory trade-off", 11: "Takeaways and limitations",
                12: "Closing"}
BLOCKS = [("Speaker A", [1, 2, 3]), ("Speaker B", [4, 5, 6]), ("Speaker C", [7, 8, 9]), ("Speaker D", [10, 11, 12])]
SKIP_5MIN = [3, 5, 9, 10]


def write_speaker_notes() -> None:
    """slides/speaker_notes.md: the talk track, grouped into four speaker blocks (from the same notes as the deck)."""
    spoken = sum(len(re.sub(r"\[[^\]]*\]|\(About \d+ seconds\.\)", "", NOTES[i]).split()) for i in NOTES)
    secs = sum(int(m) for i in NOTES for m in re.findall(r"\(About (\d+) seconds\.\)", NOTES[i]))
    lines = ["# Speaker notes: How Many Bits Can You Lose?", "",
             "Talk track for the recorded video presentation. The course allows at most 10 minutes (shorter is "
             f"fine). The notes have {spoken} spoken words; the per-slide times add up to about {secs / 60:.1f} "
             "minutes, which leaves a margin below 10:00. The team assigns the four speaker blocks. For a shorter "
             "video (about 5 minutes), skip slides " + ", ".join(map(str, SKIP_5MIN)) +
             " (marked below) and say the research question on slide 2.", "",
             "Every number here comes from `report/generated/numbers.json`, the same source as the report.", "",
             "## Recording the video", "",
             "1. Open `slides/EECE5644_Final_Presentation.pptx` in PowerPoint and record the narration slide by "
             "slide (Slide Show > Record Slide Show on a Mac; Record > From Beginning on Windows). A slide can be "
             "re-recorded without redoing the others, so each speaker can record their own block.",
             "2. Export with the recorded timings and narration: File > Export > MP4 (Mac) or File > Export > "
             "Create a Video (Windows), choosing \"Use Recorded Timings and Narrations\".",
             "3. A shared video call (for example Zoom) with screen sharing and cloud or local recording also works, "
             "if the team prefers to present live together.",
             "4. Before submitting: play the whole file once, check that every voice is audible, and check that "
             "the length is at most 10:00. One team member submits it together with the report PDF and the code.",
             ""]
    for block, slides in BLOCKS:
        lines += [f"## {block} (assign a name): slides {slides[0]}-{slides[-1]}", ""]
        for i in slides:
            mark = "  **[skip for a 5-minute video]**" if i in SKIP_5MIN else ""
            txt = re.sub(r"^\[Speaker [A-D]\]\s*", "", NOTES[i])
            txt = re.sub(r"\[5-minute version:[^\]]*\]\s*", "", txt)
            lines += [f"### Slide {i}: {SLIDE_TITLES[i]}{mark}", "", txt, ""]
    (ROOT / "slides" / "speaker_notes.md").write_text("\n".join(lines), encoding="utf-8")


def write_qa_prep() -> None:
    """slides/QA_prep.md: likely questions with short, honest answers (numbers from the report macros)."""
    q = [
        ("Why inject faults into the stored model and not into the input data?",
         "Our research question is about memory errors. The model stays in memory for the whole life of the device, "
         "so its bits are exposed to faults for years; a sensor window is new every 2.56 seconds. Corrupting the "
         "inputs tests a different property, robustness to noisy sensors. We ran that test too (report Section 5.2.9): "
         "there HDC has no consistent advantage. Under Gaussian noise it loses a little less than logistic regression "
         f"and the MLP, but with 40% of the features set to 0 it keeps {N['EFiveDropFortyHdcFiveK']}% while logistic "
         f"regression keeps {N['EFiveDropFortyLr']}%."),
        ("Does flipping the most significant bit of an input feature destroy the models too?",
         "It depends on the input format. In float32, yes, for every model: flipping bit 30 of one feature multiplies "
         "it by 2^128 (about 3.4 x 10^38), and with one such feature per window the baselines fall to "
         f"{N['EFiveFloatOneBaseMin']}-{N['EFiveFloatOneBaseMax']}% and HDC to "
         f"{N['EFiveFloatOneHdcMin']}-{N['EFiveFloatOneHdcMax']}%, close to a constant guess. The huge feature "
         "dominates every score; in HDC, P(x - mu) is dominated by one column of P, so the hypervector no longer "
         "depends on the window. In int8 the damage is bounded, because a bit-7 flip moves a feature by 128 steps "
         f"(about 1.0): one flipped feature per window costs at most {N['EFiveLossMsbOneMax']} points, ten cost "
         f"{N['EFiveLossMsbTenMin']}-{N['EFiveLossMsbTenMax']}. HDC's robustness protects the stored model, not the "
         "input."),
        ("Why split by volunteer instead of at random?",
         "Windows overlap by 50% and come from the same people, so a random split puts nearly identical windows in "
         "training and validation and inflates the scores. The official test set is a different group of volunteers, "
         f"so we tuned on 7 folds of 3 training volunteers each and tested once on the {N['NTestVol']} test volunteers."),
        ("How do you know the test set did not influence your choices?",
         "Only scripts run with a --final flag can load it, and every load is written to a log. The log has "
         f"{N['NTestAccess']} entries: a one-time integrity check of the downloaded files; the three final-stage "
         "scripts, after every choice was fixed; their re-run after we fixed a bug in a post-processing step (every "
         "trial reproduced exactly); and one run that added two analyses on the fixed models (the nearest-mean "
         "comparison and float32 input flips). D* was chosen by a rule fixed in advance on the validation folds, and "
         f"validation predicted the test well: D* is {N['DstarTestGap']} points below the best D on test, and the "
         f"best baseline on validation (LDA) is {N['BestBaselineTestGap']} points below the best on test."),
        ("Why int8, and why per-tensor quantization?",
         "Int8 is the standard compressed format for models on small devices, and it is the natural competitor of "
         "1-bit HDC. Symmetric per-tensor quantization is the simplest scheme. It costs at most "
         f"{N['QuantDeltaMaxOther']} points of clean accuracy, except for LDA, which falls to {N['AccLdaInt']}% because "
         "its coefficients are large and cancel each other. Per-channel scales would likely help LDA."),
        ("Is it fair to keep the HDC projection matrix fault-free?",
         "In scenario S1 we assume that hardware rebuilds the random matrix on the fly instead of storing it, which "
         "published HDC hardware does (Schmuck et al.). Scenario S2 drops that assumption and stores the matrix in the "
         f"same faulty memory. HDC then loses some robustness (AUC at D = 10,000 from {N['AucHdcTenK']} to "
         f"{N['AucHdcTenKSII']}), but it is still far ahead of every baseline: {N['AccPcHdcTenKSII']}% at p = 0.1."),
        ("Is the same flip probability fair to models of different sizes?",
         "Yes for our question: all models would sit in the same memory, where each bit fails with the same "
         "probability, so a model with more bits suffers more flips. That is a real cost of a large model. The "
         "MSB experiment (E2) also counts flips directly: one top-exponent flip in a random float32 weight lowers "
         f"logistic regression from {N['AccLrFp']}% to {N['ETwoExpLrKOne']}%."),
        ("Why is HDC less accurate on clean data?",
         "The projection is random, not learned, and the model stores only the signs of six prototypes. Even with "
         "retraining, a nearest-prototype rule in Hamming space is less flexible than a trained linear model or MLP. "
         f"The gap is {N['GapHdcFlagBest']} to {N['GapHdcDstarBest']} points against LDA (McNemar p < 10^-6)."),
        ("How does a nearest-mean classifier in a high dimension compare with other methods? (the instructor's question)",
         f"With real-valued class means of the lifted vectors it reaches {N['NmRealTwoFiftySix']}% at D = 256, "
         f"{N['NmRealTenK']}% at D = 10,000, and {N['NmKernel']}% in the limit of infinite D, which we compute "
         f"through the arc-cosine kernel. Nearest centroid without lifting has {N['NmRaw']}%, and LDA, logistic "
         f"regression, the SVM and the MLP have {N['AccBaseMin']}-{N['AccBaseMax']}%. So the lifting closes a quarter "
         f"to a third of the gap ({N['NmGapClosedTest']}% on test, {N['NmGapClosedVal']}% on validation), and a larger D "
         f"cannot close the rest. Retraining the prototypes on the same lifted vectors adds {N['NmRetrainOverRealFiveK']}"
         f"-{N['NmRetrainOverRealTenK']} points. A nearest-mean rule assumes a shared isotropic covariance; more "
         "dimensions do not remove that assumption."),
        ("What does the lifting / Bayes view add?",
         "Nearest centroid is the Bayes rule for Gaussian classes with equal priors and a shared isotropic covariance. "
         "For plus-or-minus-one vectors the squared distance is four times the Hamming distance, so single-pass HDC is "
         "the same nearest-mean rule applied to a random sign lifting, which approximates an angular (arc-cosine) "
         "kernel; retraining then tunes the prototypes. The lifting raises accuracy over nearest centroid on the raw "
         f"features ({N['AccHdcSingleFiveK']}% vs {N['AccNcFp']}% without retraining; significant over windows but not "
         "over volunteers), but none of our controls shows a robustness gain from it."),
        ("Then where does HDC's robustness come from?",
         "From 1-bit storage first: the same HDC model stored with 8-bit prototypes loses 5 points at p of about "
         f"{N['PFiveIHdcEightFiveK']}, like the int8 baselines. A flipped bit changes one dot product by exactly 2 out of "
         "D, while a flipped high-order bit in an int8 value moves it by 128 steps. The dimension adds robustness on "
         f"top: the AUC grows from {N['AucHdcTwoFiftySix']} at D = 256 to {N['AucHdcTwentyK']} at D = 20,000."),
        ("Does retraining make HDC less robust?",
         f"It depends on the flip rate. Retraining adds {N['RetrainGainDstar']} points of clean accuracy and a higher "
         f"AUC ({N['AucHdcFiveK']} vs {N['AucHdcSingleFiveK']}), but from p = {N['RetrainCrossPFiveK']} upward the "
         "single-pass model is more accurate, and its p@5 is higher "
         f"({N['PFiveIHdcSingleFiveK']} vs {N['PFiveIHdcFiveK']}). Retraining shrinks the margins of correctly "
         f"classified windows (median {N['MarginRetrainFiveK']} vs {N['MarginSingleFiveK']} of D), and small margins "
         "flip first under faults."),
        ("Why did you pick D = 5,000 and not 10,000?",
         "A rule fixed before the experiments: the smallest D whose validation accuracy is within 0.5 points of the "
         f"best. D = {N['Dstar']} met it. We also report D = 10,000, the setting of our proposal, everywhere."),
        ("How good is your theory?",
         "Each prototype flip changes a Hamming distance by plus or minus one, so the faulty distances are sums of "
         "binomials with mean Ham(1 - 2p) + Dp and variance Dp(1 - p). A Gaussian model built from each test "
         f"window's clean distances predicts the measured accuracy within {N['EThreeMaxGapGaussAll']} points at every p "
         "and D. The remaining gap comes from ties, Monte Carlo noise, and the shared fault pattern within a trial."),
        ("What would change on real hardware?",
         "Real faults can be correlated (bursts, stuck-at cells), can depend on the bit value, and can hit the code "
         "or the scales we protected. Real float32 arithmetic would also overflow more often than our float64 "
         "evaluation, which can only make the float32 baselines worse. HDC hardware would use XOR and popcount "
         "instead of our floating-point matrix products, so our timing numbers are not hardware numbers."),
        ("What are the main limitations?",
         "Simulated, independent flips; one dataset with engineered features; protected scales and code; per-tensor "
         f"int8 only; and only {N['NTestVol']} test volunteers, so intervals over windows understate the variation between "
         "people (we also report volunteer-level intervals). The selected retraining epochs for small D sit at the "
         "edge of the grid."),
        ("Did you use AI tools?",
         "[Left blank on purpose: answer with the AI-use statement the team writes into the report at submission.]"),
    ]
    lines = ["# Q&A preparation: How Many Bits Can You Lose?", "",
             "Likely questions with short, honest answers. Numbers come from the same results as the report.", ""]
    for i, (qq, a) in enumerate(q, 1):
        lines += [f"**{i}. {qq}**", "", a, ""]
    (ROOT / "slides" / "QA_prep.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    with timer() as t:
        prs = build()
        out = ROOT / "slides" / "EECE5644_Final_Presentation.pptx"
        out.parent.mkdir(exist_ok=True)
        prs.save(out)
        write_speaker_notes()
        write_qa_prep()
    record_runtime("07_build_slides", t["seconds"])
    print(f"Wrote {out.relative_to(ROOT)} ({len(prs.slides)} slides) in {t['seconds']:.1f} s")


if __name__ == "__main__":
    main()
