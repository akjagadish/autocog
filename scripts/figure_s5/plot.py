"""Draw the SI panel at its original size in points."""

from pathlib import Path
import reportlab
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont

from .patterns import NOISE_LEVELS

names = {"ttb": "TTB", "tallying": "Tallying", "wadd": "WADD"}


def register_fonts(fonts):
    # Use the manuscript typeface when installed, or the bundled Vera family.
    folder = Path("/System/Library/Fonts/Supplemental") if fonts is None else fonts
    files = [folder / "Arial.ttf", folder / "Arial Bold.ttf"]
    if fonts is None and not all(p.is_file() for p in files):
        fallback = Path(reportlab.__file__).parent / "fonts"
        files = [fallback / "Vera.ttf", fallback / "VeraBd.ttf"]
    for key, path in zip(("R", "B"), files, strict=True):
        fm.registerFont(TTFont(key, str(path)))


ink = "#18292E"
teal = "#16695F"
muted = "#44565B"
rule = "#CFD9D9"
faint = "#F0F4F4"


class Page:
    def __init__(self, path, w, h, title):
        self.w = w
        self.h = h
        self.c = canvas.Canvas(str(path), pagesize=(w, h), invariant=True)
        self.c.setTitle(title)
        self.c.setAuthor("AutoCog")
        self.box(0, 0, w, h, "#FFFFFF")

    def text(self, x, y, s, pt, bold=False, al="center", color=ink):
        f = "B" if bold else "R"
        length = fm.stringWidth(s, f, pt)
        x = x - ({"center": 0.5, "left": 0, "right": 1}[al]) * length
        assert (
            -0.1 <= x
            and x + length <= self.w + 0.1
            and y - pt >= -1
            and y + 0.25 * pt <= self.h
        ), (s, x, y, length)
        self.c.setFillColor(HexColor(color))
        self.c.setFont(f, pt)
        self.c.drawString(x, self.h - y, s)

    def line(self, x, y, x1, y1, col=rule, w=0.7):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(w)
        self.c.line(x, self.h - y, x1, self.h - y1)

    def box(self, x, y, w, h, col):
        self.c.setFillColor(HexColor(col))
        self.c.rect(x, self.h - y - h, w, h, stroke=0, fill=1)

    def dot(self, x, y, on, r=4):
        self.c.setStrokeColor(HexColor(teal if on else "#99AAAD"))
        self.c.setFillColor(HexColor(teal if on else "#FFFFFF"))
        self.c.setLineWidth(0.85)
        self.c.circle(x, self.h - y, r, stroke=1, fill=1)

    def end(self):
        self.c.showPage()
        self.c.save()


def plot(path, summary, fonts=None):
    """Draw five circles per cell, with matches grouped to the left."""
    register_fonts(fonts)
    counts = {(r["rule"], float(r["noise"])): int(r["matches"]) for r in summary}
    page = Page(path, 364, 210, "Preference patterns by generating rule")
    page.box(291, 34, 72, 151, faint)
    page.text(182, 14.5, "Preference matches by generating rule", 14.2, True)
    page.text(210, 29, "Choices replaced at random", 11.6, color=muted)
    xx = [98, 171, 244, 327]
    page.text(4, 49, "Rule", 11.6, True, "left")
    for i, x in enumerate(xx):
        if i == 3:
            page.text(x, 43.7, "100%", 11.7, True)
        else:
            page.text(x, 49, ["0%", "50%", "75%"][i], 12.1, True)
    page.line(1, 56, 363, 56, "#98AAAC")
    for j, (k, name) in enumerate(names.items()):
        y = 68 + 37 * j
        page.text(4, y + 10, name, 12.2, False, "left")
        for x, n in zip(xx, NOISE_LEVELS, strict=True):
            hits = counts[k, n]
            for i in range(5):
                page.dot(x + 11.5 * (i - 2), y, i < hits, 4.04)
            page.text(x, y + 17, str(hits) + "/5", 11.5, color=ink)
    page.line(1, 165, 363, 165, "#98AAAC")
    page.text(4, 180, "All rules", 12.2, True, "left")
    for x, n in zip(xx, NOISE_LEVELS, strict=True):
        page.text(x, 180, str(counts["all", n]) + "/15", 12.2, True)
    page.dot(23, 199, True, 4.0)
    page.text(32, 203, "At least one finalist matched", 11.9, False, "left")
    page.dot(226, 199, False, 4.0)
    page.text(235, 203, "Neither matched", 11.9, False, "left")
    page.text(327, 53.5, "(control)", 9.9, color=muted)
    page.end()
