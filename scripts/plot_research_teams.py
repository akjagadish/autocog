# /// script
# requires-python = ">=3.11"
# dependencies = ["reportlab==5.0.0", "pymupdf==1.26.7"]
# ///
"""Draw Figure 6 from the registered comparison table.

    uv run --script scripts/plot_research_teams.py

With ReportLab and PyMuPDF installed, the script also runs with Python directly.
It writes Figure6.pdf (178 x 80 mm), Figure6.png and Figure6_600dpi.png.
For the manuscript typography, supply Arial.ttf and Arial Bold.ttf with
--font-dir. On macOS the script checks the system fonts automatically.
Otherwise it uses Helvetica.

By default the plotter reads results/research_teams/results_table.csv.
Pass a CSV path to use a separate analysis run instead.
The comparison column lists take-the-best,
tallying and weighted-additive, followed by the five anonymous comparisons
in their original order. Each metric (mse, lml) uses
the columns *_difference, *_interval_low, *_interval_high and *_outcome.
Team numbers refer to row positions within the five comparisons.
"""

import argparse
import csv
import math
from pathlib import Path

import pymupdf
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

DEFAULT_TABLE = (
    Path(__file__).resolve().parents[1] / "results/research_teams/results_table.csv"
)
DR = "Diminishing Returns WADD"
LABELS = ["Take-the-best", "Tallying", "Weighted-additive"] + [
    f"Team {i}" for i in range(1, 6)
]
REFS, TEAMS = range(3), range(3, 8)
METRICS = ("mse", "lml")
W, H = 178 * 72 / 25.4, 80 * 72 / 25.4
INK, GREY, GRID, WHITE = (
    "#142332",
    "#364758",
    "#D6DFE5",
    "#FFFFFF",
)
PALE = "#FDF5E6"
# Match the Study 2 finalist and reference colors in Figure 5.
SAND, OCHRE, SLATE, SAGE = "#F2CC8F", "#805611", "#3D405B", "#81B29A"
REF_COLORS = [SAGE, SLATE, "#999999"]
REF_LABEL_COLORS = ["#40735D", SLATE, "#696969"]
TEAM_COLOR = "#973F73"


def read_comparisons(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    expected = [f"{DR} and {s.lower()}" for s in LABELS[:3]] + [
        f"{DR} and a researcher-team model"
    ] * 5
    if [r["comparison"] for r in rows] != expected:
        raise ValueError(
            "Expected the three references in figure order, then five team rows"
        )
    return {(i, m): difference(row, m) for i, row in enumerate(rows) for m in METRICS}


def difference(row, m):
    """Convert comparison minus baseline to excess MSE or loss in LML."""
    v, lo, hi = [
        float(row[m + s]) for s in ("_difference", "_interval_low", "_interval_high")
    ]
    if m == "lml":
        v, lo, hi = -v, -hi, -lo
    if not all(map(math.isfinite, (v, lo, hi))) or not lo <= v <= hi:
        raise ValueError(f"Invalid {m} estimate or interval")
    if (lo <= 0 <= hi) != (row[m + "_outcome"] == "not clear"):
        raise ValueError(f"Inconsistent {m} interval and outcome")
    return v, lo, hi


def fmt(v, m):
    return f"{v:.{3 if m == 'mse' else 1}f}".replace("-", "−")


def marker_color(i):
    return REF_COLORS[i] if i in REFS else TEAM_COLOR


def ticks(m):
    return [0, 0.05, 0.1, 0.15] if m == "mse" else [0, 5, 10, 15]


def tickstr(t, m):
    return f"{t:.2f}" if m == "mse" and t else f"{t:g}"


def fonts(font_dir):
    if font_dir is None:
        font_dir = Path("/System/Library/Fonts/Supplemental")
        if not (font_dir / "Arial.ttf").is_file():
            return "Helvetica", "Helvetica-Bold"
    for face, name in [("AR", "Arial"), ("AB", "Arial Bold")]:
        pdfmetrics.registerFont(TTFont(face, str(font_dir / (name + ".ttf"))))
    return "AR", "AB"


class Figure6:
    """Draw both panels in points measured from the top left of the page."""

    def __init__(self, data, font_dir=None):
        self.data = data
        self.regular, self.bold = fonts(font_dir)

    def save(self, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "Figure6.pdf"
        self.boxes = []
        self.c = Canvas(str(path), pagesize=(W, H), pageCompression=1, invariant=1)
        self.c.setTitle("Figure 6 | Predictive performance on held-out choices")
        self.c.setAuthor("AutoCog")
        self.c.setLineJoin(1)
        self.draw()
        self.c.showPage()
        self.c.save()
        with pymupdf.open(path) as doc:
            page = doc[0]
            page.get_pixmap(dpi=180).save(path.with_suffix(".png"))
            page.get_pixmap(dpi=600).save(path.with_name(path.stem + "_600dpi.png"))
        return path

    def zero(self, x, y):
        r = 3.05
        self.poly(
            [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)],
            SAND,
            OCHRE,
            0.82,
        )

    def box(self, x, y, w, h, fill):
        self.c.setFillColor(HexColor(fill))
        self.c.rect(x, H - y - h, w, h, fill=1, stroke=0)

    def line(self, x, y, x2, y2, color=GRID, lw=0.5, dash=None):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(lw)
        self.c.setDash(dash or [])
        self.c.line(x, H - y, x2, H - y2)
        self.c.setDash([])

    def text(self, x, y, s, size=7.6, color=INK, bold=False, align="l", bg=None):
        font = self.bold if bold else self.regular
        w = pdfmetrics.stringWidth(s, font, size)
        x -= w * {"l": 0, "r": 1, "c": 0.5}[align]
        if not (0 <= x <= x + w <= W and size / 2 < y < H - size / 2):
            raise ValueError(f"Label outside the figure: {s}")
        for left, top, right, bottom, other in self.boxes:
            if (
                min(x + w, right) - max(x, left) > 0.3
                and min(y + 0.45 * size, bottom) - max(y - 0.45 * size, top) > 0.4
            ):
                raise ValueError(("Overlapping labels", other, s, x, y))
        self.boxes.append((x, y - 0.45 * size, x + w, y + 0.45 * size, s))
        if bg:
            self.box(x - 1.3, y - size * 0.6, w + 2.6, size * 1.2, bg)
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(x, H - y - size * 0.334, s)
        return x + w

    def poly(self, coords, color, edge=None, lw=0.8):
        p = self.c.beginPath()
        p.moveTo(coords[0][0], H - coords[0][1])
        for x, y in coords[1:]:
            p.lineTo(x, H - y)
        p.close()
        self.c.setFillColor(HexColor(color))
        if edge:
            self.c.setStrokeColor(HexColor(edge))
            self.c.setLineWidth(lw)
        self.c.drawPath(p, fill=1, stroke=int(bool(edge)))

    def mark(self, x, y, i, opened=False, r=2.15):
        color = marker_color(i)
        if i < 3:
            edge = {SAGE: "#46715C", "#999999": "#5D6164"}.get(color)
            if edge:
                self.c.setStrokeColor(HexColor(edge))
                self.c.setLineWidth(0.48)
            self.c.setFillColor(HexColor(color))
            self.c.circle(x, H - y, r, fill=1, stroke=int(bool(edge)))
        else:
            a = r * (1.07 if opened else 1.22)
            self.poly(
                [(x - a, y), (x, y - a), (x + a, y), (x, y + a)],
                WHITE if opened else color,
                color if opened else None,
                0.92,
            )

    def arrow(self, x, y, x2, y2, color, lw=0.85):
        ux, uy = x2 - x, y2 - y
        mag = math.hypot(ux, uy)
        ux, uy = ux / mag, uy / mag
        self.line(x, y, x2 - 2 * ux, y2 - 2 * uy, color, lw)
        self.poly(
            [
                (x2, y2),
                (x2 - 4 * ux + 2 * uy, y2 - 4 * uy - 2 * ux),
                (x2 - 4 * ux - 2 * uy, y2 - 4 * uy + 2 * ux),
            ],
            color,
        )

    def ci_plot(self, i, m, y, scale):
        v, lo, hi = self.data[i, m]

        color = marker_color(i)
        shade = {SAGE: "#54826C", "#999999": "#707477"}.get(color, color)
        self.line(scale(lo), y, scale(hi), y, shade, 1.2)
        for end in (scale(lo), scale(hi)):
            self.line(end, y - 3, end, y + 3, shade, 0.8)
        self.mark(scale(v), y, i, lo <= 0 <= hi, 1.9 if m == "mse" else 2.1)

    def subheading(self, x, y, letter, title, unit):
        self.text(x, y, letter, 10.7, INK, True)
        self.text(x + 13, y, title, 9.25, INK, True)
        self.text(x + 13, y + 11, unit, 7.65, GREY)

    def headers(self, x1, x2):
        self.subheading(
            x1, 8, "A", "Aggregate choice proportions", "Mean squared error (MSE)"
        )
        self.subheading(
            x2,
            8,
            "B",
            "Individual choice patterns",
            "Log marginal likelihood (LML) in nats per participant",
        )

    def note(self, y, first, second):
        self.line(4, y - 7, W - 4, y - 7)
        self.text(5, y, first, 7.05, GREY)
        self.text(W - 5, y, second, 7.05, GREY, align="r")

    def estimate_label(self, x, y, i, m):
        v, lo, hi = (fmt(a, m) for a in self.data[i, m])
        ci = f"[{lo}, {hi}]"
        self.text(x, y, v, 7.4, INK, True, "r")
        self.text(x + 3, y, ci, 7.1, GREY)

    def group(self, y, ids, ys):
        color = GREY if ids == REFS else TEAM_COLOR
        title = "Reference models" if ids == REFS else "Research teams"
        self.text(5, y, title, 8.1, color, True)
        for i, cy in zip(ids, ys):
            self.text(
                5, cy, LABELS[i], 7.7, REF_LABEL_COLORS[i] if i < 3 else TEAM_COLOR
            )
        return dict(zip(ids, ys))

    def draw(self):
        self.headers(104, 306)
        self.text(5, 13, "Model", 9.25, INK, True)
        self.line(3, 28, W - 3, 28, "#C8CFD4", 0.5)
        self.text(5, 36, "AutoCog", 8.15, OCHRE, True)
        self.box(2, 43, W - 4, 15, PALE)
        self.text(5, 50.5, DR, 7.37, OCHRE, True)
        ys = self.group(68, REFS, [81, 95, 109]) | self.group(
            125, TEAMS, [138, 152, 166, 180, 194]
        )
        for m, x0, x1, n in [("mse", 112, 218, 243), ("lml", 314, 418, 443)]:
            ts = ticks(m)

            def scale(t):
                return x0 + (x1 - x0) * t / ts[-1]

            for t in ts:
                x = scale(t)
                self.line(
                    x,
                    43 if not t else 61,
                    x,
                    201,
                    OCHRE if not t else GRID,
                    0.76 if not t else 0.45,
                    [2.4, 1.9] if not t else None,
                )
                self.text(
                    x, 207.5, tickstr(t, m), 7.35, OCHRE if not t else GREY, not t, "c"
                )
            direction = (
                "Increase in prediction error"
                if m == "mse"
                else "Loss in log marginal likelihood"
            )
            end = self.text(x0 - 8, 36, direction, 7.1, GREY)
            self.arrow(end + 3, 36, x1 - 1, 36, GREY, 0.8)
            self.text(n - 19, 36, "Difference [95% CI]", 7.2, GREY, True)
            self.zero(x0, 50.5)
            self.text(n, 50.5, "0", 7.85, OCHRE, True, "r")
            self.text(n + 3, 50.5, "(baseline)", 7.2, GREY)
            for i, y in ys.items():
                _, lo, hi = self.data[i, m]
                if lo > ts[-1]:
                    self.text(
                        x1 - 35, y, "Off scale", 7.2, TEAM_COLOR, False, "r", WHITE
                    )
                    self.arrow(x1 - 30, y, x1, y, TEAM_COLOR, 1.15)
                elif scale(lo) < x0 - 5 or hi > ts[-1]:
                    raise ValueError(f"{LABELS[i]} interval exceeds the fixed {m} axis")
                else:
                    self.ci_plot(i, m, y, scale)
                self.estimate_label(n, y, i, m)
        self.note(
            220,
            "Each team comparison uses the other four teams’ data. Reference comparisons use all five teams’ data.",
            "Open diamond = 95% bootstrap CI includes zero.",
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "table",
        type=Path,
        nargs="?",
        default=DEFAULT_TABLE,
        help="Results CSV (defaults to the anonymized Figure 6 table in the repository)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("paper_figures"))
    parser.add_argument(
        "--font-dir", type=Path, help="Directory with Arial.ttf and Arial Bold.ttf"
    )
    args = parser.parse_args()
    figure = Figure6(read_comparisons(args.table), args.font_dir)
    print(figure.save(args.out_dir))


if __name__ == "__main__":
    main()
