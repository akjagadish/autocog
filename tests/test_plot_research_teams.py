"""Exercise the Figure 6 renderer with synthetic comparisons only."""

import csv

import pytest

pytest.importorskip("reportlab")
pymupdf = pytest.importorskip("pymupdf")
from scripts import plot_research_teams as plot  # noqa: E402


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "results_table.csv"
    names = ["take-the-best", "tallying", "weighted-additive"] + [
        "a researcher-team model"
    ] * 5
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "comparison",
                "mse_difference",
                "mse_interval_low",
                "mse_interval_high",
                "mse_outcome",
                "lml_difference",
                "lml_interval_low",
                "lml_interval_high",
                "lml_outcome",
            ]
        )
        for i, name in enumerate(names):
            mse = (
                (0.005, -0.003, 0.013, "not clear")
                if i == 5
                else (0.01 * (i + 1), 0.01 * i + 0.005, 0.01 * i + 0.015, "clear")
            )
            lml = (-27, -31, -20) if i == 4 else (-3, -5, -2)
            writer.writerow(
                [f"Diminishing Returns WADD and {name}", *mse, *lml, "clear"]
            )
    return path


def test_pairing_and_loss_direction(table):
    data = plot.read_comparisons(table)
    assert len(data) == 16
    assert data[4, "mse"] == pytest.approx((0.05, 0.045, 0.055))
    # A loss reverses the signs and exchanges the two interval endpoints.
    assert data[4, "lml"] == (27, 20, 31)
    assert data[5, "mse"] == (0.005, -0.003, 0.013)


def test_reference_order(table):
    rows = table.read_text().splitlines()
    rows[1], rows[2] = rows[2], rows[1]
    table.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="figure order"):
        plot.read_comparisons(table)


def test_vector_figure(table, tmp_path):
    figure = plot.Figure6(plot.read_comparisons(table), font_dir=None)
    path = figure.save(tmp_path / "figures")
    with pymupdf.open(path) as doc:
        assert len(doc) == 1
        page = doc[0]
        assert not page.get_images()
        assert (page.rect.width, page.rect.height) == pytest.approx(
            (178 * 72 / 25.4, 80 * 72 / 25.4)
        )
        text = " ".join(page.get_text().split())
        assert text.count("(baseline)") == 2
        assert text.count("Off scale") == 1
        assert "27.0 [20.0, 31.0]" in text
        assert "0.005 [−0.003, 0.013]" in text
        team_labels = [
            span
            for block in page.get_text("dict")["blocks"]
            for line in block["lines"]
            for span in line["spans"]
            if span["text"].startswith("Team ")
        ]
        assert [s["text"] for s in team_labels] == [f"Team {i}" for i in range(1, 6)]
        assert all(s["color"] == 0x973F73 for s in team_labels)
    for name in ("Figure6.png", "Figure6_600dpi.png"):
        assert (path.parent / name).is_file()
