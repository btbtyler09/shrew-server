"""A sign in front of a number says what the number means. "σ ≤ 36 MPa" and "σ 36 MPa" have the
same words, so only a look at the signs finds the difference. Such a line is named, never added."""
from pathlib import Path

import pytest

from app import rasterizer
from app.coverage import check_page


def numbers(line, answer, *more):
    lines = [{"text": text, "kind": "body"} for text in (line, "The pump stands in the north hall.", *more)]
    found = check_page(lines, {"semantic_chunks": [{"content": f"{answer}\n\nThe pump stands in the north hall."}]})
    assert found.usable and not any(entry["sure"] for entry in found.lines)
    return [change for entry in found.lines for change in entry.get("numbers", [])]


@pytest.mark.parametrize("line, answer, file, there", [
    ("σ ≤ 36 MPa", "σ 36 MPa", "≤ 36", "36"),
    ("The stress is σ ≤ 36 MPa at the weld.", "The stress is $\\sigma 36$ MPa at the weld.", "≤ 36", "36"),
    ("Flow ≥ 1,250 gpm", "Flow 1250 gpm", "≥ 1,250", "1250"),
    ("Humidity < 60 %", "Humidity 60 %", "< 60", "60"),
    ("Pressure > 4.5 bar", "Pressure 4.5 bar", "> 4.5", "4.5"),
    ("Length 32.5 ± 0.5 mm", "Length 32.5 0.5 mm", "± 0.5", "0.5"),
    ("Weight ≈ 12 kg", "Weight 12 kg", "≈ 12", "12"),
    ("Limit ≤ -5 mm", "Limit -5 mm", "≤ 5", "5"),
    ("σ ≤ 36 MPa", "σ < 36 MPa", "≤ 36", "< 36"),
    ("Load ≤ 36 kN", "<table><tr><td>Load</td><td>36 kN</td></tr></table>", "≤ 36", "36"),
    ("The value of \u2206p is 4.2 kPa for each of the two filters in the line.", "The value of p is 4.2 kPa for each of the two filters in the line.", "Δp", "p"),
    ("The value of Δp is 4.2 kPa for each of the two filters in the line.", "The value of p is 4.2 kPa for each of the two filters in the line.", "Δp", "p"),
    ("The level is not more than ±10 percent of the span", "The level is not more than 10 percent of the span", "± 10", "10"),
    ("The coil of the first valve has 10 \u2126 and the coil of the second valve in the north hall has 24 V at all times.",
     "The coil of the first valve has 10 and the coil of the second valve in the north hall has 24 V at all times.", "10 Ω", "10"),
    ("The coil of the first valve has 10 kΩ and the coil of the second valve in the north hall has 24 V at all times.",
     "The coil of the first valve has 10 k and the coil of the second valve in the north hall has 24 V at all times.", "10 kΩ", "10 k"),
])
def test_a_lost_sign_is_named(line, answer, file, there):
    assert numbers(line, answer) == [{"file": file, "answer": there}]


@pytest.mark.parametrize("line, answer", [
    ("σ ≤ 36 MPa", "$\\sigma \\leq 36$ MPa"),
    ("σ ≤ 36 MPa", "$\\sigma\\le36\\,\\mathrm{MPa}$"),
    ("σ ≤ 36 MPa", "$\\sigma \\leqslant 36$ MPa"),
    ("σmax ≤ 36 MPa", "$\\sigma_{max} \\leq 36$ MPa"),
    ("σ ≤ 36 MPa", "σ &le; 36 MPa"),
    ("σ ≤ 36 MPa", "σ <= 36 MPa"),
    ("σ ≤ 36 MPa", "σ ⩽ 36 MPa"),
    ("Flow ≥ 1,250 gpm", "Flow ≥1250 gpm"),
    ("Humidity < 60 %", "<table><tr><td>Humidity</td><td>&lt; 60 %</td></tr></table>"),
    ("Humidity < 60 %", "Humidity \\< 60 %"),
    ("Humidity < 60 %", "Humidity $\\lt 60$ %"),
    ("Humidity < 60 %", "Humidity less than 60 %"),
    ("Pressure > 4.5 bar", "Pressure **> 4.5 bar**"),
    ("Length 32.5 ± 0.5 mm", "Length $32.5 \\pm 0.5$ mm"),
    ("Length 32.5 ± 0.5 mm", "Length 32.5 +/- 0.5 mm"),
    ("Length 32.5 +/- 0.5 mm", "Length 32.5 ± 0.5 mm"),
    ("Weight ≈ 12 kg", "Weight $\\approx 12$ kg"),
    ("Weight ≈ 12 kg", "Weight ~12 kg"),
    ("Weight ≈ 12 kg", "Weight $\\sim 12$ kg"),
    ("The value of \u2206p is 4.2 kPa", "The value of $\\Delta p$ is 4.2 kPa"),
    ("The value of \u2206p is 4.2 kPa", "The value of Δp is 4.2 kPa"),
    ("The value of \u2206p is 4.2 kPa", "The value of delta p is 4.2 kPa"),
    ("The coil has 10 \u2126 at 24 V", "The coil has $10\\,\\Omega$ at 24 V"),
    ("The coil has 10 kΩ at 24 V", "The coil has 10 kohm at 24 V"),
    ("The coil has 10 \u2126 at 24 V", "The coil has 10 $\\Omega$ at 24 V"),
])
def test_a_sign_in_another_form_is_the_same_sign(line, answer):
    assert not [change for change in numbers(line, answer) if set(change["file"]) & set("≤≥<>±≈ΔΩ")]


def test_a_number_without_a_word_beside_it_proves_nothing():
    """A piece of a formula stands alone on its line, and its number is on each page somewhere."""
    assert numbers("≤ 2", "See Figure 2 for the pump.") == []


def test_the_same_number_at_another_place_does_not_count():
    assert numbers("σ ≤ 36 MPa", "σ ≤ 36 MPa. The room has 36 seats, and 36 bolts are on the list.") == []


def test_the_line_itself_counts_when_the_number_stands_on_the_page_two_times():
    line, answer = "Load of the left beam ≤ 36 kN", "Load of the left beam 36 kN\n\nLoad of the right beam ≤ 36 kN"
    assert numbers(line, answer, "Load of the right beam ≤ 36 kN") == [{"file": "≤ 36", "answer": "36"}]


def test_a_page_whose_fonts_are_not_in_the_file(monkeypatch):
    """The picture has a gap in place of these signs (Ω, ∆, Ж, ≤, Chinese), so the model cannot read them."""
    monkeypatch.setenv("SHREW_RASTER_INPROC", "1")
    path = Path(__file__).parent / "fixtures" / "page-text-without-fonts.pdf"
    lines = rasterizer.extract_pdf_lines(str(path), [1])[1]["lines"]
    found = check_page(lines, {"semantic_chunks": [{"content": "plain Helvetica 12\n\n1 2\n\nµ Ł\n\nΩ µ Δ σ"}]})
    named = {entry["text"]: entry["sure"] for entry in found.lines}
    assert {"東京 圧力 12", "\u2126 \u00b5 \u2206 Ж ≤ Ł", "压力 容器"} <= set(named)
