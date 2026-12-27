"""Faults of the second review: each was seen on the code before."""
import pytest


def _page(n, chunks, figures=(), tables=()):
    return {"page": n, "ok": True, "data": {"metadata": {}, "summary": "", "figures": list(figures), "tables": list(tables), "semantic_chunks": [
        {"title": None, "keywords": [], "section_type": "other", **c} for c in chunks]}}


@pytest.mark.parametrize("title,table,body,whole", [
    ("Test", "component", "", True), ("Component", "", "", True), ("Test", "", " Each component is new.", True), ("Test", "", "", False)])
def test_a_cut_word_is_joined_and_never_lost(title, table, body, whole):
    import copy
    from app import assembly, last_look
    tables = [{"caption": "", "html": f"<table><tr><td>{table}</td><td>4</td></tr></table>", "bbox": [100, 300, 900, 500]}] if table else []
    pages = [_page(1, [{"title": title, "content": "Before the test starts we look at the main compo-"}]),
             _page(2, [{"content": "nent is tested." + body}], tables=tables)]
    doc = assembly.assemble_document("d", "f.pdf", "s", copy.deepcopy(pages), None)
    assert ("main component is tested" if whole else "main compo-nent is tested") in doc["chunks"][0]["content"]
    assert last_look.lost(copy.deepcopy(pages), doc) == []


def test_a_hyphen_that_stays_is_not_lost_when_the_word_comes_in_later():
    from app import assembly, last_look
    pages = [_page(1, [{"content": "We look at the main compo-"}]), _page(2, [{"content": "nent is tested."}])]
    doc = assembly.assemble_document("d", "f.pdf", "s", pages, None)
    doc["chunks"].append({"chunk_id": "x", "title": None, "content": "Each component is new.", "page": 2, "pages": [2], "keywords": [], "section_type": "other"})
    assert last_look.lost(pages, doc) == []


def test_the_answer_names_the_unsure_pages():
    from app import server
    from app.pipeline import PipelineResult
    named = [{"page": 3, "reason": "repeated_text"}]
    result = PipelineResult(clean_markdown="x", structured_json={}, processing_log={"unsure_pages": named})
    assert server._build_response(result, True)["processing_log"]["unsure_pages"] == named


@pytest.fixture
def scans(tmp_path):
    from PIL import Image
    for n in (2, 8):
        Image.new("RGB", (800, 1000), "white").save(tmp_path / f"h{n}.png")
    return {n: str(tmp_path / f"h{n}.png") for n in (2, 8)}


def _markdown(pages, scans, tmp_path):
    from app import assembly, structured_pipeline
    doc = assembly.assemble_document("d", "f.pdf", "s", pages, scans, crops_dir=str(tmp_path))
    return doc, dict(zip([p["page"] for p in pages], structured_pipeline.synthesize_markdown(doc).split("</page")))


def test_a_section_with_the_name_of_a_picture_of_another_page_keeps_its_heading(scans, tmp_path):
    figure = {"caption": "System Architecture", "bbox": [100, 100, 900, 600], "description": "x"}
    _, parts = _markdown([_page(2, [{"title": "System Architecture", "content": "The system has three parts."}]),
                          _page(8, [{"title": "Results", "content": "The result is good."}], [figure])], scans, tmp_path)
    assert "## System Architecture" in parts[2] and "img:" not in parts[2] and "(img:1)" in parts[8]


def test_a_list_of_figures_does_not_take_the_picture(scans, tmp_path):
    from app import structured_pipeline
    caption = "Figure 3. Pump layout"
    doc, parts = _markdown([_page(2, [{"title": "List of figures", "content": "See below."}, {"content": caption}]),
                            _page(8, [{"content": caption}, {"title": "Results", "content": "The result is good."}],
                                  [{"caption": caption, "bbox": [100, 100, 900, 600], "description": "x"}])], scans, tmp_path)
    assert caption in parts[2] and "img:" not in parts[2]
    assert parts[8].index("(img:1)") < parts[8].index("Results") and parts[8].count(caption) == 1
    assert list(structured_pipeline._caption_placeholders(doc)) == ["p8_c1"]


def test_a_caption_on_a_later_page_of_a_joined_table_is_a_caption():
    from app import structured_pipeline
    chunk = {"chunk_id": "a", "title": None, "content": "Table 4. Limits", "page": 5, "pages": [5]}
    doc = {"figures": [], "tables": [{"caption": "Table 4. Limits", "page": 4, "pages": [4, 5]}],
           "chunks": [chunk, {**chunk, "chunk_id": "b", "page": 9, "pages": [9]}]}
    assert list(structured_pipeline._caption_placeholders(doc)) == ["a"]


@pytest.mark.parametrize("size", [(1, 5000), (5000, 1), (1, 1)])
def test_a_line_gives_no_crop(size):
    from PIL import Image
    from app import assembly
    assert assembly.crop_bbox(Image.new("RGB", size), [100, 100, 900, 900]) is None
    assert assembly.crop_bbox(Image.new("RGB", (8, 4000)), [100, 100, 900, 900]).size == (7, 3200)


@pytest.mark.parametrize("page,line,there", [
    ("Pressure is allowed in the vessel during normal inspection.", "No pressure is allowed in the vessel during normal inspection.", False),
    ("The valve is opened before the test starts. Note the time.", "Not the valve is opened before the test starts.", False),
    ("No pressure is allowed in the vessel during normal inspection.", "No pressure is allowed in the vessel during normal inspection.", True),
    ("No pressure is allowed in the vessel and in all of the lines beside it during normal inspection work.",
     "No pressure is allowed in the vessel and in all of the lines beside it during a normal inspection work.", True)])
def test_a_lost_no_at_the_start_of_a_line(page, line, there):
    from app.coverage import PRESENT, PageIndex
    assert (PageIndex(page).state(line) == PRESENT) == there


@pytest.mark.parametrize("start,own", [
    ("3. Do not open the valve", True), ("5. OIL PUMP", True), ("4.2 OIL PUMP", True), ("4.2 GAS SUPPLY SYSTEM", True),
    ("1.2.3 DO NOT OPEN", True), ("4.2 INSTALLATION", True), ("4.2 Installation", True), ("4.2 In", False), ("4.2 In service inspection", False),
    ("4.2 bar at all times", False), ("4.2 MPa at the pump", False), ("4.2 BAR AT ALL TIMES", False), ("4.2 GPM MINIMUM FLOW", False),
    ("4.2 PSI MAXIMUM PRESSURE", False), ("4.2 RPM MOTOR SPEED", False), ("4.2 MM THICK PLATE", False), ("4.2 KW MOTOR", False),
    ("150.5 PSIG", False), ("4.2 AT THE PUMP", False), ("4.2 TO THE PUMP", False), ("4.2 SCM PER HOUR", False), ("2. DN 50 pipe", False),
    ("12 bolts are needed", False)])
def test_what_starts_a_part_of_its_own(start, own):
    from app import assembly
    assert assembly._starts_like_continuation(start) != own


_TWENTY = range(20)


@pytest.mark.parametrize("text,first,last", [
    ("Name;Weight, kg;Price\n" + "".join(f"M{i};1,5;{i},25\n" for i in _TWENTY), ["Name", "Weight, kg", "Price"], ["M19", "1,5", "19,25"]),
    ("Name;Weight, kg\n" + "".join(f"M{i};{i},25\n" for i in _TWENTY), ["Name", "Weight, kg"], ["M19", "19,25"]),
    ('Name;City;Price\n"Smith, John";Berlin;12,50\n' + "".join(f"M{i};Bonn;{i},25\n" for i in _TWENTY), ["Name", "City", "Price"], ["M19", "Bonn", "19,25"]),
    # Comma files with a semicolon in a text stay as they are.
    ("Name,Note\n" + "".join(f"A{i},x;y\n" for i in _TWENTY), ["Name", "Note"], ["A19", "x;y"]),
    ("x,y;z\n" + "".join(f"{i},2;3\n" for i in _TWENTY), ["x", "y;z"], ["19", "2;3"]),
    ("Name, first;last\n" + "".join(f"A{i}, b;c\n" for i in _TWENTY), ["Name", " first;last"], ["A19", " b;c"]),
    ("Id,Range;Unit\n" + "".join(f"{i},5;bar\n" for i in _TWENTY), ["Id", "Range;Unit"], ["19", "5;bar"]),
    ("Name,Price\n" + "".join(f'A{i},"{i},25"\n' for i in _TWENTY), ["Name", "Price"], ["A19", "19,25"])])
def test_the_sign_of_a_csv_with_decimal_commas(tmp_path, text, first, last):
    from app import text_extract
    (tmp_path / "a.csv").write_text(text, encoding="utf-8")
    rows = text_extract.read_csv(str(tmp_path / "a.csv")).rows
    assert rows[0] == first and rows[-1] == last


def test_a_chart_with_more_values_than_names_keeps_its_names(tmp_path):
    import openpyxl
    from openpyxl.chart import BarChart, Reference, Series
    from openpyxl.chart.data_source import AxDataSource, StrRef
    from app import spreadsheet_extract
    book = openpyxl.Workbook()
    for row in [("a", 1, "x", 5), ("b", 2, "y", 6), ("c", 3, "z", 7), (None, 4, None, 8)]:
        book.active.append(row)
    chart = BarChart()
    for values, names in ((2, "A"), (4, "C")):
        series = Series(Reference(book.active, min_col=values, min_row=1, max_row=4), title=f"S{values}")
        series.cat = AxDataSource(strRef=StrRef(f=f"Sheet!${names}$1:${names}$3"))
        chart.series.append(series)
    book.active.add_chart(chart, "H2")
    book.save(tmp_path / "a.xlsx")
    text = spreadsheet_extract.read_workbook(str(tmp_path / "a.xlsx"), str(tmp_path))[0].charts[0]
    for line in ("| a | 1 |", "| c | 3 |", "|  | 4 |", "| x | 5 |", "|  | 8 |"):
        assert line in text
