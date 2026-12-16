import pymupdf
from docx import Document

from job_coach.tools import read_cv, read_job_posting_file


def make_pdf(path, lines):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    for x, y, text in lines:
        page.insert_text((x, y), text, fontsize=11)
    doc.save(path)
    doc.close()


def test_txt(tmp_path):
    cv = tmp_path / "cv.txt"
    cv.write_text("Jane Doe\nPython developer", encoding="utf-8")
    result = read_cv(str(cv))
    assert result["status"] == "success"
    assert result["file_name"] == "cv.txt"
    assert "Python developer" in result["text"]
    assert result["truncated"] is False


def test_docx_with_table(tmp_path):
    cv = tmp_path / "cv.docx"
    doc = Document()
    doc.add_paragraph("Jane Doe")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Skills"
    table.rows[0].cells[1].text = "Python, SQL"
    doc.save(cv)
    result = read_cv(str(cv))
    assert result["status"] == "success"
    assert "Jane Doe" in result["text"]
    assert "Skills | Python, SQL" in result["text"]


def test_pdf_one_column_keeps_order(tmp_path):
    cv = tmp_path / "cv.pdf"
    make_pdf(cv, [(50, 80 + 20 * i, f"Line number {i} of a normal single column CV page") for i in range(8)])
    text = read_cv(str(cv))["text"]
    positions = [text.index(f"Line number {i} ") for i in range(8)]
    assert positions == sorted(positions)


def test_pdf_two_columns_read_left_then_right(tmp_path):
    cv = tmp_path / "cv.pdf"
    lines = []
    for i in range(6):
        lines.append((40, 100 + 20 * i, f"LEFT{i}"))
        lines.append((320, 100 + 20 * i, f"RIGHT{i}"))
    make_pdf(cv, lines)
    text = read_cv(str(cv))["text"]
    last_left = max(text.index(f"LEFT{i}") for i in range(6))
    first_right = min(text.index(f"RIGHT{i}") for i in range(6))
    assert last_left < first_right


def test_pdf_letter_spaced_heading_is_joined(tmp_path):
    cv = tmp_path / "cv.pdf"
    make_pdf(cv, [(50, 100, "S K I L L S"), (50, 120, "Python and SQL")])
    text = read_cv(str(cv))["text"]
    assert "SKILLS" in text
    assert "Python and SQL" in text


def test_pdf_without_text(tmp_path):
    cv = tmp_path / "scan.pdf"
    make_pdf(cv, [])
    result = read_cv(str(cv))
    assert result["status"] == "error"
    assert "No text found" in result["error_message"]


def test_long_cv_is_truncated(tmp_path, monkeypatch):
    monkeypatch.setattr("job_coach.tools.documents.MAX_CV_CHARS", 100)
    cv = tmp_path / "cv.txt"
    cv.write_text("x" * 500, encoding="utf-8")
    result = read_cv(str(cv))
    assert len(result["text"]) == 100
    assert result["truncated"] is True


def test_posting_file_uses_posting_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("job_coach.tools.documents.MAX_CV_CHARS", 10)
    monkeypatch.setattr("job_coach.tools.documents.MAX_POSTING_CHARS", 100)
    posting = tmp_path / "posting.txt"
    posting.write_text("x" * 500, encoding="utf-8")
    result = read_job_posting_file(str(posting))
    assert len(result["text"]) == 100
    assert result["truncated"] is True


def test_missing_file():
    result = read_cv("does_not_exist.pdf")
    assert result["status"] == "error"
    assert "not found" in result["error_message"]


def test_unsupported_extension(tmp_path):
    cv = tmp_path / "cv.png"
    cv.write_bytes(b"\x89PNG")
    result = read_cv(str(cv))
    assert result["status"] == "error"
    assert "Unsupported" in result["error_message"]


def test_bare_name_is_found_in_samples():
    assert read_cv("posting_ml_engineer.txt")["status"] == "success"


def test_ligatures_are_split_into_letters(tmp_path):
    cv = tmp_path / "cv.txt"
    cv.write_text("Proﬁle: ﬂuent in Workﬂow tools, Järvenpää", encoding="utf-8")
    assert read_cv(str(cv))["text"] == "Profile: fluent in Workflow tools, Järvenpää"


def test_sample_cvs_are_readable():
    pdf = read_cv("cv_aino_virtanen.pdf")
    assert pdf["status"] == "success"
    assert "Profile" in pdf["text"] and "scikit-learn" in pdf["text"]

    docx = read_cv("cv_mikko_korhonen.docx")
    assert docx["status"] == "success"
    assert "BI | Power BI, DAX" in docx["text"]
