"""Tool: read a CV file (PDF, DOCX or TXT) and return its text."""

import re
import unicodedata
from pathlib import Path

import pymupdf
from docx import Document

from ..config import MAX_CV_CHARS, MAX_POSTING_CHARS, PROJECT_ROOT, SAMPLES_DIR

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

LETTER_SPACED = re.compile(r"(?<!\S)((?:\S ){2,}\S)(?!\S)")


def _resolve(file_path: str) -> Path | None:
    """Find the file as given, then relative to the project root and samples/."""
    raw = Path(file_path.strip().strip('"').strip("'")).expanduser()
    candidates = [raw] if raw.is_absolute() else [Path.cwd() / raw, PROJECT_ROOT / raw, SAMPLES_DIR / raw]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _page_lines(page) -> list[tuple[float, float, float, str]]:
    """Every text line on the page as (x0, y0, x1, text)."""
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                x0, y0, x1, _ = line["bbox"]
                lines.append((x0, y0, x1, text))
    return lines


def _column_split(lines, page_width: float) -> float | None:
    """Return the x of the gap between two columns, or None for a one-column page.

    Picks the x in the middle half of the page that the fewest lines cross.
    It counts as a column gap only if almost no lines cross it and both
    sides hold a few lines.
    """
    best_x, best_crossings = None, len(lines)
    for x in range(int(page_width * 0.25), int(page_width * 0.75), 2):
        crossings = sum(1 for x0, _, x1, _ in lines if x0 < x < x1)
        if crossings < best_crossings:
            best_x, best_crossings = x, crossings
    if best_x is None or best_crossings > len(lines) * 0.1:
        return None
    left = sum(1 for x0, *_ in lines if x0 < best_x)
    if min(left, len(lines) - left) < 3:
        return None
    return best_x


def _extract_pdf(path: Path) -> str:
    """Read a PDF column by column, so two-column CV layouts keep their order."""
    pages = []
    with pymupdf.open(path) as doc:
        for page in doc:
            lines = _page_lines(page)
            split = _column_split(lines, page.rect.width)
            columns = [lines] if split is None else [
                [line for line in lines if line[0] < split],
                [line for line in lines if line[0] >= split],
            ]
            parts = []
            for column in columns:
                column.sort(key=lambda line: (round(line[1]), line[0]))
                parts.append("\n".join(line[3] for line in column))
            pages.append("\n\n".join(parts))
    text = "\n\n".join(pages)
    return LETTER_SPACED.sub(lambda m: m.group(1).replace(" ", ""), text)


def _extract_docx(path: Path) -> str:
    doc = Document(str(path))
    lines = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(lines)


def read_cv(file_path: str) -> dict:
    """Reads a candidate's CV file and returns its plain text.

    Use this whenever the user gives a path or file name of their CV.
    Supported formats: .pdf, .docx, .txt, .md. A bare file name is also
    looked up in the project's samples/ folder.

    Args:
        file_path: Absolute or relative path to the CV file, or a file name in samples/.

    Returns:
        A dict with "status" ("success" or "error"). On success it also has
        "file_name", "text" and "truncated"; on error, "error_message".
    """
    return _read_document(file_path, "CV", MAX_CV_CHARS)


def read_job_posting_file(file_path: str) -> dict:
    """Reads a job posting saved as a file and returns its plain text.

    Use this when the user gives a path or file name of a job posting
    (not a URL). Supported formats: .pdf, .docx, .txt, .md. A bare file
    name is also looked up in the project's samples/ folder.

    Args:
        file_path: Absolute or relative path to the posting file, or a file name in samples/.

    Returns:
        A dict with "status" ("success" or "error"). On success it also has
        "file_name", "text" and "truncated"; on error, "error_message".
    """
    return _read_document(file_path, "Job posting", MAX_POSTING_CHARS)


def _read_document(file_path: str, kind: str, max_chars: int) -> dict:
    path = _resolve(file_path)
    if path is None:
        return {"status": "error", "error_message": f"{kind} file not found: {file_path}"}

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        return {
            "status": "error",
            "error_message": f"Unsupported file type '{extension}'. Use PDF, DOCX or TXT.",
        }

    try:
        if extension == ".pdf":
            text = _extract_pdf(path)
        elif extension == ".docx":
            text = _extract_docx(path)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"status": "error", "error_message": f"Could not read {path.name}: {exc}"}

    text = unicodedata.normalize("NFKC", text)
    text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not text:
        return {
            "status": "error",
            "error_message": f"No text found in {path.name}. It may be a scanned image; try a DOCX or TXT version.",
        }

    truncated = len(text) > max_chars
    return {
        "status": "success",
        "file_name": path.name,
        "text": text[:max_chars],
        "truncated": truncated,
    }
