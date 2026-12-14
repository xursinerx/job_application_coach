"""Tool: read a CV file (PDF, DOCX or TXT) and return its text."""

from pathlib import Path

from docx import Document
from pypdf import PdfReader

from ..config import MAX_CV_CHARS, PROJECT_ROOT, SAMPLES_DIR

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def _resolve(file_path: str) -> Path | None:
    """Find the file as given, then relative to the project root and samples/."""
    raw = Path(file_path.strip().strip('"').strip("'")).expanduser()
    candidates = [raw] if raw.is_absolute() else [Path.cwd() / raw, PROJECT_ROOT / raw, SAMPLES_DIR / raw]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _extract_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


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
    path = _resolve(file_path)
    if path is None:
        return {"status": "error", "error_message": f"CV file not found: {file_path}"}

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
    except Exception as exc:  # a corrupt file must not crash the agent run
        return {"status": "error", "error_message": f"Could not read {path.name}: {exc}"}

    text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not text:
        return {
            "status": "error",
            "error_message": f"No text found in {path.name}. It may be a scanned image; try a DOCX or TXT version.",
        }

    truncated = len(text) > MAX_CV_CHARS
    return {
        "status": "success",
        "file_name": path.name,
        "text": text[:MAX_CV_CHARS],
        "truncated": truncated,
    }
