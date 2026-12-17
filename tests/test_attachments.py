from types import SimpleNamespace

import pytest
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from job_coach.agents import attachments
from job_coach.agents.attachments import save_attachment, use_saved_attachments


@pytest.fixture(autouse=True)
def uploads_dir(tmp_path, monkeypatch):
    path = tmp_path / "uploads"
    monkeypatch.setattr(attachments, "UPLOADS_DIR", path)
    return path


def _request(*parts: types.Part) -> LlmRequest:
    return LlmRequest(contents=[types.Content(role="user", parts=list(parts))])


def _pdf(data: bytes = b"%PDF-1.4 cv", name: str | None = "My CV.pdf") -> types.Part:
    return types.Part(inline_data=types.Blob(mime_type="application/pdf", data=data, display_name=name))


def test_attached_document_is_saved_and_replaced_by_its_path(uploads_dir):
    request = _request(types.Part(text="Analyse my CV against posting_ml_engineer.txt"), _pdf())
    use_saved_attachments(SimpleNamespace(state={}), request)
    parts = request.contents[0].parts
    assert parts[0].text.startswith("Analyse my CV")
    assert parts[1].inline_data is None
    saved = next(uploads_dir.iterdir())
    assert saved.read_bytes() == b"%PDF-1.4 cv"
    assert saved.name.startswith("My_CV_") and saved.suffix == ".pdf"
    assert parts[1].text == f"[Attached file My CV.pdf, saved at {saved}]"


def test_same_file_gets_the_same_path_and_different_files_do_not():
    first = save_attachment(_pdf().inline_data)
    again = save_attachment(_pdf().inline_data)
    other = save_attachment(_pdf(b"%PDF-1.4 other").inline_data)
    assert first == again and first != other


def test_extension_comes_from_the_type_when_the_file_has_no_name():
    docx = types.Blob(
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document", data=b"PK", display_name=None
    )
    assert save_attachment(docx).suffix == ".docx"
    assert save_attachment(types.Blob(mime_type="text/plain", data=b"Jane Doe")).suffix == ".txt"


def test_file_name_cannot_point_outside_the_uploads_folder(uploads_dir):
    path = save_attachment(_pdf(name="../../secret.pdf").inline_data)
    assert path.parent == uploads_dir and path.name.startswith("secret_")


def test_images_are_left_inline():
    image = types.Part(inline_data=types.Blob(mime_type="image/png", data=b"\x89PNG", display_name="photo.png"))
    request = _request(image)
    use_saved_attachments(SimpleNamespace(state={}), request)
    assert request.contents[0].parts[0].inline_data is not None
