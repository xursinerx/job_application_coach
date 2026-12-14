from pathlib import Path

import pytest

from job_coach.tools import save_report


@pytest.fixture(autouse=True)
def output_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("job_coach.tools.output.OUTPUT_DIR", tmp_path)
    return tmp_path


def test_saves_markdown(output_dir):
    result = save_report("jane_doe_ml_engineer", "# Report\n\nHello")
    assert result["status"] == "success"
    path = Path(result["report_path"])
    assert path.parent == output_dir
    assert path.name.startswith("jane_doe_ml_engineer_")
    assert path.suffix == ".md"
    assert path.read_text(encoding="utf-8") == "# Report\n\nHello"


@pytest.mark.parametrize("name", ["../../evil", "C:\\Windows\\evil.md", "a/b/evil.txt"])
def test_cannot_write_outside_output_dir(output_dir, name):
    path = Path(save_report(name, "x")["report_path"])
    assert path.parent == output_dir
    assert path.name.startswith("evil_")


def test_unsafe_characters_are_replaced():
    path = Path(save_report("Jane Doe: ML/Engineer?", "x")["report_path"])
    assert " " not in path.name and ":" not in path.name and "?" not in path.name


def test_empty_name_gets_default():
    path = Path(save_report("", "x")["report_path"])
    assert path.name.startswith("application_pack_")


def test_empty_content_is_rejected(output_dir):
    result = save_report("report", "   ")
    assert result["status"] == "error"
    assert list(output_dir.iterdir()) == []
