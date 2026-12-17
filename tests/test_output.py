from pathlib import Path

import pytest

from job_coach.tools import save_report
from job_coach.tools.output import NOT_APPROVED_NOTE, assemble_report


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


def test_finnish_letters_become_ascii():
    path = Path(save_report("aino_järvinen_ohjelmistokehittäjä", "x")["report_path"])
    assert path.name.startswith("aino_jarvinen_ohjelmistokehittaja_")


def test_empty_name_gets_default():
    path = Path(save_report("", "x")["report_path"])
    assert path.name.startswith("application_pack_")


def test_empty_content_is_rejected(output_dir):
    result = save_report("report", "   ")
    assert result["status"] == "error"
    assert list(output_dir.iterdir()) == []


def test_report_adds_letter_and_questions_from_state():
    state = {
        "cover_letter": "Dear team,\nHire me.",
        "letter_approved": True,
        "critic_feedback": "APPROVED",
        "interview_questions": "1. **Why us?**",
    }
    report = assemble_report("# Pack\n\n## Match report\nFit 70", state)
    assert report.index("## Match report") < report.index("## Cover letter") < report.index("## Likely interview questions")
    assert "Dear team,\nHire me." in report
    assert "1. **Why us?**" in report
    assert NOT_APPROVED_NOTE not in report and "APPROVED" not in report


def test_unapproved_letter_is_flagged_with_critic_notes():
    state = {"cover_letter": "Draft 3", "letter_approved": False, "critic_feedback": "1. Name the company."}
    report = assemble_report("# Pack", state)
    assert NOT_APPROVED_NOTE in report
    assert "1. Name the company." in report
    assert "## Likely interview questions" not in report


def test_sections_the_model_wrote_are_replaced_by_state():
    state = {
        "cover_letter": "Dear team, state version",
        "letter_approved": False,
        "critic_feedback": "1. Fix the opening.",
        "interview_questions": "1. **Why us?**",
    }
    content = (
        "# Pack\n\n## Match report\nFit 70\n\n"
        "## Cover Letter\nModel's own letter\n### Closing\nBest regards\n\n"
        "### Interview questions\n1. **Model question?**\n\n"
        "## Next steps\nApply soon"
    )
    report = assemble_report(content, state)
    assert "Model's own letter" not in report and "Best regards" not in report
    assert "Model question?" not in report
    assert "Fit 70" in report and "## Next steps\nApply soon" in report
    assert report.count("Dear team, state version") == 1
    assert NOT_APPROVED_NOTE in report and "1. Fix the opening." in report
    assert report.count("Why us?") == 1


def test_other_headings_that_mention_interview_questions_are_kept():
    content = "## Match report\n### How to prepare for interview questions on SQL\nPractise out loud.\n"
    report = assemble_report(content, {})
    assert "Practise out loud." in report


@pytest.mark.parametrize(
    "heading",
    [
        "## Top 10 interview questions",
        "## Sample interview questions",
        "# Interview questions:",
        "## Interview questions and answers",
        "## Interview questions (10)",
        "## Likely interview questions for Aino",
        "### Interview Questions & Answer Angles",
    ],
)
def test_model_written_questions_sections_are_replaced(heading):
    content = f"## Match report\nFit 70\n\n{heading}\n1. **Model question?**\n"
    report = assemble_report(content, {"interview_questions": "1. **Why us?**"})
    assert "Model question?" not in report
    assert report.count("Why us?") == 1 and "Fit 70" in report
