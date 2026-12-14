import json

from types import SimpleNamespace

from job_coach.agents.output_cleanup import (
    extract_json_object,
    finalise_critic_feedback,
    normalise_gap_report,
    strip_code_fences,
)


def test_strip_code_fences():
    assert strip_code_fences("```json\n{\"a\": 1}\n```") == '{"a": 1}'
    assert strip_code_fences("```\nDear team,\n```  ") == "Dear team,"
    assert strip_code_fences("  plain text  ") == "plain text"
    assert strip_code_fences("") == ""


def test_extract_json_object_finds_json_in_chatter():
    assert extract_json_object('Here is the report:\n{"fit_score": 60}\nHope this helps!') == {"fit_score": 60}
    assert extract_json_object("no json here") is None
    assert extract_json_object("[1, 2, 3]") is None
    assert extract_json_object('{"broken": ') is None


def test_normalise_gap_report_repairs_fields():
    cleaned, valid = normalise_gap_report('```json\n{"fit_score": "112", "matched": "Python"}\n```')
    report = json.loads(cleaned)
    assert valid
    assert report["fit_score"] == 100
    assert report["matched"] == []
    assert report["missing"] == [] and report["recommendations"] == []


def test_normalise_gap_report_falls_back_to_base_score():
    cleaned, _ = normalise_gap_report('{"base_fit_score": 64.4}')
    assert json.loads(cleaned)["fit_score"] == 64


def test_normalise_gap_report_keeps_unparseable_text():
    cleaned, valid = normalise_gap_report("```\nThe candidate fits well, about 70/100.\n```")
    assert not valid
    assert cleaned == "The candidate fits well, about 70/100."


def test_finalise_critic_feedback():
    approved = SimpleNamespace(state={"letter_approved": True, "critic_feedback": "Fit: 5\nTone: 5APPROVED"})
    finalise_critic_feedback(approved)
    assert approved.state["critic_feedback"] == "APPROVED"

    notes = SimpleNamespace(state={"letter_approved": False, "critic_feedback": "```\n1. Cut the cliche.\n```"})
    finalise_critic_feedback(notes)
    assert notes.state["critic_feedback"] == "1. Cut the cliche."
