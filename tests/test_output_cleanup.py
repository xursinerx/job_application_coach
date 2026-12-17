import json

from types import SimpleNamespace

from job_coach.agents.output_cleanup import (
    check_letter,
    find_unsupported_numbers,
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


def test_gap_score_is_held_near_the_tool_score():
    overlap = {"status": "success", "base_fit_score": 68}
    cleaned, _ = normalise_gap_report('{"fit_score": 80, "base_fit_score": 60}', overlap)
    report = json.loads(cleaned)
    assert report["base_fit_score"] == 68
    assert report["fit_score"] == 78
    cleaned, _ = normalise_gap_report('{"fit_score": 40}', overlap)
    assert json.loads(cleaned)["fit_score"] == 58


def test_check_letter_finds_stock_phrases():
    state = {"cover_letter": "Dear team,\nI\u2019m eager to join. I am a TEAM PLAYER.\nAino"}
    check_letter(SimpleNamespace(state=state))
    assert state["letter_word_count"] == 12
    assert state["letter_stock_phrases"] == '"i\'m eager", "eager to", "team player"'
    state = {"cover_letter": "Dear team, I built a forecasting model."}
    check_letter(SimpleNamespace(state=state))
    assert state["letter_stock_phrases"] == "none"


def test_stock_phrases_only_match_whole_words():
    letter = "I built the Perfect Fitness tracker app. Teams thrive internationally here. It was a meager total."
    state = {"cover_letter": letter}
    check_letter(SimpleNamespace(state=state))
    assert state["letter_stock_phrases"] == "none"


def test_numbers_not_in_the_profile_or_job_are_found():
    profile = '{"highlights": ["Cut a report job from 40 to 6 minutes", "85% coverage", "F1 0.87"]}'
    job = '{"title": "Engineer", "location": "Helsinki, 2 days a week in office"}'
    letter = "I cut a job from 40 to 6 minutes, reached 85% coverage, F1 0.87, and led 12 people for 2 days."
    assert find_unsupported_numbers(letter, profile, job) == ["12"]
    state = {"cover_letter": letter, "cv_profile": profile, "job_requirements": job}
    check_letter(SimpleNamespace(state=state))
    assert state["letter_unsupported_numbers"] == "12"
    state = {"cover_letter": "Dear team, I wrote SQL.", "cv_profile": profile, "job_requirements": job}
    check_letter(SimpleNamespace(state=state))
    assert state["letter_unsupported_numbers"] == "none"
