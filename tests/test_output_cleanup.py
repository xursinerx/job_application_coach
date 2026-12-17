import json

from types import SimpleNamespace

import pytest

from job_coach.agents.output_cleanup import (
    check_letter,
    extract_json_object,
    finalise_critic_feedback,
    find_unsupported_numbers,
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


def test_numbers_not_in_the_profile_are_found():
    profile = '{"highlights": ["Cut a report job from 40 to 6 minutes", "85% coverage", "F1 0.87"]}'
    job = '{"title": "Engineer", "location": "Helsinki, 2 days a week in office"}'
    letter = "I cut a job from 40 to 6 minutes, reached 85% coverage, F1 0.87, and led 12 people for 2 days."
    assert find_unsupported_numbers(letter, profile, job) == ["12", "2 (only in the job posting)"]
    state = {"cover_letter": letter, "cv_profile": profile, "job_requirements": job}
    check_letter(SimpleNamespace(state=state))
    assert state["letter_unsupported_numbers"] == "12, 2 (only in the job posting)"
    state = {"cover_letter": "Dear team, I wrote SQL.", "cv_profile": profile, "job_requirements": job}
    check_letter(SimpleNamespace(state=state))
    assert state["letter_unsupported_numbers"] == "none"


@pytest.mark.parametrize(
    "letter, profile",
    [
        ("served 1,200 users", "served 1200 users"),
        ("served 1200 users", "served 1,200 users"),
        ("served 1 200 users", "served 1200 users"),
        ("2,000,000 readings", "2 million readings"),
        ("2 million readings", "2000000 readings"),
        ("F1 0,87", "F1 0.87"),
        ("85.0% coverage", "85% coverage"),
        ("1,5% churn", "1.5% churn"),
        ("6 months", "06/2025 - 12/2025"),
        ("2 years of experience", "two years of experience"),
        ("F1 score, S3 buckets and B2B sales", "none"),
        ("Helsinki, 17.12.2026", "none"),
        ("Helsinki, 17 December 2026", "none"),
        ("Espoo, 17th December 2026", "none"),
        ("Espoo, December 2026", "none"),
        ("2 million readings", "Loads 2M readings a day"),
        ("5k users", "5,000 users"),
    ],
)
def test_same_number_written_differently_is_not_flagged(letter, profile):
    assert find_unsupported_numbers(letter, profile) == []


@pytest.mark.parametrize(
    "letter, profile, flagged",
    [
        ("I made the pipeline 10x faster.", "Made the pipeline faster", ["10"]),
        ("Served 5k users.", "Served users", ["5"]),
        ("Cut latency to 100ms.", "Cut latency", ["100"]),
        ("Loaded 2M readings a day.", "Loaded readings", ["2"]),
        ("a 3.9x speed-up", "a 3.2x speed-up", ["3.9"]),
    ],
)
def test_numbers_with_a_unit_are_still_checked(letter, profile, flagged):
    assert find_unsupported_numbers(letter, profile) == flagged


def test_invented_number_is_flagged_even_when_close_to_a_real_one():
    assert find_unsupported_numbers("led 1200 people", "1 project and 200 tests") == ["1200"]


def test_accurate_letter_for_a_sample_cv_has_no_flagged_numbers():
    profile = json.dumps({
        "experience": [{"role": "Data Engineering Intern", "highlights": [
            "Built a Python ETL pipeline that loads 2 million smart-meter readings a day into PostgreSQL",
            "Cut a nightly report job from 40 to 6 minutes by rewriting pandas loops as SQL window functions",
            "Wrote pytest suites for the ingestion code (85% coverage)",
        ]}],
        "projects": ["Course-feedback classifier: fine-tuned a small transformer in PyTorch (F1 0.87)"],
        "education": ["MSc Computer Science and Engineering, University of Oulu, 2025-ongoing"],
    })
    letter = (
        "Espoo, 17.12.2026\n\nDear Brightleaf Health Hiring Team,\n\n"
        "I built a Python ETL pipeline handling 2,000,000 smart-meter readings daily and cut a nightly "
        "report job from 40 to 6 minutes. I wrote pytest suites with 85% coverage and fine-tuned a "
        "transformer to an F1 score of 0.87. I am currently studying for an MSc, started in 2025."
    )
    assert find_unsupported_numbers(letter, profile) == []

