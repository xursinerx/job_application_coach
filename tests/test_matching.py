import json
from types import SimpleNamespace

import pytest

from job_coach.agents.mock_intake import MOCK_STATE_PATH
from job_coach.tools.matching import compute_skill_overlap, is_degree_requirement, normalise, skills_match


def test_normalise_aliases_and_punctuation():
    assert normalise("  JS ") == "javascript"
    assert normalise("K8s") == "kubernetes"
    assert normalise("Node.js") == "node.js"
    assert normalise("C++") == "c++"
    assert normalise("REST APIs") == "rest"


def test_skills_match_rules():
    assert skills_match("Postgres", "PostgreSQL")
    assert skills_match("AWS", "AWS Lambda")
    assert skills_match("machine learning", "ML")
    assert not skills_match("Java", "JavaScript")
    assert not skills_match("C", "C++")
    assert not skills_match("", "Python")


def test_score_weights_must_have_more():
    result = compute_skill_overlap(
        cv_skills=["Python", "SQL"],
        must_have=["Python", "SQL"],
        nice_to_have=["Kubernetes", "Airflow"],
    )
    assert result["must_have_coverage"] == 100
    assert result["nice_to_have_coverage"] == 0
    assert result["base_fit_score"] == 75
    assert result["missing_nice_to_have"] == ["Kubernetes", "Airflow"]


def test_only_must_have():
    result = compute_skill_overlap(["python"], ["Python", "Docker"], [])
    assert result["base_fit_score"] == 50
    assert result["nice_to_have_coverage"] is None
    assert result["matched_must_have"] == ["Python"]
    assert result["missing_must_have"] == ["Docker"]


def test_duplicates_and_blanks_ignored():
    result = compute_skill_overlap(["Python", "python"], ["Python", "PYTHON ", ""], [])
    assert result["matched_must_have"] == ["Python"]
    assert result["base_fit_score"] == 100


def test_no_job_skills():
    result = compute_skill_overlap(["Python"], [], [])
    assert result["status"] == "error"


def test_mock_state_scores_sensibly():
    data = json.loads(MOCK_STATE_PATH.read_text(encoding="utf-8"))
    job = data["job_requirements"]
    result = compute_skill_overlap(data["cv_profile"]["skills"], job["must_have"], job["nice_to_have"])
    assert set(result["matched_must_have"]) == {"Python", "Machine learning", "SQL", "Docker", "Git", "REST APIs"}
    assert "Cloud platforms (AWS or GCP)" in result["missing_must_have"]
    assert 0 < result["base_fit_score"] < 100


def test_quoted_skills_from_the_model_are_cleaned():
    result = compute_skill_overlap(['"Python"', "'Docker'"], ['"Python"', '"Docker"'], [])
    assert result["matched_must_have"] == ["Python", "Docker"]
    assert result["base_fit_score"] == 100


def test_tools_imply_broader_skills():
    result = compute_skill_overlap(["PyTorch", "Postgres", "GitHub Actions"], ["Machine learning", "SQL"], ["CI/CD", "Kubernetes"])
    assert result["matched_must_have"] == ["Machine learning", "SQL"]
    assert result["matched_nice_to_have"] == ["CI/CD"]
    assert "machine learning" in result["implied_cv_skills"]


def test_implied_skills_do_not_overreach():
    result = compute_skill_overlap(["AWS", "Python"], ["Google Cloud", "Machine learning"], [])
    assert result["missing_must_have"] == ["Google Cloud", "Machine learning"]


def test_alternatives_joined_by_or_match_any_option():
    result = compute_skill_overlap(
        ["SQL", "Power BI", "Python"], ["Looker or Power BI or Tableau", "Python or R", "Java or Kotlin"], []
    )
    assert result["matched_must_have"] == ["Looker or Power BI or Tableau", "Python or R"]
    assert result["missing_must_have"] == ["Java or Kotlin"]


@pytest.mark.parametrize(
    "cv_skill, job_skill",
    [
        ("GCP", "AWS or GCP or Azure"),
        ("Google Cloud", "AWS or GCP or Azure"),
        ("ML", "ML or AI"),
        ("AWS Lambda", "AWS or GCP or Azure"),
        ("Microsoft Power BI", "Looker or Power BI or Tableau"),
        ("PostgreSQL", "SQL or NoSQL"),
        ("BigQuery", "AWS or GCP or Azure"),
    ],
)
def test_each_option_is_matched_on_its_own(cv_skill, job_skill):
    assert compute_skill_overlap([cv_skill], [job_skill], [])["matched_must_have"] == [job_skill]


def test_option_words_do_not_mix():
    result = compute_skill_overlap(["Science Engineering"], ["Data Science or Data Engineering"], [])
    assert result["missing_must_have"] == ["Data Science or Data Engineering"]


DEGREE = "Degree in computer science, data science or a related field"


def test_completed_degree_meets_degree_requirement():
    result = compute_skill_overlap(
        ["Python"], [DEGREE, "Python"], [], education=["BSc in Computer Science, University of Oulu, 2022-2025"]
    )
    assert result["matched_must_have"] == [DEGREE, "Python"]
    assert result["notes"] == []


def test_degree_in_progress_counts_and_is_noted():
    result = compute_skill_overlap(
        ["Python"], [DEGREE], [], education=["MSc in Data Science, University of Oulu, 2025-ongoing"]
    )
    assert result["matched_must_have"] == [DEGREE]
    assert "still in progress" in result["notes"][0]


def test_degree_in_another_field_or_no_education_is_missing():
    other = compute_skill_overlap(["Python"], [DEGREE], [], education=["BA in History, 2019-2022"])
    assert other["missing_must_have"] == [DEGREE]
    none = compute_skill_overlap(["Python"], [DEGREE], [])
    assert none["missing_must_have"] == [DEGREE]


def test_degree_without_a_field_accepts_any_degree():
    result = compute_skill_overlap([], ["Bachelor's degree"], [], education=["BSc in Physics, 2020-2023"])
    assert result["matched_must_have"] == ["Bachelor's degree"]


def test_result_is_kept_in_state_for_the_score_check():
    context = SimpleNamespace(state={})
    result = compute_skill_overlap(["Python"], ["Python", "Docker"], [], tool_context=context)
    assert context.state["skill_overlap"] == result


def test_job_lists_and_education_come_from_state_when_present():
    job = {"must_have": [DEGREE, "Python"], "nice_to_have": ["Docker"]}
    profile = {"skills": ["Docker"], "education": ["MSc in Computer Science, 2025-ongoing"]}
    context = SimpleNamespace(state={"job_requirements": json.dumps(job), "cv_profile": json.dumps(profile)})
    # the model split the degree requirement and left out the education
    result = compute_skill_overlap(
        ["Python"], ["Degree in computer science", "data science or a related field", "Python"], [],
        tool_context=context,
    )
    assert result["matched_must_have"] == [DEGREE, "Python"]
    assert result["matched_nice_to_have"] == ["Docker"]
    assert result["base_fit_score"] == 100
    assert "still in progress" in result["notes"][0]


def test_only_real_degree_requirements_are_read_as_degrees():
    for skill in ["Degree in physics", "Bachelor's degree", "Masters in CS", "MSc or PhD", "MA in Economics", "BBA"]:
        assert is_degree_requirement(skill), skill
    for skill in ["Scrum Master", "Master data management", "BA", "Python"]:
        assert not is_degree_requirement(skill), skill


@pytest.mark.parametrize(
    "requirement, entry",
    [
        ("Degree in computer science", "M.Sc. in Computer Science, Aalto University, 2020-2022"),
        ("Degree in computer science", "B.S. Computer Science, MIT, 2016-2020"),
        ("Degree in computer science", "MEng Computer Science, Imperial College, 2015-2019"),
        ("Degree in computer science", "Master\u2019s in Computer Science, University of Oulu, 2019-2021"),
        ("Degree in computer science", "Computer Science, BSc, University of Oulu, 2018-2021"),
        ("Bachelor's degree or higher", "MSc in Computer Science, 2019-2021"),
        ("University degree", "BSc, Metropolia UAS, 2018-2021"),
        ("Degree in a STEM field", "BSc in Physics, University of Helsinki, 2018-2021"),
        ("BS/MS in Computer Science", "B.S. Computer Science, MIT, 2016-2020"),
    ],
)
def test_common_ways_of_writing_a_degree(requirement, entry):
    assert compute_skill_overlap([], [requirement], [], education=[entry])["matched_must_have"] == [requirement]


def test_school_name_does_not_count_as_the_subject():
    entry = "BSc in Economics, Lappeenranta University of Technology, 2018-2021"
    result = compute_skill_overlap([], ["Degree in technology"], [], education=[entry])
    assert result["missing_must_have"] == ["Degree in technology"]


def test_ms_office_is_a_skill_not_a_degree():
    assert not is_degree_requirement("MS Office")
    assert is_degree_requirement("BS/MS in CS") and is_degree_requirement("M.Sc. or PhD")


@pytest.mark.parametrize(
    "entry",
    [
        "MSc (Computer Science), University of Oulu, 2019-2021",
        "Master of Science (Computer Science), Aalto University, 2019-2021",
        "Master of Science in Technology (Computer Science), Aalto, 2019-2021",
        "MSc, Computer Science, Aalto University, 2019-2021",
        "BSc - Computer Science, Metropolia, 2016-2019",
    ],
)
def test_subject_after_the_degree_is_found(entry):
    requirement = "Degree in computer science"
    assert compute_skill_overlap([], [requirement], [], education=[entry])["matched_must_have"] == [requirement]


@pytest.mark.parametrize(
    "requirement, entry",
    [
        ("University degree in computer science", "BSc in Economics, Hanken, 2016-2019"),
        ("Technical degree in engineering", "BA in History, 2016-2019"),
        ("Higher degree in statistics", "MSc in Biology, 2016-2019"),
        ("Degree in technical physics", "BSc in Economics, 2016-2019"),
    ],
)
def test_qualifier_words_keep_the_subject(requirement, entry):
    assert compute_skill_overlap([], [requirement], [], education=[entry])["missing_must_have"] == [requirement]


def test_short_subject_names_are_written_out():
    cs = compute_skill_overlap([], ["Degree in computer science"], [], education=["University of Oulu, MSc in CS, 2018-2020"])
    assert cs["matched_must_have"] == ["Degree in computer science"]
    it = compute_skill_overlap([], ["Degree in information technology"], [], education=["BSc in IT, Haaga-Helia, 2018-2021"])
    assert it["matched_must_have"] == ["Degree in information technology"]

