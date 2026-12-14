from job_coach.tools.matching import compute_skill_overlap, normalise, skills_match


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
    assert result["status"] == "no_job_skills_given"
    assert result["base_fit_score"] == 0


def test_mock_state_scores_sensibly():
    from job_coach.agents.mock_intake import MOCK_STATE_PATH
    import json

    data = json.loads(MOCK_STATE_PATH.read_text(encoding="utf-8"))
    job = data["job_requirements"]
    result = compute_skill_overlap(data["cv_profile"]["skills"], job["must_have"], job["nice_to_have"])
    # Machine learning is implied by scikit-learn / PyTorch; the CV has no cloud.
    assert set(result["matched_must_have"]) == {"Python", "Machine learning", "SQL", "Docker", "Git", "REST APIs"}
    assert "Cloud platforms (AWS or GCP)" in result["missing_must_have"]
    assert 0 < result["base_fit_score"] < 100


def test_quoted_skills_from_the_model_are_cleaned():
    # Gemma via LiteLLM sent skills like '"Python"' in a real run.
    result = compute_skill_overlap(['"Python"', "'Docker'"], ['"Python"', '"Docker"'], [])
    assert result["matched_must_have"] == ["Python", "Docker"]
    assert result["base_fit_score"] == 100


def test_tools_imply_broader_skills():
    result = compute_skill_overlap(["PyTorch", "Postgres", "GitHub Actions"], ["Machine learning", "SQL"], ["CI/CD", "Kubernetes"])
    assert result["matched_must_have"] == ["Machine learning", "SQL"]
    assert result["matched_nice_to_have"] == ["CI/CD"]
    assert "machine learning" in result["inferred_cv_skills"]


def test_implied_skills_do_not_overreach():
    # Knowing AWS implies "cloud", not Google Cloud; Python implies nothing.
    result = compute_skill_overlap(["AWS", "Python"], ["Google Cloud", "Machine learning"], [])
    assert result["missing_must_have"] == ["Google Cloud", "Machine learning"]
