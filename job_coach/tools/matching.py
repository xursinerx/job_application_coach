"""Tool: compare the CV skills with the job skills and compute a base fit score."""

import re

ALIASES = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mongo": "mongodb",
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "llm": "large language models",
    "llms": "large language models",
    "gcp": "google cloud",
    "google cloud platform": "google cloud",
    "amazon web services": "aws",
    "microsoft azure": "azure",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
    "continuous integration": "ci/cd",
    "react js": "react",
    "reactjs": "react",
    "node": "node.js",
    "nodejs": "node.js",
    "node js": "node.js",
    "vue js": "vue",
    "vuejs": "vue",
    "golang": "go",
    "c sharp": "c#",
    "csharp": "c#",
    "cpp": "c++",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "rest api": "rest",
    "restful": "rest",
    "restful apis": "rest",
    "rest apis": "rest",
    "sql server": "mssql",
    "ms sql": "mssql",
    "unit testing": "testing",
    "automated testing": "testing",
}

# Listing a library means the candidate also has the broader skill,
# e.g. PyTorch -> machine learning. Only applied to the CV side.
IMPLIES = {
    "pytorch": ["machine learning", "deep learning", "python"],
    "tensorflow": ["machine learning", "deep learning"],
    "keras": ["machine learning", "deep learning"],
    "scikit-learn": ["machine learning", "python"],
    "xgboost": ["machine learning"],
    "lightgbm": ["machine learning"],
    "huggingface": ["machine learning", "natural language processing"],
    "transformers": ["machine learning", "deep learning"],
    "pandas": ["python", "data analysis"],
    "numpy": ["python"],
    "postgresql": ["sql"],
    "mysql": ["sql"],
    "mssql": ["sql"],
    "sqlite": ["sql"],
    "bigquery": ["sql", "google cloud", "cloud"],
    "fastapi": ["python", "rest"],
    "flask": ["python", "rest"],
    "django": ["python", "rest"],
    "react": ["javascript"],
    "vue": ["javascript"],
    "angular": ["javascript", "typescript"],
    "typescript": ["javascript"],
    "aws": ["cloud"],
    "azure": ["cloud"],
    "google cloud": ["cloud"],
    "github actions": ["ci/cd"],
    "gitlab ci": ["ci/cd"],
    "jenkins": ["ci/cd"],
    "mlflow": ["mlops"],
    "kubeflow": ["mlops", "kubernetes"],
    "pyspark": ["spark", "python"],
}

STOPWORDS = {"and", "or", "of", "the", "with", "in", "experience", "knowledge", "skills", "basic", "strong"}

MUST_HAVE_WEIGHT = 0.75
NICE_TO_HAVE_WEIGHT = 0.25


def normalise(skill: str) -> str:
    # the model sometimes sends skills with extra quotes, e.g. '"Python"'
    s = skill.strip().strip("\"'`").lower()
    s = re.sub(r"[^a-z0-9+#./ ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ./")
    return ALIASES.get(s, s)


def _words(skill: str) -> set[str]:
    words = {ALIASES.get(w, w) for w in re.split(r"[ /]", skill) if w}
    return words - STOPWORDS


def skills_match(a: str, b: str) -> bool:
    """Same skill after normalising, or all words of one are in the other.

    Matching whole words means "aws" matches "aws lambda" but "java" does not
    match "javascript".
    """
    na, nb = normalise(a), normalise(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    wa, wb = _words(na), _words(nb)
    if not wa or not wb:
        return False
    return wa <= wb or wb <= wa


def _clean_list(skills: list[str]) -> list[str]:
    seen, result = set(), []
    for skill in skills or []:
        key = normalise(str(skill))
        if key and key not in seen:
            seen.add(key)
            result.append(str(skill).strip().strip("\"'`").strip())
    return result


def _implied_skills(cv_skills: list[str]) -> list[str]:
    have = {normalise(s) for s in cv_skills}
    added = []
    for skill in cv_skills:
        for implied in IMPLIES.get(normalise(skill), []):
            if implied not in have:
                have.add(implied)
                added.append(implied)
    return added


def _options(job_skill: str) -> list[str]:
    """"AWS or GCP or Azure" -> ["AWS", "GCP", "Azure"]: the candidate needs any one of them."""
    return [o for o in re.split(r"\s+or\s+", job_skill.strip(), flags=re.IGNORECASE) if o.strip()]


def _has_option(option: str, cv_skills: list[str], implied: list[str]) -> bool:
    # implied skills are generic ("cloud"), so they only count on an exact match,
    # otherwise "cloud" would match "Google Cloud"
    return normalise(option) in implied or any(skills_match(option, s) for s in cv_skills)


def _split(cv_skills: list[str], implied: list[str], job_skills: list[str]) -> tuple[list[str], list[str]]:
    matched, missing = [], []
    for job_skill in job_skills:
        if any(_has_option(option, cv_skills, implied) for option in _options(job_skill)):
            matched.append(job_skill)
        else:
            missing.append(job_skill)
    return matched, missing


def compute_skill_overlap(cv_skills: list[str], must_have: list[str], nice_to_have: list[str]) -> dict:
    """Compares the candidate's skills with the job's skills and returns a base fit score.

    Call this once with the skill lists from the CV profile and the job requirements.
    Pass an empty list for nice_to_have if the posting lists none.

    Args:
        cv_skills: Every skill and technology the candidate has, from the CV profile.
        must_have: The job's required skills.
        nice_to_have: The job's optional or preferred skills.

    Returns:
        A dict with "status" ("success" or "error"). On success it also has
        "base_fit_score" (0-100), coverage percentages, and the matched and
        missing skills for both lists; on error, "error_message".
    """
    cv = _clean_list(cv_skills)
    implied = _implied_skills(cv)
    must = _clean_list(must_have)
    nice = _clean_list(nice_to_have)
    if not must and not nice:
        return {"status": "error", "error_message": "No job skills were given."}

    matched_must, missing_must = _split(cv, implied, must)
    matched_nice, missing_nice = _split(cv, implied, nice)

    must_cov = len(matched_must) / len(must) if must else None
    nice_cov = len(matched_nice) / len(nice) if nice else None
    if must_cov is None:
        score = nice_cov
    elif nice_cov is None:
        score = must_cov
    else:
        score = MUST_HAVE_WEIGHT * must_cov + NICE_TO_HAVE_WEIGHT * nice_cov

    return {
        "status": "success",
        "base_fit_score": round(score * 100),
        "must_have_coverage": None if must_cov is None else round(must_cov * 100),
        "nice_to_have_coverage": None if nice_cov is None else round(nice_cov * 100),
        "matched_must_have": matched_must,
        "missing_must_have": missing_must,
        "matched_nice_to_have": matched_nice,
        "missing_nice_to_have": missing_nice,
        "implied_cv_skills": implied,
    }
