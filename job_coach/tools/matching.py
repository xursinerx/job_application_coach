"""Deterministic skill matching for the gap analyst (Person B).

The LLM extracts skill lists; this tool compares them with plain Python so the
fit score has a reproducible base instead of being a pure LLM guess.
"""

from __future__ import annotations

import re

# Common spellings that should count as the same skill. Keys and values are
# already normalised (lower case, punctuation collapsed).
ALIASES: dict[str, str] = {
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

# A tool or library implies the broader skill: someone who lists PyTorch has
# machine learning even if they never wrote the words. Keys and values are
# normalised. Used only to expand the CV side, never the job side.
IMPLIES: dict[str, list[str]] = {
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

# Filler words that should not decide a match on their own.
_STOPWORDS = {"and", "or", "of", "the", "with", "in", "experience", "knowledge", "skills", "basic", "strong"}


def normalise(skill: str) -> str:
    """Lower-case a skill, collapse punctuation/whitespace and apply aliases."""
    # Models sometimes send skills wrapped in extra quotes ('"Python"').
    s = skill.strip().strip("\"'`").lower()
    # Keep characters that matter in tech names (c++, c#, node.js, ci/cd).
    s = re.sub(r"[^a-z0-9+#./ ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ./")
    return ALIASES.get(s, s)


def _tokens(skill: str) -> set[str]:
    words = {w for w in re.split(r"[ /]", skill) if w}
    words = {ALIASES.get(w, w) for w in words}
    return words - _STOPWORDS


def skills_match(a: str, b: str) -> bool:
    """True if two skills (raw strings) mean the same thing.

    Exact match after normalisation, or one skill's meaningful words are all
    contained in the other's (so "aws" matches "aws lambda", but "java" never
    matches "javascript" because matching is word-based).
    """
    na, nb = normalise(a), normalise(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ta, tb = _tokens(na), _tokens(nb)
    if not ta or not tb:
        return False
    return ta <= tb or tb <= ta


def _split(cv_skills: list[str], job_skills: list[str], implied: list[str]) -> tuple[list[str], list[str]]:
    implied_set = set(implied)
    matched, missing = [], []
    for job_skill in job_skills:
        if not job_skill or not job_skill.strip():
            continue
        # Implied skills are generic ("cloud"), so they count only on an exact
        # match; word-subset matching would let "cloud" satisfy "Google Cloud".
        if normalise(job_skill) in implied_set or any(skills_match(job_skill, cv_skill) for cv_skill in cv_skills):
            matched.append(job_skill)
        else:
            missing.append(job_skill)
    return matched, missing


def _dedupe(skills: list[str]) -> list[str]:
    seen, out = set(), []
    for s in skills or []:
        key = normalise(str(s))
        if key and key not in seen:
            seen.add(key)
            out.append(str(s).strip().strip("\"'`").strip())
    return out


def _implied_skills(cv_skills: list[str]) -> list[str]:
    """Skills implied by the CV's tools that the CV does not already list."""
    have = {normalise(s) for s in cv_skills}
    added: list[str] = []
    for skill in cv_skills:
        for implied in IMPLIES.get(normalise(skill), []):
            if implied not in have:
                have.add(implied)
                added.append(implied)
    return added


MUST_HAVE_WEIGHT = 0.75
NICE_TO_HAVE_WEIGHT = 0.25


def compute_skill_overlap(cv_skills: list[str], must_have: list[str], nice_to_have: list[str]) -> dict:
    """Compares the candidate's skills with the job's skills and returns a base fit score.

    Call this once with the skill lists from the CV profile and the job requirements.
    Pass an empty list for nice_to_have if the posting lists none.

    Args:
        cv_skills: Every skill and technology the candidate has, from the CV profile.
        must_have: The job's required skills.
        nice_to_have: The job's optional / preferred skills.

    Returns:
        A dict with base_fit_score (0-100), per-category coverage, and the matched
        and missing skills for each category.
    """
    cv = _dedupe(cv_skills)
    inferred = _implied_skills(cv)
    must = _dedupe(must_have)
    nice = _dedupe(nice_to_have)

    matched_must, missing_must = _split(cv, must, inferred)
    matched_nice, missing_nice = _split(cv, nice, inferred)

    must_cov = len(matched_must) / len(must) if must else None
    nice_cov = len(matched_nice) / len(nice) if nice else None

    if must_cov is not None and nice_cov is not None:
        score = MUST_HAVE_WEIGHT * must_cov + NICE_TO_HAVE_WEIGHT * nice_cov
    elif must_cov is not None:
        score = must_cov
    elif nice_cov is not None:
        score = nice_cov
    else:
        score = 0.0

    return {
        "status": "ok" if (must or nice) else "no_job_skills_given",
        "base_fit_score": round(score * 100),
        "must_have_coverage": None if must_cov is None else round(must_cov * 100),
        "nice_to_have_coverage": None if nice_cov is None else round(nice_cov * 100),
        "matched_must_have": matched_must,
        "missing_must_have": missing_must,
        "matched_nice_to_have": matched_nice,
        "missing_nice_to_have": missing_nice,
        "inferred_cv_skills": inferred,
        "method": (
            f"Normalised word-set matching with aliases; tools imply broader skills "
            f"(e.g. PyTorch -> machine learning); score = "
            f"{int(MUST_HAVE_WEIGHT * 100)}% must-have coverage + "
            f"{int(NICE_TO_HAVE_WEIGHT * 100)}% nice-to-have coverage."
        ),
    }
