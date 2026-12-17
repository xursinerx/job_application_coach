"""Tool: compare the CV skills with the job skills and compute a base fit score."""

import json
import re

from google.adk.tools.tool_context import ToolContext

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


# Degree words in a job requirement. A bare "master" is left out so "Scrum Master"
# is not read as a degree, and BS/MS/BA/MA need "in", "degree", "or" or "/" after
# them so "MS Office" is not either.
DEGREE_REQUIREMENT = re.compile(
    r"\b(degree|bachelor'?s?|master'?s|master of|bsc|msc|beng|meng|bba|mba|phd|doctorate"
    r"|(bs|ms|ba|ma)(?=\s*(/|\bin\b|\bdegree\b|\bor\b)))\b"
)
# Degree words in an education entry, where short forms are safe.
DEGREE_ENTRY = re.compile(
    r"\b(degree|bachelor'?s?|master'?s?|bsc|msc|bs|ms|ba|ma|beng|meng|bba|mba|phd|doctorate|doctor)\b"
)
IN_PROGRESS = re.compile(r"\b(ongoing|in progress|expected|current|currently|present)\b|-\s*$")
# "or a related field": a part of a requirement that names no subject of its own.
OTHER_FIELDS = re.compile(r"\b(related|similar|equivalent|relevant)\b")
# Qualifiers that are not a subject ("University degree", "or higher", "a STEM field").
# They are removed from a part, but the rest of the part is kept, so
# "Degree in technical physics" still needs physics. If no subject is left,
# any degree will do.
QUALIFIERS = re.compile(r"\b(higher|above|university|college|stem|technical|quantitative|any)\b")
# Words that mark the school in an education entry.
SCHOOL = re.compile(r"\b(university|college|school|institute|academy|polytechnic|uas|yliopisto|korkeakoulu)\b")
FILLER_WORDS = {"in", "a", "an", "of", "the", "s", "field", "fields", "area", "subject"}


SUBJECT_ALIASES = {"cs": "computer science", "it": "information technology"}


def _degree_text(text: str) -> str:
    """Lower case, curly apostrophes made straight and dots dropped, so "M.Sc." reads as "msc".

    Short subject names are written out, so "MSc in CS" meets "Degree in computer science".
    """
    text = text.lower().replace("\u2019", "'").replace(".", "")
    return re.sub(r"\b(cs|it)\b", lambda m: SUBJECT_ALIASES[m.group(1)], text)


def is_degree_requirement(skill: str) -> bool:
    return bool(DEGREE_REQUIREMENT.search(_degree_text(skill)))


def _degree_fields(requirement: str) -> list[set[str]]:
    """The subjects a degree requirement names, e.g. "computer science" and "data science"."""
    text = DEGREE_REQUIREMENT.sub(" ", _degree_text(requirement))
    fields = []
    for part in re.split(r",|\bor\b|\band\b|/", text):
        if OTHER_FIELDS.search(part):
            continue
        words = set(re.findall(r"[a-z]+", QUALIFIERS.sub(" ", part))) - FILLER_WORDS
        if words:
            fields.append(words)
    return fields


def _degree_part(entry: str) -> str | None:
    """An education entry without the school name, or None if it names no degree.

    The subject can come before or after the degree, in brackets or after a comma
    ("MSc (Computer Science)", "Computer Science, BSc"), so every piece is kept
    except the school, which could otherwise supply the subject
    ("University of Technology").
    """
    parts = re.split(r"[,;|\u00b7()]| - ", _degree_text(entry))
    if not any(DEGREE_ENTRY.search(p) for p in parts):
        return None
    return " ".join(p for p in parts if DEGREE_ENTRY.search(p) or not SCHOOL.search(p))


def _degree_match(requirement: str, education: list[str]) -> str | None:
    """Returns "completed", "in_progress" or None for a degree requirement."""
    fields = _degree_fields(requirement)
    found = None
    for entry in education:
        degree = _degree_part(entry)
        if degree is None:
            continue
        words = set(re.findall(r"[a-z]+", degree))
        if fields and not any(field <= words for field in fields):
            continue
        if not IN_PROGRESS.search(_degree_text(entry)):
            return "completed"
        found = "in_progress"
    return found


def _split_degrees(job_skills: list[str], education: list[str], notes: list[str]) -> tuple[list[str], list[str]]:
    matched, missing = [], []
    for requirement in job_skills:
        result = _degree_match(requirement, education)
        if result is None:
            missing.append(requirement)
            continue
        matched.append(requirement)
        if result == "in_progress":
            notes.append(f'"{requirement}" is met by a degree that is still in progress.')
    return matched, missing


def _match(cv, implied, education, job_skills, notes) -> tuple[list[str], list[str]]:
    degrees = [s for s in job_skills if is_degree_requirement(s)]
    others = [s for s in job_skills if not is_degree_requirement(s)]
    matched, missing = _split(cv, implied, others)
    matched_deg, missing_deg = _split_degrees(degrees, education, notes)
    # keep the posting's order
    order = {s: i for i, s in enumerate(job_skills)}
    return sorted(matched + matched_deg, key=order.get), sorted(missing + missing_deg, key=order.get)


def _state_json(state, key: str) -> dict:
    try:
        value = json.loads(str(state.get(key) or ""))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _lists_from_state(state, cv_skills, must_have, nice_to_have, education):
    """Takes the job lists, education and listed skills from state when they are there.

    The model sometimes splits or rewords job requirements when it copies them
    into the call, which changes the score from run to run. Its cv_skills are
    still used, since they can add skills that only appear in projects.
    """
    job = _state_json(state, "job_requirements")
    profile = _state_json(state, "cv_profile")
    if isinstance(job.get("must_have"), list) or isinstance(job.get("nice_to_have"), list):
        must_have = job.get("must_have") or []
        nice_to_have = job.get("nice_to_have") or []
    if isinstance(profile.get("education"), list):
        education = profile["education"]
    if isinstance(profile.get("skills"), list):
        cv_skills = list(cv_skills or []) + profile["skills"]
    return cv_skills, must_have, nice_to_have, education


def compute_skill_overlap(
    cv_skills: list[str],
    must_have: list[str],
    nice_to_have: list[str],
    education: list[str] | None = None,
    tool_context: ToolContext | None = None,
) -> dict:
    """Compares the candidate's skills with the job's skills and returns a base fit score.

    Call this once with the skill lists from the CV profile and the job requirements.
    Pass an empty list for nice_to_have if the posting lists none.

    Args:
        cv_skills: Every skill and technology the candidate has, from the CV profile.
        must_have: The job's required skills.
        nice_to_have: The job's optional or preferred skills.
        education: The candidate's education entries from the CV profile, used to
            check degree requirements.

    Returns:
        A dict with "status" ("success" or "error"). On success it also has
        "base_fit_score" (0-100), coverage percentages, the matched and missing
        skills for both lists, and "notes"; on error, "error_message".
    """
    if tool_context is not None:
        cv_skills, must_have, nice_to_have, education = _lists_from_state(
            tool_context.state, cv_skills, must_have, nice_to_have, education
        )
    cv = _clean_list(cv_skills)
    implied = _implied_skills(cv)
    must = _clean_list(must_have)
    nice = _clean_list(nice_to_have)
    education = [str(e) for e in education or []]
    if not must and not nice:
        return {"status": "error", "error_message": "No job skills were given."}

    notes: list[str] = []
    matched_must, missing_must = _match(cv, implied, education, must, notes)
    matched_nice, missing_nice = _match(cv, implied, education, nice, notes)

    must_cov = len(matched_must) / len(must) if must else None
    nice_cov = len(matched_nice) / len(nice) if nice else None
    if must_cov is None:
        score = nice_cov
    elif nice_cov is None:
        score = must_cov
    else:
        score = MUST_HAVE_WEIGHT * must_cov + NICE_TO_HAVE_WEIGHT * nice_cov

    result = {
        "status": "success",
        "base_fit_score": round(score * 100),
        "must_have_coverage": None if must_cov is None else round(must_cov * 100),
        "nice_to_have_coverage": None if nice_cov is None else round(nice_cov * 100),
        "matched_must_have": matched_must,
        "missing_must_have": missing_must,
        "matched_nice_to_have": matched_nice,
        "missing_nice_to_have": missing_nice,
        "implied_cv_skills": implied,
        "notes": notes,
    }
    if tool_context is not None:
        # kept so clean_gap_report can check the score the model reports
        tool_context.state["skill_overlap"] = result
    return result
