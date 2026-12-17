"""Shared settings for every agent and tool."""

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

load_dotenv(PACKAGE_DIR / ".env")

MODEL_ID = os.getenv("JOB_COACH_MODEL")
if not MODEL_ID:
    raise RuntimeError("JOB_COACH_MODEL is not set. Copy job_coach/.env.example to job_coach/.env and fill it in.")

MODEL = LiteLlm(
    model=f"openai/{MODEL_ID}",
    api_base=os.getenv("LEHMUS_API_BASE", "https://api.lehmus-ai.oulu.fi/v1"),
    api_key=os.getenv("LEHMUS_API_KEY"),
    num_retries=2,
)

SAMPLES_DIR = PROJECT_ROOT / "samples"
OUTPUT_DIR = PROJECT_ROOT / "output"
# files attached to a chat message in adk web; samples/private/ is git-ignored
UPLOADS_DIR = SAMPLES_DIR / "private" / "uploads"

MAX_CV_CHARS = 20_000
MAX_POSTING_CHARS = 15_000
HTTP_TIMEOUT_SECONDS = 15

# Cover letter writer/critic loop.
LETTER_MAX_ITERATIONS = 3
LETTER_MIN_WORDS = 250
LETTER_MAX_WORDS = 400

# Phrases the letter writer must avoid; code finds them and tells the critic.
STOCK_PHRASES = (
    "i am eager",
    "i'm eager",
    "eager to",
    "i am excited",
    "i'm excited",
    "passionate about",
    "i am passionate",
    "perfect match",
    "perfect fit",
    "ideal candidate",
    "strong foundation",
    "solid foundation",
    "extensive experience",
    "track record",
    "unique perspective",
    "team player",
    "i am writing to apply",
    "hit the ground running",
    "i look forward to the possibility",
    "thrive in",
    "fast-paced",
)

# Gap analyst: how far the model may move the tool's base fit score.
MAX_SCORE_ADJUSTMENT = 10

INTERVIEW_QUESTION_COUNT = 10
