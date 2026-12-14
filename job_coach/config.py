"""Shared settings for every agent and tool."""

import os
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

load_dotenv(PACKAGE_DIR / ".env")

# One model for all agents; override with JOB_COACH_MODEL in .env.
MODEL = os.getenv("JOB_COACH_MODEL", "gemini-2.5-flash")

SAMPLES_DIR = PROJECT_ROOT / "samples"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Caps keep prompts small and API costs predictable.
MAX_CV_CHARS = 20_000
MAX_POSTING_CHARS = 15_000
HTTP_TIMEOUT_SECONDS = 15
