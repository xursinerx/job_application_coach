"""Intake stage: parses the CV and analyses the job posting in parallel."""

from google.adk.agents import ParallelAgent
from google.adk.agents.callback_context import CallbackContext
from google.genai import types

from .cv_parser import build_cv_parser
from .job_analyzer import build_job_analyzer
from .output_cleanup import extract_json_object

INTAKE_KEYS = {"cv_profile": "the CV", "job_requirements": "the job posting"}


def reset_intake_state(callback_context: CallbackContext) -> None:
    for key in INTAKE_KEYS:
        callback_context.state[key] = ""


def intake_problems(state) -> list[str]:
    problems = []
    for key, label in INTAKE_KEYS.items():
        data = extract_json_object(str(state.get(key) or ""))
        if data is None:
            problems.append(f"Could not read {label}: the model gave no usable result.")
        elif "error" in data:
            problems.append(f"Could not read {label}: {data['error']}")
    return problems


def stop_if_intake_failed(callback_context: CallbackContext) -> types.Content | None:
    """Skips the stage it is attached to if the CV or the posting could not be read.

    It only skips that stage, not the rest of the pipeline, so it sits on coaching_stage,
    which holds every stage after intake.
    """
    problems = intake_problems(callback_context.state)
    if not problems:
        return None
    text = "\n".join(problems) + "\nPlease check the file path, URL or pasted text and try again."
    return types.Content(role="model", parts=[types.Part(text=text)])


def build_intake_stage() -> ParallelAgent:
    return ParallelAgent(
        name="intake_stage",
        description="Reads the CV and the job posting at the same time.",
        sub_agents=[build_cv_parser(), build_job_analyzer()],
        before_agent_callback=reset_intake_state,
    )
