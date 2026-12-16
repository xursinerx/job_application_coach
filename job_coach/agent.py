"""Entry point that `adk web` and `adk run` load: it must define `root_agent`."""

from google.adk.agents import SequentialAgent

from .agents.coaching_stage import build_coaching_stage
from .agents.gap_analyst import build_gap_analyst
from .agents.intake_stage import build_intake_stage
from .agents.interview_prep import build_interview_prep
from .agents.report_writer import build_report_writer
from .agents.writing_stage import build_writing_stage


def build_coach_pipeline() -> SequentialAgent:
    return SequentialAgent(
        name="coach_pipeline",
        description="Turns a CV and a job posting into a match report, a cover letter and interview questions.",
        sub_agents=[
            build_intake_stage(),
            build_coaching_stage(
                [build_gap_analyst(), build_writing_stage(build_interview_prep()), build_report_writer()]
            ),
        ],
    )


root_agent = build_coach_pipeline()
