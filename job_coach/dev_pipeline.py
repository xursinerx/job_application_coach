"""DEVELOPMENT ONLY: Person B's half of coach_pipeline, running on mock_state.json.

Used by the `job_coach_mock` app in `adk web` and by the fake-model tests.
Delete it, together with agents/mock_intake.py and job_coach_mock/, once the
real coach_pipeline is wired in agent.py (Day 3).
"""

from google.adk.agents import SequentialAgent

from .agents.gap_analyst import build_gap_analyst
from .agents.mock_intake import build_mock_intake
from .agents.writing_stage import build_writing_stage


def build_dev_pipeline() -> SequentialAgent:
    return SequentialAgent(
        name="coach_pipeline_mock",
        description="gap_analyst and the cover letter loop, on mock CV and job data.",
        sub_agents=[
            build_mock_intake(),    # stands in for intake_stage (Person A)
            build_gap_analyst(),
            build_writing_stage(),  # interview_prep (Person A) joins here
            # report_writer (Person A) goes last
        ],
    )
