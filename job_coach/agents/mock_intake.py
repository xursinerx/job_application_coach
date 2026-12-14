"""Mock intake: loads cv_profile and job_requirements from mock_state.json.

Used for testing the gap analysis and letter loop before intake_stage is ready.
"""

import json
from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from ..config import PROJECT_ROOT

MOCK_STATE_PATH = PROJECT_ROOT / "mock_state.json"


def load_mock_state(path=MOCK_STATE_PATH) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    # the real agents write JSON text into state, so do the same here
    return {key: json.dumps(value, indent=2, ensure_ascii=False) for key, value in data.items()}


class MockIntake(BaseAgent):
    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = load_mock_state()
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            content=types.Content(role="model", parts=[types.Part(text="Loaded mock CV profile and job requirements.")]),
            actions=EventActions(state_delta=state),
        )


def build_mock_intake() -> MockIntake:
    return MockIntake(name="mock_intake", description="Loads mock intake data for testing.")
