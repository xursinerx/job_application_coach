"""Runs Person B's pipeline end to end with a scripted fake model (no API calls).

Checks the wiring, not the prompts: placeholders resolve, tools are called,
state keys are written, and approve_letter really ends letter_loop early.
"""

from __future__ import annotations

import asyncio
import json
from typing import AsyncGenerator

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from job_coach.dev_pipeline import build_dev_pipeline
from job_coach.agents import gap_analyst, letter_critic, letter_writer


def _text(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


def _call(name: str, args: dict) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))])
    )


def _last_is_tool_result(req: LlmRequest) -> bool:
    last = req.contents[-1] if req.contents else None
    return bool(last and last.parts and last.parts[-1].function_response)


class ScriptedLlm(BaseLlm):
    """Answers per agent, decided from the system instruction it receives."""

    model: str = "scripted"
    approve_on_round: int = 2
    critic_rounds: int = 0
    writer_rounds: int = 0
    instructions_seen: dict = {}

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        system = str(llm_request.config.system_instruction or "")

        if "gap analyst" in system:
            self.instructions_seen["gap_analyst"] = system
            if _last_is_tool_result(llm_request):
                # Sloppy on purpose: fenced, chatty, out-of-range score, missing fields.
                yield _text('```json\nHere you go: {"fit_score": 130, "matched": ["Python"]}\n```')
            else:
                yield _call(
                    "compute_skill_overlap",
                    {"cv_skills": ["Python", "SQL"], "must_have": ["Python", "AWS"], "nice_to_have": []},
                )
        elif "write tailored cover letters" in system:
            self.writer_rounds += 1
            self.instructions_seen[f"letter_writer_{self.writer_rounds}"] = system
            yield _text(f"```\nDraft number {self.writer_rounds}.\n```")
        elif "reviewing a cover letter" in system:
            self.instructions_seen["letter_critic"] = system
            if _last_is_tool_result(llm_request):
                yield _text("APPROVED")
                return
            self.critic_rounds += 1
            if self.critic_rounds >= self.approve_on_round:
                yield _call("approve_letter", {})
            else:
                yield _text("Fit 3, Specifics 3, Tone 4, Length 4\n1. Name the company in the opening.")
        else:
            raise AssertionError(f"Unexpected agent instruction: {system[:80]!r}")


def _run(fake: ScriptedLlm) -> dict:
    for module in (gap_analyst, letter_writer, letter_critic):
        module.MODEL = fake
    root = build_dev_pipeline()

    async def go():
        runner = InMemoryRunner(agent=root, app_name="test")
        session = await runner.session_service.create_session(app_name="test", user_id="u")
        msg = types.Content(role="user", parts=[types.Part(text="Run the coach on the mock data.")])
        authors = []
        async for event in runner.run_async(user_id="u", session_id=session.id, new_message=msg):
            authors.append(event.author)
        final = await runner.session_service.get_session(app_name="test", user_id="u", session_id=session.id)
        return final.state, authors

    state, authors = asyncio.run(go())
    return {"state": state, "authors": authors}


@pytest.fixture(autouse=True)
def restore_models():
    saved = {m: m.MODEL for m in (gap_analyst, letter_writer, letter_critic)}
    yield
    for m, model in saved.items():
        m.MODEL = model


def test_loop_stops_when_critic_approves():
    fake = ScriptedLlm(approve_on_round=2, instructions_seen={})
    result = _run(fake)
    state = result["state"]

    assert fake.writer_rounds == 2, "writer should stop after the critic approves round 2"
    assert state["letter_approved"] is True
    assert state["cover_letter"] == "Draft number 2."
    assert state["critic_feedback"] == "APPROVED"
    gap = json.loads(state["gap_report"])
    assert gap["fit_score"] == 100, "fences stripped and score clamped"
    assert gap["missing"] == [] and gap["recommendations"] == []
    assert state["letter_word_count"] == 3
    assert "(counted by code; trust it over your own count): 3" in fake.instructions_seen["letter_critic"]

    # Placeholders resolved: the mock profile reached the gap analyst, and the
    # second writer pass saw the first draft and the critic's notes.
    assert "Aino Virtanen" in fake.instructions_seen["gap_analyst"]
    assert "{cv_profile}" not in fake.instructions_seen["gap_analyst"]
    assert "Draft number 1." in fake.instructions_seen["letter_writer_2"]
    assert "Name the company in the opening." in fake.instructions_seen["letter_writer_2"]

    for name in ("mock_intake", "gap_analyst", "letter_writer", "letter_critic"):
        assert name in result["authors"]


def test_loop_gives_up_after_max_iterations():
    fake = ScriptedLlm(approve_on_round=99, instructions_seen={})
    state = _run(fake)["state"]

    assert fake.writer_rounds == 3
    assert state["letter_approved"] is False
    assert state["cover_letter"] == "Draft number 3."
    assert state["critic_feedback"].startswith("Fit 3")
