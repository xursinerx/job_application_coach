"""Runs the full coach_pipeline with a scripted fake model instead of a real LLM."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import AsyncGenerator

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from job_coach.agent import build_coach_pipeline
from job_coach.agents import (
    cv_parser,
    gap_analyst,
    interview_prep,
    job_analyzer,
    letter_critic,
    letter_writer,
    report_writer,
)
from job_coach.tools.output import NOT_APPROVED_NOTE

FAKE_MODEL_MODULES = (cv_parser, job_analyzer, gap_analyst, letter_writer, letter_critic, interview_prep, report_writer)

PROFILE = '{"name": "Jane Doe", "skills": ["Python", "SQL"], "experience": [], "education": []}'
JOB = '{"title": "ML Engineer", "company": "Brightleaf Health", "must_have": ["Python", "AWS"]}'
LETTER = "Dear Brightleaf Health hiring team,\n\nI build Python data pipelines.\n\nJane Doe"
QUESTIONS = "1. **How have you used Python?**\n   - Why they ask: core skill\n   - Answer angle: the thesis project"
MATCH_REPORT = "# Application pack: ML Engineer at Brightleaf Health\n\n## Match report\n**Fit score: 50/100.**"


def _text(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


def _call(name: str, args: dict) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))])
    )


def _tool_result(req: LlmRequest) -> dict | None:
    last = req.contents[-1] if req.contents else None
    if last and last.parts and last.parts[-1].function_response:
        return last.parts[-1].function_response.response
    return None


class ScriptedLlm(BaseLlm):

    model: str = "scripted"
    cv_path: str = ""
    approve: bool = True
    report_texts: list = []
    question_replies: list = []
    instructions_seen: dict = {}
    save_results: list = []
    inline_seen: list = []
    cv_requests: list = []

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        system = str(llm_request.config.system_instruction or "")
        for content in llm_request.contents or []:
            self.inline_seen += [p.inline_data.display_name for p in content.parts or [] if p.inline_data]
        result = _tool_result(llm_request)

        if "You parse CVs" in system:
            self.cv_requests.append(" ".join(p.text or "" for c in llm_request.contents for p in c.parts or []))
            yield _call("read_cv", {"file_path": self.cv_path}) if result is None else _text(
                PROFILE if result["status"] == "success" else '{"error": "%s"}' % result["error_message"]
            )
        elif "You analyse job postings" in system:
            yield _call("read_job_posting_file", {"file_path": "posting_ml_engineer.txt"}) if result is None else _text(JOB)
        elif "gap analyst" in system:
            yield _text('{"fit_score": 50, "matched": ["Python"], "missing": [{"skill": "AWS", "priority": "must_have"}]}')
        elif "write tailored cover letters" in system:
            yield _text(LETTER)
        elif "reviewing a cover letter" in system:
            if result is not None:
                yield _text("APPROVED")
            elif self.approve:
                yield _call("approve_letter", {})
            else:
                yield _text("Fit 3, Specifics 3, Tone 4, Length 4\n1. Mention AWS honestly.")
        elif "You prepare candidates for job interviews" in system:
            self.instructions_seen["interview_prep"] = system
            yield _text(self.question_replies.pop(0) if self.question_replies else f"```markdown\n{QUESTIONS}\n```")
        elif "You assemble the final application pack" in system:
            self.instructions_seen["report_writer"] = system
            if self.report_texts:
                text = self.report_texts.pop(0)
                yield _text(text) if text else LlmResponse(content=types.Content(role="model", parts=[]))
            elif result is None:
                yield _call("save_report", {"filename": "jane_doe_ml_engineer", "content": MATCH_REPORT})
            else:
                self.save_results.append(result)
                yield _text(f"Saved to {result.get('report_path')}. Fit score 50/100.")
        else:
            raise AssertionError(f"Unexpected agent instruction: {system[:80]!r}")


@pytest.fixture(autouse=True)
def restore_models():
    saved = {m: m.MODEL for m in FAKE_MODEL_MODULES}
    yield
    for m, model in saved.items():
        m.MODEL = model


@pytest.fixture(autouse=True)
def output_dir(tmp_path, monkeypatch):
    out = tmp_path / "output"
    monkeypatch.setattr("job_coach.tools.output.OUTPUT_DIR", out)
    return out


@pytest.fixture
def cv_file(tmp_path):
    path = tmp_path / "cv.txt"
    path.write_text("Jane Doe\nPython developer", encoding="utf-8")
    return str(path)


def _run(fake: ScriptedLlm, runs: int = 1, attachment: types.Part | None = None) -> dict:
    for module in FAKE_MODEL_MODULES:
        module.MODEL = fake
    root = build_coach_pipeline()

    async def go():
        runner = InMemoryRunner(agent=root, app_name="test")
        session = await runner.session_service.create_session(app_name="test", user_id="u")
        authors, texts = [], []
        for _ in range(runs):
            text = "Here is my CV, job: posting_ml_engineer.txt" if attachment else f"CV: {fake.cv_path}, job: posting_ml_engineer.txt"
            parts = [types.Part(text=text)] + ([attachment] if attachment else [])
            msg = types.Content(role="user", parts=parts)
            async for event in runner.run_async(user_id="u", session_id=session.id, new_message=msg):
                authors.append(event.author)
                for part in event.content.parts if event.content and event.content.parts else []:
                    if part.text:
                        texts.append(part.text)
        final = await runner.session_service.get_session(app_name="test", user_id="u", session_id=session.id)
        return {"state": final.state, "authors": authors, "texts": texts}

    return asyncio.run(go())


def make_fake(cv_path: str, approve: bool = True, report_texts=None, question_replies=None) -> ScriptedLlm:
    return ScriptedLlm(
        cv_path=cv_path,
        approve=approve,
        report_texts=list(report_texts or []),
        question_replies=list(question_replies or []),
        instructions_seen={},
        save_results=[],
        inline_seen=[],
        cv_requests=[],
    )


def test_full_run_saves_report_with_every_section(cv_file, output_dir):
    fake = make_fake(cv_file)
    result = _run(fake)
    state = result["state"]

    assert fake.save_results[0]["status"] == "success"
    path = Path(state["report_path"])
    assert path.parent == output_dir and path.name.startswith("jane_doe_ml_engineer_")

    report = path.read_text(encoding="utf-8")
    assert report.startswith(MATCH_REPORT)
    assert LETTER in report
    assert QUESTIONS in report
    assert NOT_APPROVED_NOTE not in report

    assert state["interview_questions"] == QUESTIONS
    for name in ("cv_parser", "job_analyzer", "gap_analyst", "letter_writer", "letter_critic",
                 "interview_prep", "report_writer"):
        assert name in result["authors"]


def test_agents_see_earlier_results(cv_file):
    fake = make_fake(cv_file)
    _run(fake)
    for name in ("interview_prep", "report_writer"):
        seen = fake.instructions_seen[name]
        assert "Jane Doe" in seen and "Brightleaf Health" in seen and '"fit_score": 50' in seen
        assert "{cv_profile}" not in seen


def test_unapproved_letter_is_flagged_in_report(cv_file):
    state = _run(make_fake(cv_file, approve=False))["state"]
    report = Path(state["report_path"]).read_text(encoding="utf-8")
    assert NOT_APPROVED_NOTE in report
    assert "1. Mention AWS honestly." in report


def test_failed_intake_saves_no_report(output_dir):
    fake = make_fake("no_such_cv.pdf")
    result = _run(fake)
    assert fake.save_results == []
    assert "report_writer" not in fake.instructions_seen
    assert result["state"]["report_path"] == ""
    assert not output_dir.exists()
    assert sum("Could not read the CV" in t for t in result["texts"]) == 1


def test_second_run_does_not_reuse_old_questions(cv_file):
    fake = make_fake(cv_file, question_replies=[QUESTIONS, ""])
    state = _run(fake, runs=2)["state"]
    assert state["interview_questions"] == ""
    report = Path(state["report_path"]).read_text(encoding="utf-8")
    assert QUESTIONS not in report


def test_report_is_saved_when_model_skips_the_tool(cv_file, output_dir):
    fake = make_fake(cv_file, report_texts=[MATCH_REPORT])
    result = _run(fake)
    assert fake.save_results == []
    path = Path(result["state"]["report_path"])
    assert path.parent == output_dir and path.name.startswith("jane_doe_ml_engineer_")
    report = path.read_text(encoding="utf-8")
    assert report.startswith(MATCH_REPORT) and LETTER in report and QUESTIONS in report
    assert any(f"Saved the report to {path}" in t for t in result["texts"])


def test_empty_reply_on_second_run_does_not_save_old_match_report(cv_file, output_dir):
    fake = make_fake(cv_file, report_texts=[MATCH_REPORT, ""])
    result = _run(fake, runs=2)
    assert result["state"]["report_path"] == ""
    assert len(list(output_dir.iterdir())) == 1
    assert result["texts"][-1] == "No report file was saved."


def test_null_name_and_title_are_left_out_of_file_name():
    state = {"cv_profile": '{"name": null}', "job_requirements": '{"title": null}'}
    assert report_writer._fallback_filename(state) == "_"


def test_attached_cv_is_saved_and_read_from_its_path(tmp_path, monkeypatch, output_dir):
    """In adk web the CV can be attached; no model call may get the file itself (Lehmus has no /files)."""
    from job_coach.agents import attachments

    uploads = tmp_path / "uploads"
    monkeypatch.setattr(attachments, "UPLOADS_DIR", uploads)
    pdf = Path(__file__).resolve().parent.parent / "samples" / "cv_aino_virtanen.pdf"
    blob = types.Blob(mime_type="application/pdf", data=pdf.read_bytes(), display_name="cv_aino_virtanen.pdf")
    saved = attachments.save_attachment(blob)

    fake = make_fake(str(saved))
    state = _run(fake, attachment=types.Part(inline_data=blob))["state"]

    assert fake.inline_seen == []
    assert f"saved at {saved}" in fake.cv_requests[0]
    assert Path(state["report_path"]).exists()

