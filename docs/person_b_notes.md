# Person B: status and notes for integration

## What is built

| Piece | File | Notes |
|---|---|---|
| `compute_skill_overlap` | `job_coach/tools/matching.py` | Signature is `(cv_skills, must_have, nice_to_have)`, not `(cv_skills, job_skills)` as in the plan, so must-haves can weigh more (75 % must-have + 25 % nice-to-have coverage). Aliases (`k8s` = `kubernetes`, `JS` = `JavaScript`, `ML` = `machine learning`...) and word-based matching (`AWS` matches `AWS Lambda`, `Java` never matches `JavaScript`). |
| `approve_letter` | `job_coach/tools/loop_control.py` | Sets `escalate = True` (ends `letter_loop`) and `state["letter_approved"] = True`. |
| `gap_analyst` | `job_coach/agents/gap_analyst.py` | Calls the tool once, may adjust the score by at most 10 points with a stated reason. |
| `letter_writer` | `job_coach/agents/letter_writer.py` | First draft, or revision of `{cover_letter?}` using `{critic_feedback?}`. |
| `letter_critic` | `job_coach/agents/letter_critic.py` | Scores fit, specifics, tone, length 1-5; approves only if all are 4 or more. |
| `letter_loop`, `writing_stage` | `job_coach/agents/writing_stage.py` | `build_writing_stage(interview_prep=None)` takes Person A's agent. |
| Mock intake | `job_coach/agents/mock_intake.py`, `job_coach/dev_pipeline.py`, `job_coach_mock/`, `mock_state.json` | Dev only; delete at integration (keep `mock_state.json` for the tests). |

All agents are built by `build_*()` functions, not module-level objects. An ADK
agent can only have one parent, so factories let tests and `agent.py` each
build their own tree.

## Changes to the state contract (please agree, Person A)

New keys:

| State key | Written by | Read by | Shape |
|---|---|---|---|
| `letter_approved` | `approve_letter` tool (and reset to `False` when `letter_loop` starts) | `report_writer` as `{letter_approved?}` | `True` / `False`. When `False`, the report should say the letter is the last unapproved draft. |

Extended keys (old fields kept, new ones added):

- `gap_report` also has `base_fit_score`, `score_rationale`, `strengths[]`.
  `missing[]` items are `{skill, priority}` and `recommendations[]` items are
  `{skill, action}`, so `report_writer` can show how to close each gap.
- `critic_feedback` is the literal text `APPROVED` when the critic approves.

`gap_analyst`, `letter_writer` and `letter_critic` use `include_contents="none"`:
they see only their instruction with state filled in, not the chat history. So
everything they need must be in `cv_profile` and `job_requirements`.

## Real-model status

The Person B half runs end to end on Lehmus (Gemma 4 31B, `jwwqblcgkizlhxjjbkcp`):
the tool calls work, and the loop revises once and then approves. That takes
about 90 s per run. See section 7 of `design_rationale.md` for what the tuning
changed.

## Trying it now

`adk web` lists a second app, **job_coach_mock**: `mock_intake` loads
`mock_state.json`, then `gap_analyst` and the writer/critic loop run on it. Send
any message. `job_coach` is still Person A's temporary tool-check agent.

## Integration checklist (Day 3)

1. In `job_coach/agent.py`, build `coach_pipeline` like `job_coach/dev_pipeline.py`
   does, but with `intake_stage` instead of `build_mock_intake()`,
   `build_writing_stage(interview_prep)`, and `report_writer` last.
2. Delete `job_coach_mock/`, `job_coach/dev_pipeline.py`,
   `job_coach/agents/mock_intake.py`, and point the fake-model test at
   `job_coach.agent`.
3. Make sure A's agents are new instances per build (or built only once),
   because of the one-parent rule.

## Shared-file changes

- `config.py`: added `LETTER_MAX_ITERATIONS`, `LETTER_MIN_WORDS`, `LETTER_MAX_WORDS`.
- `tools/__init__.py`: exports `compute_skill_overlap` and `approve_letter`.

## Output cleanup (Day 4 "handle malformed JSON")

`job_coach/agents/output_cleanup.py` holds callbacks that run in code, not in the model:

- `clean_gap_report` (after `gap_analyst`): strips code fences and chatter
  around the JSON, clamps `fit_score` to 0-100 (falls back to
  `base_fit_score`), and fills missing list fields with `[]`. If there is no
  JSON at all, the text is passed on unchanged.
- `clean_cover_letter` (after `letter_writer`): strips code fences.
- `count_letter_words` (before `letter_critic`): writes `letter_word_count`
  so the critic judges length from a real count.
- `finalise_critic_feedback` (after `letter_critic`): sets `critic_feedback` to
  exactly `APPROVED` when approved.

`extract_json_object` and `strip_code_fences` are reusable for `cv_profile` /
`job_requirements` if Person A wants the same cleanup.

## Tests

`pytest` runs without any API key:

- `tests/test_matching.py`: the matching tool.
- `tests/test_output_cleanup.py`: the JSON / fence cleanup.
- `tests/test_pipeline_fake_model.py`: runs the whole B pipeline with a scripted
  fake model. Checks that placeholders resolve, tools get called, state is
  written, the critic's approval stops the loop early, and the loop stops at 3
  rounds without approval. The fake model answers sloppily on purpose (fenced
  JSON, out-of-range score) to check the cleanup end to end.
