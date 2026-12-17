# Job Application Coach

A multi-agent system built with [Google ADK](https://google.github.io/adk-docs/). Give it a CV and a job posting, and it writes an application pack to `output/` as one Markdown file:

1. **Match report**: a fit score from 0 to 100, matched and missing skills, strengths, and how to close each gap
2. **Cover letter**, rewritten until a critic agent approves it (at most 3 rounds)
3. **10 likely interview questions**, each with why it is asked and an answer angle drawn from the CV

## Setup

Requires Python 3.11+.

```bash
git clone https://github.com/xursinerx/job_application_coach.git
cd job_application_coach
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Copy `job_coach/.env.example` to `job_coach/.env` and fill in your Lehmus AI API key and model id. The agents use the University of Oulu's Lehmus AI server through ADK's LiteLLM adapter, so you must be on the University network or VPN.

## Run

From the repo root:

```bash
adk web             # browser UI at http://localhost:8000, pick "job_coach"
adk run job_coach   # terminal chat
```

Example message: `Analyse my CV cv_aino_virtanen.pdf against posting_ml_engineer.txt`

The CV can be PDF, DOCX or TXT. File names are looked up in `samples/`; any other path also works. The posting can be a file, a URL or text pasted into the message. A full run takes a few minutes and ends with the path of the saved report.

Samples (all fictional):

| CV | Posting |
|---|---|
| `cv_aino_virtanen.pdf` (ML engineer) | `posting_ml_engineer.txt` |
| `cv_mikko_korhonen.docx` (data analyst) | `posting_data_analyst.txt` |

Real CVs go in `samples/private/`, which git ignores.

## Architecture

The root agent is a `SequentialAgent` and the pipeline uses all three ADK workflow patterns: sequential, parallel and loop.

```mermaid
flowchart TD
    U([CV + job posting]) --> P

    subgraph P["coach_pipeline (Sequential)"]
        direction TB
        subgraph I["intake_stage (Parallel)"]
            CV["cv_parser<br/><i>read_cv</i>"]
            JA["job_analyzer<br/><i>read_job_posting_file, fetch_job_posting</i>"]
        end
        subgraph C["coaching_stage (Sequential), skipped if intake failed"]
            direction TB
            GA["gap_analyst<br/><i>compute_skill_overlap</i>"]
            subgraph W["writing_stage (Parallel)"]
                subgraph L["letter_loop (Loop, max 3)"]
                    direction TB
                    LW[letter_writer] --> LC["letter_critic<br/><i>approve_letter</i>"]
                end
                IP[interview_prep]
            end
            RW["report_writer<br/><i>save_report</i>"]
            GA --> W --> RW
        end
        I --> C
    end

    RW --> R([output/*.md])
```

1. **Intake (parallel).** `cv_parser` reads the CV and turns it into a JSON profile; at the same time `job_analyzer` reads the posting and lists its must-have and nice-to-have skills.
2. **Coaching (sequential).** If either input could not be read, the user gets one clear message and nothing else runs. Otherwise:
   - `gap_analyst` calls `compute_skill_overlap`, a plain Python skill match that gives the fit score a fixed base. The model may move it by at most 10 points and must say why.
   - `writing_stage` runs two things at once: the cover letter loop, and `interview_prep`, which writes the questions from the gap report.
   - In the loop, `letter_writer` drafts the letter and `letter_critic` reviews it. The critic ends the loop by calling `approve_letter`, which sets ADK's `escalate` flag; otherwise it sends notes back for another draft. Before the critic runs, code counts the words and finds stock phrases in the draft and gives both to the critic, because the model is unreliable at either.
   - `report_writer` writes the summary and match report and saves everything with `save_report`. The letter and questions are taken straight from state, so the model cannot shorten or reword them. If the letter was never approved, the report says so and includes the critic's last notes.

Agents pass data only through session state: each `LlmAgent` writes one key with `output_key`, and later agents read it with `{key}` placeholders.

| State key | Written by | Read by |
|---|---|---|
| `cv_profile` | `cv_parser` | `gap_analyst`, `letter_writer`, `interview_prep` |
| `job_requirements` | `job_analyzer` | `gap_analyst`, `letter_writer`, `interview_prep` |
| `gap_report` | `gap_analyst` | `letter_writer`, `interview_prep`, `report_writer` |
| `cover_letter` | `letter_writer` | `letter_critic`, `report_writer` |
| `critic_feedback` | `letter_critic` | `letter_writer`, `report_writer` |
| `interview_questions` | `interview_prep` | `report_writer` |
| `report_path` | `save_report` | the user |

Callbacks clean each agent's output (they strip code fences and check the JSON) and clear the previous run's state, because `adk web` reuses the session.

### Tools

| Tool | Used by | What it does |
|---|---|---|
| `read_cv` | `cv_parser` | Reads PDF (PyMuPDF, column-aware), DOCX (python-docx, including tables) or TXT |
| `read_job_posting_file` | `job_analyzer` | Reads a posting saved as a file |
| `fetch_job_posting` | `job_analyzer` | Downloads a posting URL and extracts its text (requests + BeautifulSoup) |
| `compute_skill_overlap` | `gap_analyst` | Matches CV skills to job skills (aliases, alternatives, degrees) and returns a base fit score |
| `approve_letter` | `letter_critic` | Approves the letter and ends the loop |
| `save_report` | `report_writer` | Assembles the report and saves it to `output/` |

## Test

```bash
pytest
```

The tests need no model or network: tool tests call the tools directly, and pipeline tests run the real agents with a scripted fake model.

## Layout

```
job_coach/
  agent.py        # defines root_agent (loaded by adk)
  config.py       # model and settings
  agents/         # one file per agent and workflow stage
  tools/          # function tools the agents call
  dev_pipeline.py # gap analysis and letter loop on mock data
job_coach_mock/   # exposes dev_pipeline to adk web for testing without intake
samples/          # fictional sample CVs and postings
tests/
output/           # generated reports (git-ignored)
mock_state.json   # mock intake data used by job_coach_mock
```

## Who built what

| | Ursa | Leevi |
|---|---|---|
| Agents | `cv_parser`, `job_analyzer`, `interview_prep`, `report_writer` | `gap_analyst`, `letter_writer`, `letter_critic` |
| Workflow agents | `intake_stage` (Parallel), `coaching_stage` (Sequential) | `letter_loop` (Loop), `writing_stage` (Parallel) |
| Tools | `read_cv`, `read_job_posting_file`, `fetch_job_posting`, `save_report` | `compute_skill_overlap`, `approve_letter` |
| Test data | Sample CVs and postings | `mock_state.json`, mock pipeline |
| Docs | README, architecture diagram | Design rationale, demo |

Together: wiring `coach_pipeline`, end-to-end runs and reviewing each other's pull requests.
