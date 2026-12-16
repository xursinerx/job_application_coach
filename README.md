# Job Application Coach

A multi-agent system built with [Google ADK](https://google.github.io/adk-docs/). Give it a CV and a job posting, and it returns a match report, a tailored cover letter and likely interview questions.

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
adk web          # browser UI at http://localhost:8000, pick "job_coach"
adk run job_coach   # terminal chat
```

Example message: `Analyse my CV cv_aino_virtanen.pdf against posting_ml_engineer.txt`

File names are looked up in `samples/`; any other path, a job posting URL, or pasted posting text also works.

## Test

```bash
pytest
```

## Layout

```
job_coach/
  agent.py      # defines root_agent (loaded by adk)
  config.py     # model name and settings
  agents/       # one file per agent
  tools/        # function tools the agents call
samples/        # fictional sample CVs and postings; put real CVs in samples/private/ (git-ignored)
output/         # generated reports (git-ignored)
```
