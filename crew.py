"""
Assemble and run the resume screening pipeline.

JD parse, resume parse, and scoring run as direct LangChain tool calls (no CrewAI tool
loop) so Groq never has to emit native function calls for those steps — avoiding
``tool_use_failed`` on models that mis-generate tool arguments.

The email draft uses a single CrewAI agent (no tools) for natural language only.
"""

from __future__ import annotations

import os
from typing import Any

from crewai import Crew, Process, Task
from dotenv import load_dotenv

from agents.email_writer import get_email_writer
from llm import get_llm
from prompts.email_prompt import EMAIL_PROMPT
from tools.jd_tool import jd_parse_tool
from tools.resume_tool import resume_parse_tool
from tools.scoring_tool import scoring_tool
from utils.groq_rate_limit import (
    compute_wait_seconds,
    is_groq_rate_limit_error,
    sleep_for_rate_limit,
)

load_dotenv()


def _task_output_raw(task: Task) -> str:
    """Return string output from a completed task (CrewAI version differences)."""
    if task.output is None:
        return ""
    out: Any = task.output
    raw = getattr(out, "raw", None)
    if raw is not None:
        return str(raw)
    return str(out)


def _run_crew_with_retry(crew, max_retries: int = 15) -> any:
    """
    Fallback: if the crew fails (e.g. rate limit), wait and retry kickoff.
    Per-request retries are handled in ``utils.groq_rate_limit``.
    """
    for attempt in range(max_retries):
        try:
            return crew.kickoff()

        except Exception as e:
            if not is_groq_rate_limit_error(e):
                raise

            wait_seconds = compute_wait_seconds(e)
            print(
                f"\n⚠️  Rate limit hit (crew-level fallback). "
                f"Waiting {wait_seconds:.1f}s before retry "
                f"(attempt {attempt + 1}/{max_retries})..."
            )
            sleep_for_rate_limit(e)
            print("   ▶️  Retrying crew kickoff...\n")
            continue

    raise RuntimeError(
        f"Crew failed after {max_retries} kickoff attempts due to rate limiting."
    )


def run_screening_crew(
    jd_text: str,
    resume_text: str,
    model_name: str = "llama3-70b-8192",
) -> dict[str, str]:
    """
    Parse JD and resume, score the match, then run one CrewAI task to draft the email.

    Sets ``GROQ_MODEL`` so LangChain tools use the same model as the email agent.
    """
    os.environ["GROQ_MODEL"] = model_name
    llm = get_llm(model_name)

    # Groq tool-calling is unreliable for CrewAI agent-orchestrated tools; call chains directly.
    jd_analysis = jd_parse_tool._run(jd_text=jd_text)
    resume_analysis = resume_parse_tool._run(resume_text=resume_text)
    score_result = scoring_tool._run(
        jd_analysis=jd_analysis, resume_analysis=resume_analysis
    )

    email_writer = get_email_writer(llm)
    email_instructions = EMAIL_PROMPT.strip()
    # Do not use an f-string for email_instructions: it contains {candidate_name}, etc.
    email_task_description = (
        "You are given three JSON blobs from screening. Write one professional "
        "selection or rejection email.\n\n"
        "--- Job description analysis (JSON) ---\n"
        + jd_analysis
        + "\n\n--- Resume analysis (JSON) ---\n"
        + resume_analysis
        + "\n\n--- Scoring result (JSON) ---\n"
        + score_result
        + "\n\n"
        "Extract: candidate_name from resume analysis; job_title from job analysis; "
        "verdict, overall_score as score, justification from scoring result.\n\n"
        "Follow this template and rules exactly:\n\n"
        + email_instructions
        + "\n\n"
        "Replace the placeholders using the extracted values. Your final answer must "
        "be only the email text in the required format (Subject line + body)."
    )
    task_email = Task(
        description=email_task_description,
        expected_output=(
            "A complete email with Subject line and body. "
            "Format: 'Subject: ...\\n\\n<email body>'"
        ),
        agent=email_writer,
    )

    crew = Crew(
        agents=[email_writer],
        tasks=[task_email],
        process=Process.sequential,
        verbose=True,
    )

    result = _run_crew_with_retry(crew)

    return {
        "jd_analysis": jd_analysis,
        "resume_analysis": resume_analysis,
        "score_result": score_result,
        "email": _task_output_raw(task_email),
        "final_output": str(result),
    }
