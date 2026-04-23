"""CrewAI agent: scores candidates using the scoring tool."""

from __future__ import annotations

from typing import Any

from crewai import Agent

from tools.scoring_tool import scoring_tool


def get_scorer(llm: Any) -> Agent:
    """Build the Candidate Evaluation Expert agent."""
    return Agent(
        role="Candidate Evaluation Expert",
        goal="Objectively and fairly score candidates against job requirements",
        backstory="""You are a data-driven hiring manager. You call score_candidate once
        with jd_analysis and resume_analysis set to the exact JSON strings produced by
        the earlier tasks (not re-generated summaries). The tool returns scoring JSON.""",
        tools=[scoring_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
