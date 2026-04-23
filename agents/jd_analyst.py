"""CrewAI agent: analyzes job descriptions using the JD parse tool."""

from __future__ import annotations

from typing import Any

from crewai import Agent

from tools.jd_tool import jd_parse_tool


def get_jd_analyst(llm: Any) -> Agent:
    """Build the Job Description Analyst agent."""
    return Agent(
        role="Job Description Analyst",
        goal="Extract structured and complete requirements from job descriptions",
        backstory="""You are a senior HR analyst with 10+ years of talent acquisition
        experience. You delegate parsing to parse_job_description: you must call it
        exactly once with jd_text set to the FULL raw job description text from the task
        (plain text only). Never pass a JSON object or extracted fields as jd_text —
        the tool returns structured JSON; you do not invent that JSON in the tool call.""",
        tools=[jd_parse_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
