"""CrewAI agent: parses resumes using the resume parse tool."""

from __future__ import annotations

from typing import Any

from crewai import Agent

from tools.resume_tool import resume_parse_tool


def get_resume_parser(llm: Any) -> Agent:
    """Build the Resume Screening Specialist agent."""
    return Agent(
        role="Resume Screening Specialist",
        goal="Accurately parse resumes and extract all relevant candidate information",
        backstory="""You are a technical recruiter who has screened over 10,000 resumes.
        You call parse_resume once with resume_text = the FULL raw resume plain text from
        the task. Never pass parsed JSON or candidate fields as resume_text — only the
        original resume text.""",
        tools=[resume_parse_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
