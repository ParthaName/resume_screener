"""CrewAI agent: drafts professional selection or rejection emails (LLM only, no tools)."""

from __future__ import annotations

from typing import Any

from crewai import Agent


def get_email_writer(llm: Any) -> Agent:
    """Build the HR Communications Specialist agent."""
    return Agent(
        role="HR Communications Specialist",
        goal="Write professional, empathetic, and well-structured candidate emails",
        backstory="""You are an HR communications expert known for writing the kindest
        rejection emails in the industry and the most exciting selection emails.
        Candidates always feel respected and valued after reading your emails,
        regardless of the outcome.""",
        tools=[],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
