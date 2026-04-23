"""CrewAI-native tool: score candidate profile against JD analysis JSON strings."""
from __future__ import annotations
from typing import Type
from crewai.tools import BaseTool
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from prompts.scoring_prompt import SCORING_PROMPT


class ScoringInput(BaseModel):
    jd_analysis: str = Field(
        ...,
        description=(
            "Exact JSON string returned by parse_job_description (task 1). "
            "Pass the prior tool output as a string, not a rewritten summary."
        ),
    )
    resume_analysis: str = Field(
        ...,
        description=(
            "Exact JSON string returned by parse_resume (task 2). "
            "Pass the prior tool output as a string."
        ),
    )


class ScoringTool(BaseTool):
    name: str = "score_candidate"
    description: str = (
        "Input: jd_analysis and resume_analysis must be the JSON strings from the "
        "earlier parse_job_description and parse_resume results. "
        "Output: JSON with scores, verdict SELECTED/REJECTED, justification, skills lists."
    )
    args_schema: Type[BaseModel] = ScoringInput

    def _run(self, jd_analysis: str, resume_analysis: str) -> str:
        from llm import get_langchain_llm
        llm = get_langchain_llm()
        prompt = PromptTemplate(
            template=SCORING_PROMPT,
            input_variables=["jd_analysis", "resume_analysis"],
        )
        chain = prompt | llm | StrOutputParser()
        return chain.invoke({"jd_analysis": jd_analysis, "resume_analysis": resume_analysis})


scoring_tool = ScoringTool()