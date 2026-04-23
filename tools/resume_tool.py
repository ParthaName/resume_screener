"""CrewAI-native tool: parse raw resume text into structured JSON via Groq + LangChain."""
from __future__ import annotations
from typing import Type
from crewai.tools import BaseTool
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from prompts.resume_prompt import RESUME_PROMPT


class ResumeParseInput(BaseModel):
    resume_text: str = Field(
        ...,
        description=(
            "The FULL raw resume as plain text only. Do NOT pass parsed JSON or "
            "candidate_name/skills fields — those come from this tool's output."
        ),
    )


class ResumeParseTool(BaseTool):
    name: str = "parse_resume"
    description: str = (
        "Input: resume_text = the complete raw resume as one plain-text string. "
        "Output: JSON with candidate_name, skills, experience, etc. "
        "Never use the output schema as the value of resume_text."
    )
    args_schema: Type[BaseModel] = ResumeParseInput

    def _run(self, resume_text: str) -> str:
        from llm import get_langchain_llm
        llm = get_langchain_llm()
        prompt = PromptTemplate(template=RESUME_PROMPT, input_variables=["resume_text"])
        chain = prompt | llm | StrOutputParser()
        return chain.invoke({"resume_text": resume_text})


resume_parse_tool = ResumeParseTool()