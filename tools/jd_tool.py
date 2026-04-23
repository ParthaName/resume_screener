"""CrewAI-native tool: parse a raw job description into structured JSON via Groq + LangChain."""
from __future__ import annotations
from typing import Type
from crewai.tools import BaseTool
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from prompts.jd_prompt import JD_PROMPT


class JDParseInput(BaseModel):
    jd_text: str = Field(
        ...,
        description=(
            "The FULL raw job description as plain text only. Paste the complete text "
            "from the task. Do NOT pass a JSON object, do NOT pass job_title/required_skills "
            "fields here — those are produced by this tool's output, not its input."
        ),
    )


class JDParseTool(BaseTool):
    name: str = "parse_job_description"
    description: str = (
        "Input: jd_text = the complete raw job posting as one plain-text string. "
        "Output: JSON string with job_title, required_skills, preferred_skills, "
        "minimum_experience_years, education_requirement, key_responsibilities. "
        "Never use the output schema as the value of jd_text."
    )
    args_schema: Type[BaseModel] = JDParseInput

    def _run(self, jd_text: str) -> str:
        from llm import get_langchain_llm
        llm = get_langchain_llm()
        prompt = PromptTemplate(template=JD_PROMPT, input_variables=["jd_text"])
        chain = prompt | llm | StrOutputParser()
        return chain.invoke({"jd_text": jd_text})


jd_parse_tool = JDParseTool()