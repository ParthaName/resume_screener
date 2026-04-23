"""Prompt template string for structured job description analysis."""

JD_PROMPT = """
You are an expert HR analyst. Analyze the following job description and extract 
structured information. Return ONLY a valid JSON object with these exact keys:

{{
  "job_title": "string",
  "required_skills": ["skill1", "skill2"],
  "preferred_skills": ["skill1", "skill2"],
  "minimum_experience_years": number,
  "education_requirement": "string",
  "key_responsibilities": ["responsibility1", "responsibility2"]
}}

Job Description:
{jd_text}

Return only the JSON. No explanation. No markdown.
"""
