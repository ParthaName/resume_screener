"""Prompt template string for structured resume parsing."""

RESUME_PROMPT = """
You are an expert resume parser. Extract structured information from the resume below.
Return ONLY a valid JSON object with these exact keys:

{{
  "candidate_name": "string",
  "email": "string",
  "total_experience_years": number,
  "skills": ["skill1", "skill2"],
  "education": {{
    "degree": "string",
    "institution": "string"
  }},
  "previous_job_titles": ["title1", "title2"],
  "key_achievements": ["achievement1", "achievement2"]
}}

Resume:
{resume_text}

Return only the JSON. No explanation. No markdown.
"""
