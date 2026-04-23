"""Prompt template string for candidate scoring against job requirements."""

SCORING_PROMPT = """
You are an objective candidate evaluation expert. Compare the candidate profile 
against the job requirements and score them.

Job Requirements:
{jd_analysis}

Candidate Profile:
{resume_analysis}

Return ONLY a valid JSON object with these exact keys:

{{
  "overall_score": number (0-100),
  "skills_match_score": number (0-100),
  "experience_match_score": number (0-100),
  "education_match_score": number (0-100),
  "justification": "2-3 sentence explanation of the score",
  "verdict": "SELECTED" or "REJECTED",
  "matched_skills": ["skill1", "skill2"],
  "missing_skills": ["skill1", "skill2"]
}}

Verdict rule: overall_score >= 70 → SELECTED, else → REJECTED
Return only the JSON. No explanation. No markdown.
"""
