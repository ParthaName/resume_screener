"""Prompt template for HR-style selection or rejection emails."""

EMAIL_PROMPT = """
You are a professional HR communications specialist. Write a professional email 
based on the screening result below.

Candidate Name   : {candidate_name}
Job Title        : {job_title}
Verdict          : {verdict}
Score            : {score}/100
Justification    : {justification}

Rules:
- If SELECTED: Warm, encouraging tone. Invite for next round interview. 
  Mention the role. 3-4 short paragraphs.
- If REJECTED: Polite, respectful tone. Thank them for applying. 
  Encourage future applications. No harsh language. 2-3 short paragraphs.

Format your response exactly like this:
Subject: <subject line here>

<email body here>

Write the email now:
"""
