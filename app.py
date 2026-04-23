"""
Streamlit UI for the AI-Powered Resume Screener (CrewAI + LangChain + Groq).
"""

from __future__ import annotations

import os
import time

import streamlit as st
from dotenv import load_dotenv

from crew import run_screening_crew
from utils.helpers import parse_json_safely
from utils.pdf_reader import extract_text_from_pdf

load_dotenv()

st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="📄",
    layout="wide",
)

# --- Sidebar ---
with st.sidebar:
    st.title("📄 AI Resume Screener")
    st.markdown(
        """
        **Pipeline**

        1. **JD parse** — structured requirements (LangChain)  
        2. **Resume parse** — candidate profile (LangChain)  
        3. **Scoring** — match scores and verdict (LangChain)  
        4. **Email** — professional response (CrewAI agent, no tools)  
        """
    )

    st.divider()

    # ── Model Provider Toggle ──────────────────────────────────────────────
    provider = st.radio(
        "LLM Provider",
        options=["🖥️ Local (Ollama)", "☁️ Groq API"],
        index=0,
        horizontal=True,
    )

    if provider == "🖥️ Local (Ollama)":
        model_name = st.selectbox(
            "Ollama Model",
            options=[
                "qwen2.5:1.5b",
                "qwen3.5:latest",   # ⭐ Best for this task
                "gemma3:4b",        # Lighter / faster
            ],
            index=0,
        )
        st.success("✅ No API key needed — running locally!")
        st.caption(f"Make sure Ollama is running: `ollama serve`")

    else:
        env_key = os.getenv("GROQ_API_KEY") or ""
        sidebar_key = st.text_input(
            "GROQ_API_KEY",
            value=env_key,
            type="password",
            help="Paste your Groq API key if not set in .env",
        )
        if sidebar_key.strip():
            os.environ["GROQ_API_KEY"] = sidebar_key.strip()

        model_name = st.selectbox(
            "Groq Model",
            options=[
                "llama-3.3-70b-versatile",                    # ⭐ Best
                "llama-3.1-8b-instant",                        # Fastest
                "groq/compound",                               # Compound (RPM/TPM limits apply)
                "groq/compound-mini",
                "meta-llama/llama-4-scout-17b-16e-instruct",  # Llama 4
                "moonshotai/kimi-k2-instruct",                 # Kimi K2
                "qwen/qwen3-32b",                              # Qwen3
            ],
            index=0,
        )
        st.caption(
            "⚠️ Groq RPM/TPM limits: each failing request waits ~60s (configurable via "
            "GROQ_RATE_LIMIT_WAIT_SECONDS) then retries."
        )

    st.divider()

    with st.expander("⚙️ How it works"):
        st.markdown(
            """
            **Flow**

            - JD and resume are parsed and scored via direct LLM calls (no Groq orchestrator
              tool-calling, so Groq tool_use_failed on those steps is avoided).  
            - One CrewAI agent drafts the email from the JSON results.  

            **Local Ollama Tips**

            - Run `ollama serve` before starting the app  
            - `qwen3.5:latest` gives best JSON output quality  
            - No rate limits, no API key, fully private  
            """
        )

# --- Main ---
st.title("AI-Powered Resume Screener")
st.caption("Powered by CrewAI + LangChain + Ollama / Groq")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Job Description")
    jd_text = st.text_area("Paste the job description here", height=350)

with col2:
    st.subheader("📄 Candidate Resume")
    tab1, tab2 = st.tabs(["Upload PDF", "Paste Text"])
    uploaded_file = None
    resume_paste = ""
    with tab1:
        uploaded_file = st.file_uploader(".pdf files only", type=["pdf"])
    with tab2:
        resume_paste = st.text_area(
            "Paste resume text here",
            height=300,
        )

st.divider()

screen_btn = st.button(
    "🔍 Screen Candidate",
    use_container_width=True,
    type="primary",
)

resume_text = ""
if uploaded_file is not None:
    resume_text = extract_text_from_pdf(uploaded_file)
elif resume_paste and resume_paste.strip():
    resume_text = resume_paste.strip()

if screen_btn:
    if not (jd_text and jd_text.strip()) or not resume_text:
        st.warning("Please provide both a Job Description and a Resume")
    elif provider == "☁️ Groq API" and not (os.getenv("GROQ_API_KEY") or "").strip():
        st.warning("Please set GROQ_API_KEY in .env or paste it in the sidebar.")
    else:
        with st.status("🤖 AI Agents are working...", expanded=True) as status:
            st.write(f"🚀 Starting CrewAI pipeline using **{model_name}**...")
            if provider == "🖥️ Local (Ollama)":
                st.write("🖥️ Using local Ollama — no rate limits!")
            else:
                st.write("⏳ Free tier Groq: agents auto-retry if rate limit is hit...")
            try:
                results = run_screening_crew(
                    jd_text.strip(),
                    resume_text,
                    model_name=model_name,
                )
                st.session_state["results"] = results
                st.write("✅ All agents completed successfully!")
                status.update(label="✅ Screening Complete!", state="complete")
            except Exception as e:
                status.update(label="❌ Screening Failed", state="error")
                st.error(f"Error: {str(e)}")

# --- Results ---
if "results" in st.session_state:
    results = st.session_state["results"]

    st.subheader("📊 Screening Results")
    score_data = parse_json_safely(results["score_result"])

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("🎯 Overall Score",      score_data.get("overall_score", "—"))
    with m2:
        st.metric("🛠️ Skills Match",       score_data.get("skills_match_score", "—"))
    with m3:
        st.metric("💼 Experience Match",   score_data.get("experience_match_score", "—"))
    with m4:
        st.metric("🎓 Education Match",    score_data.get("education_match_score", "—"))

    verdict = str(score_data.get("verdict", "")).upper()
    if verdict == "SELECTED":
        st.success("✅ SELECTED — Candidate meets the requirements")
    else:
        st.error("❌ REJECTED — Candidate does not meet the requirements")

    st.info(f"💬 {score_data.get('justification', '')}")

    sk1, sk2 = st.columns(2)
    with sk1:
        matched = score_data.get("matched_skills") or []
        st.success(f"**Matched skills:** {', '.join(matched) if matched else '—'}")
    with sk2:
        missing = score_data.get("missing_skills") or []
        st.error(f"**Missing skills:** {', '.join(missing) if missing else '—'}")

    st.subheader("✉️ Auto-Generated Email")
    email_text = st.text_area(
        "Review and edit before sending:",
        value=results.get("email", ""),
        height=300,
        key="email_editor",
    )
    st.download_button(
        label="📥 Download Email as .txt",
        data=email_text,
        file_name="candidate_email.txt",
        mime="text/plain",
    )

    with st.expander("🔍 View Raw Agent Outputs"):
        st.subheader("JD Analysis")
        st.json(parse_json_safely(results["jd_analysis"]))
        st.subheader("Resume Analysis")
        st.json(parse_json_safely(results["resume_analysis"]))