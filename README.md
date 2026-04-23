# 📄 AI-Powered Resume Screener

> A multi-agent AI system that reads job descriptions, screens resumes, scores candidates, and auto-generates professional selection/rejection emails — built with **CrewAI**, **LangChain**, **Groq**, and **Streamlit**.

---

## 🎯 What It Does

Paste a job description, upload a resume (PDF or text), and the system runs a **4-agent CrewAI pipeline** that:

1. **Extracts** structured requirements from the job description
2. **Parses** the candidate's resume into a structured profile
3. **Scores** the candidate across skills, experience, and education (0–100)
4. **Writes** a professional selection or rejection email automatically

---

## 🖥️ Demo Screenshot

```
┌─────────────────────────────────────────────────────────────┐
│  📋 Job Description        │  📄 Candidate Resume           │
│  ┌──────────────────────┐  │  ┌──────────────────────────┐  │
│  │ Paste JD here...     │  │  │ Upload PDF | Paste Text  │  │
│  └──────────────────────┘  │  └──────────────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│              🔍 Screen Candidate                             │
├─────────────────────────────────────────────────────────────┤
│  🎯 Overall  │ 🛠️ Skills  │ 💼 Experience │ 🎓 Education   │
│     82/100   │   90/100   │    75/100     │    80/100      │
├─────────────────────────────────────────────────────────────┤
│  ✅ SELECTED — Candidate meets the requirements             │
│  ✉️  Auto-generated email ready to send                     │
└─────────────────────────────────────────────────────────────┘
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                    CREWAI LAYER                      │
│         (Orchestration, sequencing, context)         │
│                                                      │
│   Agent 1      Agent 2      Agent 3      Agent 4    │
│  JD Analyst  Resume Parser  Scorer    Email Writer   │
└──────┬──────────────┬───────────┬────────────┬──────┘
       │              │           │            │
┌──────┴──────────────┴───────────┴────────────┴──────┐
│                  LANGCHAIN LAYER                     │
│         (PromptTemplates, Tools, ChatGroq)           │
│                                                      │
│  jd_parse_tool  resume_parse_tool  scoring_tool      │
│  PromptTemplate PromptTemplate     PromptTemplate    │
└──────────────────────────────────────────────────────┘
                         │
              ┌──────────┴──────────┐
              │     GROQ API        │
              │  llama3-70b-8192    │
              └─────────────────────┘
```

### Agent Responsibilities

| Agent | Role | Tool Used |
|---|---|---|
| **JD Analyst** | Extracts skills, experience, education from job description | `parse_job_description` (LangChain) |
| **Resume Parser** | Extracts candidate profile from resume text | `parse_resume` (LangChain) |
| **Scorer** | Scores candidate against JD, returns verdict | `score_candidate` (LangChain) |
| **Email Writer** | Drafts selection or rejection email | LLM only (no tool) |

---

## 📁 Project Structure

```
resume_screener/
├── app.py                  # Streamlit UI entry point
├── crew.py                 # CrewAI Crew + Task assembly
├── llm.py                  # Shared ChatGroq LLM factory
├── .env                    # API keys (not committed to git)
├── requirements.txt
│
├── agents/
│   ├── jd_analyst.py       # CrewAI Agent: Job Description Analyst
│   ├── resume_parser.py    # CrewAI Agent: Resume Screening Specialist
│   ├── scorer.py           # CrewAI Agent: Candidate Evaluation Expert
│   └── email_writer.py     # CrewAI Agent: HR Communications Specialist
│
├── tools/
│   ├── jd_tool.py          # LangChain @tool: JD parsing via Groq
│   ├── resume_tool.py      # LangChain @tool: Resume parsing via Groq
│   └── scoring_tool.py     # LangChain @tool: Candidate scoring via Groq
│
├── prompts/
│   ├── jd_prompt.py        # PromptTemplate for JD analysis
│   ├── resume_prompt.py    # PromptTemplate for resume parsing
│   ├── scoring_prompt.py   # PromptTemplate for scoring
│   └── email_prompt.py     # PromptTemplate for email generation
│
└── utils/
    ├── pdf_reader.py       # PDF → plain text extraction (pdfplumber)
    └── helpers.py          # clean_text(), parse_json_safely()
```

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | [Streamlit](https://streamlit.io) |
| Agent Orchestration | [CrewAI](https://crewai.com) |
| LLM Framework | [LangChain](https://langchain.com) |
| LLM Provider | [Groq API](https://console.groq.com) |
| Default Model | `llama3-70b-8192` |
| PDF Parsing | [pdfplumber](https://github.com/jsvine/pdfplumber) |
| Environment | python-dotenv |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/resume-screener.git
cd resume-screener
```

### 2. Create a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

Get a free Groq API key at [console.groq.com](https://console.groq.com), then:

```bash
# Create a .env file in the project root
echo "GROQ_API_KEY=your_groq_api_key_here" > .env
```

Or paste it directly in the app sidebar when running.

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📋 How to Use

1. **Paste a Job Description** in the left panel
2. **Upload a Resume** as PDF or paste it as text in the right panel
3. Click **🔍 Screen Candidate**
4. Wait ~30–60 seconds for all 4 agents to complete
5. Review:
   - Score breakdown across 4 dimensions
   - SELECTED ✅ or REJECTED ❌ verdict
   - Matched and missing skills
   - Auto-generated email (editable before download)

---

## 🧠 Agent Flow (Detailed)

```
User Input: JD Text + Resume Text
          │
          ▼
    ┌───────────────┐
    │  Task 1       │  JD Analyst uses jd_parse_tool
    │  JD Analysis  │  → Returns structured JSON
    └───────┬───────┘
            │
    ┌───────▼───────┐
    │  Task 2       │  Resume Parser uses resume_parse_tool
    │  Resume Parse │  → Returns structured JSON
    └───────┬───────┘
            │
    ┌───────▼───────┐  context = [Task 1, Task 2]
    │  Task 3       │  Scorer uses scoring_tool
    │  Scoring      │  → Returns scores + verdict JSON
    └───────┬───────┘
            │
    ┌───────▼───────┐  context = [Task 3, Task 1, Task 2]
    │  Task 4       │  Email Writer uses LLM directly
    │  Email Draft  │  → Returns Subject + email body
    └───────────────┘
            │
            ▼
    Streamlit displays results
```

---

## 🔧 Configuration

### Switch Models

In the sidebar, choose from:

| Model | Speed | Quality |
|---|---|---|
| `llama3-70b-8192` | Medium | ⭐⭐⭐⭐⭐ Best |
| `llama3-8b-8192` | Fast | ⭐⭐⭐ Good |
| `mixtral-8x7b-32768` | Fast | ⭐⭐⭐⭐ Great |

### Scoring Threshold

By default, candidates with `overall_score >= 70` are marked **SELECTED**. To change this, edit `prompts/scoring_prompt.py`:

```python
# Change the verdict rule line:
"Verdict rule: overall_score >= 70 → SELECTED, else → REJECTED"
```

---

## 📦 Requirements

```
streamlit
crewai
crewai-tools
langchain
langchain-groq
langchain-community
langchain-core
groq
pdfplumber
python-dotenv
```

---

## 🐛 Troubleshooting

**`ModuleNotFoundError`**
```bash
# Make sure you installed all dependencies
pip install -r requirements.txt
```

**`GROQ_API_KEY not set`**
```bash
# Check your .env file exists and has the correct key
cat .env
```

**`JSON parsing errors in results`**
- This can occasionally happen if the LLM returns malformed JSON
- Try switching to `llama3-70b-8192` for more reliable structured output
- The `parse_json_safely()` utility in `utils/helpers.py` handles most edge cases

**`CrewAI task output is empty`**
- Ensure the task descriptions are explicit about which tool to call
- Check the terminal for verbose CrewAI logs to trace which agent failed

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [CrewAI](https://crewai.com) — multi-agent orchestration framework
- [LangChain](https://langchain.com) — LLM tooling and prompt management
- [Groq](https://groq.com) — blazing fast LLM inference API
- [Streamlit](https://streamlit.io) — rapid Python web UI framework

---

<p align="center">Built with ❤️ using CrewAI + LangChain + Groq + Streamlit</p>
