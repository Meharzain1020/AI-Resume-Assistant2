import os

import streamlit as st
from groq import Groq
from pypdf import PdfReader

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Custom CSS (dark, glassy, gradient look)
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp {
        background: radial-gradient(1200px 600px at 10% -10%, #2b1a5e 0%, transparent 60%),
                    radial-gradient(1000px 500px at 100% 0%, #0b3b5c 0%, transparent 55%),
                    #0b0d17;
        color: #e8eaf6;
    }

    /* Hero */
    .hero {
        padding: 2.2rem 2rem;
        border-radius: 22px;
        background: linear-gradient(135deg, rgba(124,58,237,.35), rgba(6,182,212,.25));
        border: 1px solid rgba(255,255,255,.12);
        backdrop-filter: blur(10px);
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 40px rgba(0,0,0,.35);
    }
    .hero h1 {
        font-size: 2.6rem; font-weight: 800; margin: 0;
        background: linear-gradient(90deg, #c4b5fd, #67e8f9);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero p { color: #cbd5e1; margin: .5rem 0 0 0; font-size: 1.05rem; }

    /* Cards */
    .card {
        padding: 1.2rem 1.4rem;
        border-radius: 16px;
        background: rgba(255,255,255,.05);
        border: 1px solid rgba(255,255,255,.10);
        margin-bottom: 1rem;
    }
    .pill {
        display: inline-block; padding: .2rem .7rem; margin: 0 .4rem .4rem 0;
        border-radius: 999px; font-size: .78rem; font-weight: 600;
        background: rgba(103,232,249,.12); color: #67e8f9;
        border: 1px solid rgba(103,232,249,.3);
    }

    /* Buttons */
    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(90deg, #7c3aed, #06b6d4);
        color: white; border: none; border-radius: 12px;
        padding: .65rem 1.4rem; font-weight: 700;
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(124,58,237,.45);
        color: white;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,.05);
        border-radius: 12px; padding: .5rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, rgba(124,58,237,.5), rgba(6,182,212,.4)) !important;
    }

    /* Inputs */
    .stTextArea textarea, .stTextInput input {
        background: rgba(255,255,255,.06) !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255,255,255,.12) !important;
        color: #e8eaf6 !important;
    }

    section[data-testid="stSidebar"] {
        background: rgba(10,12,24,.9);
        border-right: 1px solid rgba(255,255,255,.08);
    }

    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]


def get_secret_key() -> str:
    """Read the Groq key from Streamlit secrets or environment variables."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


def extract_pdf_text(file) -> str:
    reader = PdfReader(file)
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()


def stream_llm(client: Groq, model: str, system: str, user: str, temperature: float):
    """Yield text chunks from Groq so the UI can stream the answer."""
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=2048,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def run_task(key: str, system: str, user: str, client, model: str, temperature: float):
    """Run a task, stream output, and store the result in session state."""
    try:
        result = st.write_stream(stream_llm(client, model, system, user, temperature))
        st.session_state[key] = result
    except Exception as e:
        st.error(f"Something went wrong while calling Groq: {e}")


def need_resume() -> bool:
    if not st.session_state.get("resume_text"):
        st.warning("Please add your resume first (upload a PDF or paste the text above).")
        return False
    return True


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    api_key = get_secret_key()
    if api_key:
        st.success("Groq API key loaded", icon="🔐")
    else:
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Get a free key at console.groq.com",
        )

    model = st.selectbox("Model", MODELS, help="Bigger model = better quality, smaller = faster.")
    temperature = st.slider("Creativity", 0.0, 1.0, 0.4, 0.05)

    st.markdown("---")
    st.markdown(
        "**How to use**\n\n"
        "1. Add your resume\n"
        "2. (Optional) paste a job description\n"
        "3. Pick a tool in the tabs"
    )
    st.caption("Built with Streamlit + Groq ⚡")

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>📄 AI Resume Assistant</h1>
        <p>Analyze your resume, beat the ATS, rewrite weak bullets, and generate
        cover letters and interview questions — powered by Groq's lightning-fast LLMs.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not api_key:
    st.info("👈 Enter your Groq API key in the sidebar to get started.")
    st.stop()

client = Groq(api_key=api_key)

# ----------------------------------------------------------------------------
# Inputs: resume + job description
# ----------------------------------------------------------------------------
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("### 1️⃣ Your Resume")
    uploaded = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")
    pasted = st.text_area("...or paste your resume text", height=220, placeholder="Paste resume here")

    if uploaded is not None:
        try:
            st.session_state["resume_text"] = extract_pdf_text(uploaded)
            st.caption(f"✅ Extracted {len(st.session_state['resume_text'])} characters from PDF")
        except Exception as e:
            st.error(f"Could not read PDF: {e}")
    elif pasted.strip():
        st.session_state["resume_text"] = pasted.strip()
    else:
        st.session_state["resume_text"] = ""

with col2:
    st.markdown("### 2️⃣ Target Job (optional)")
    job_title = st.text_input("Job title", placeholder="e.g. Software Engineer Intern")
    job_desc = st.text_area("Job description", height=220, placeholder="Paste the job description here")

resume_text = st.session_state.get("resume_text", "")
job_context = ""
if job_title or job_desc:
    job_context = f"\n\nTARGET JOB TITLE: {job_title}\nJOB DESCRIPTION:\n{job_desc}"

st.markdown("---")

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["🔍 Resume Analysis", "✍️ Bullet Rewriter", "💌 Cover Letter", "🎤 Interview Prep"]
)

# --- Tab 1: Analysis --------------------------------------------------------
with tab1:
    st.markdown(
        '<span class="pill">ATS Score</span><span class="pill">Strengths</span>'
        '<span class="pill">Gaps</span><span class="pill">Keywords</span>',
        unsafe_allow_html=True,
    )
    if st.button("Analyze my resume", key="btn_analyze"):
        if need_resume():
            system = (
                "You are an expert recruiter and ATS specialist. Give honest, specific, "
                "actionable feedback. Use clean Markdown."
            )
            user = (
                "Analyze this resume. Output these sections:\n"
                "1. **ATS Score** (0-100) with a one-line justification\n"
                "2. **Strengths** (bullets)\n"
                "3. **Weaknesses / Gaps** (bullets)\n"
                "4. **Missing Keywords** (relevant to the target job if given)\n"
                "5. **Top 5 Fixes** (prioritized)\n\n"
                f"RESUME:\n{resume_text}{job_context}"
            )
            with st.container(border=True):
                run_task("analysis", system, user, client, model, temperature)

    if st.session_state.get("analysis"):
        st.download_button(
            "⬇️ Download analysis",
            st.session_state["analysis"],
            file_name="resume_analysis.md",
        )

# --- Tab 2: Bullet rewriter -------------------------------------------------
with tab2:
    st.caption("Paste weak bullet points and get strong, quantified, action-driven versions.")
    bullets = st.text_area(
        "Your bullet points (one per line)",
        height=160,
        placeholder="- Worked on a website for the company\n- Helped the team with testing",
    )
    style = st.radio(
        "Style", ["Impact-driven (STAR)", "Concise & punchy", "Technical"], horizontal=True
    )
    if st.button("Rewrite bullets", key="btn_bullets"):
        if not bullets.strip():
            st.warning("Please paste at least one bullet point.")
        else:
            system = "You are a professional resume writer. Never invent fake employers or degrees."
            user = (
                f"Rewrite each bullet in a '{style}' style. Start with strong action verbs, "
                "add measurable impact where it is reasonable (use placeholders like [X%] if the "
                "number is unknown), and keep each to 1-2 lines. Show the original and the improved "
                f"version.{job_context}\n\nBULLETS:\n{bullets}"
            )
            with st.container(border=True):
                run_task("bullets_out", system, user, client, model, temperature)

# --- Tab 3: Cover letter ----------------------------------------------------
with tab3:
    company = st.text_input("Company name", placeholder="e.g. Google")
    tone = st.select_slider("Tone", ["Formal", "Professional", "Friendly", "Enthusiastic"], value="Professional")
    if st.button("Generate cover letter", key="btn_cover"):
        if need_resume():
            system = "You are an expert career coach who writes tailored, authentic cover letters."
            user = (
                f"Write a {tone.lower()} cover letter (max 300 words) for {company or 'the company'}. "
                "Use only facts from the resume, connect them to the job, and avoid clichés.\n\n"
                f"RESUME:\n{resume_text}{job_context}"
            )
            with st.container(border=True):
                run_task("cover", system, user, client, model, temperature)

    if st.session_state.get("cover"):
        st.download_button(
            "⬇️ Download cover letter",
            st.session_state["cover"],
            file_name="cover_letter.txt",
        )

# --- Tab 4: Interview prep --------------------------------------------------
with tab4:
    q_count = st.slider("Number of questions", 5, 15, 8)
    if st.button("Generate interview questions", key="btn_interview"):
        if need_resume():
            system = "You are a senior interviewer preparing candidates. Be practical and specific."
            user = (
                f"Based on the resume{' and target job' if job_context else ''}, generate {q_count} "
                "likely interview questions (mix of technical, behavioral, and resume-specific). "
                "For each, give a short tip on how to answer well.\n\n"
                f"RESUME:\n{resume_text}{job_context}"
            )
            with st.container(border=True):
                run_task("interview", system, user, client, model, temperature)

    if st.session_state.get("interview"):
        st.download_button(
            "⬇️ Download questions",
            st.session_state["interview"],
            file_name="interview_prep.md",
        )
