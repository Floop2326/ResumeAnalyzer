import streamlit as st
import pdfplumber
import re
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from openai import OpenAI

st.set_page_config(page_title="Resume Matcher Pro v2", layout="wide")


def clean_text(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_text_from_pdf(uploaded_file):
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text() + "\n"
    return text


SKILL_MAP = {
    "python": ["python", "py"],
    "machine learning": ["machine learning", "ml"],
    "data analysis": ["data analysis", "analytics"],
    "javascript": ["javascript", "js"],
    "react": ["react"],
    "sql": ["sql"],
    "aws": ["aws", "amazon web services"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "communication": ["communication", "communicating"],
    "leadership": ["leadership", "leading"],
    "project management": ["project management", "pm"],
    "problem solving": ["problem solving", "problem-solving", "problemsolving"],
    "teamwork": ["teamwork", "team work", "collaboration"],
    "time management": ["time management", "time-management", "timemanagement"],
    "adaptability": ["adaptability", "adaptable", "flexibility", "flexible"],
    "creativity": ["creativity", "creative"],
    
}


def tfidf_similarity(resume, job):
    v = TfidfVectorizer()
    vectors = v.fit_transform([resume, job])
    return cosine_similarity(vectors[0:1], vectors[1:2])[0][0] * 100


model = SentenceTransformer('all-MiniLM-L6-v2')

def embedding_similarity(resume, job):
    emb = model.encode([resume, job])
    return cosine_similarity([emb[0]], [emb[1]])[0][0] * 100


def skills_match(resume, job):
    resume = clean_text(resume)
    job = clean_text(job)

    matched = set()
    missing = set()
    job_skills = set()

    for skill, variants in SKILL_MAP.items():
        if any(v in job for v in variants):
            job_skills.add(skill)
            if any(v in resume for v in variants):
                matched.add(skill)
            else:
                missing.add(skill)

    return matched, missing, job_skills

def sections(text):
    text = clean_text(text)
    section_keywords = {
        "education": ["education", "academic"],
        "skills": ["skills", "technologies"],
        "projects": ["projects"],
        "experience": ["experience", "work history"]
    }

    result = {}
    for section, keywords in section_keywords.items():
        result[section] = any(k in text for k in keywords)

    return result

def score(resume, job):
    sim = embedding_similarity(resume, job)
    match, missing, jobskills = skills_match(resume, job)
    sec = sections(resume)

    skill_score = (len(match) / len(jobskills) * 100) if jobskills else 0
    sec_score = sum(sec.values()) / len(sec) * 100

    final = 0.5*sim + 0.3*skill_score + 0.2*sec_score
    return final, sim, skill_score, sec_score, match, missing, sec

def ai_feedback(resume, job, missing):
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return "No API key set."

    client = OpenAI(api_key=key)

    prompt = f"""
Return STRICT JSON:

{{
 "strengths": [],
 "weaknesses": [],
 "improvements": [],
 "summary": ""
}}

Missing skills: {", ".join(missing)}

Resume:
{resume[:2000]}

Job:
{job[:1500]}
"""

    res = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return res.choices[0].message.content

# ---------------- UI ----------------
st.title("Resume Matcher Pro v2")

col1, col2 = st.columns(2)

with col1:
    file = st.file_uploader("Upload Resume", type=["pdf"])

with col2:
    job = st.text_area("Paste Job Description", height=200)

if st.button("Analyze Resume"):
    if file and job:
        with st.spinner("Analyzing..."):
            resume = extract_text_from_pdf(file)
            final, sim, skill, sec, match, missing, sec_map = score(resume, job)

        st.success("Analysis Complete!")

        st.progress(int(final))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final", f"{round(final,1)}%")
        c2.metric("Similarity", f"{round(sim,1)}%")
        c3.metric("Skills", f"{round(skill,1)}%")
        c4.metric("Sections", f"{round(sec,1)}%")

        st.subheader("Score Breakdown")
        st.bar_chart({"Score": [sim, skill, sec]})

        st.subheader("Matched Skills")
        st.write(", ".join(match) or "None")

        st.subheader("Missing Skills")
        st.write(", ".join(missing) or "None")

        st.subheader("Sections")
        st.write(sec_map)

        if st.button("Generate AI Feedback"):
            with st.spinner("Thinking..."):
                feedback = ai_feedback(resume, job, missing)
            st.subheader("AI Feedback")
            st.write(feedback)

    else:
        st.warning("Upload resume + paste job description")