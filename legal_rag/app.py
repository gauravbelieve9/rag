"""
Streamlit Legal RAG Application - Fully Integrated Pipeline
Modern UI with glass-morphism design, animated elements, and premium aesthetics.
Connects: config.py -> rag_research.py -> llm_research.py -> logger_config.py
"""

import streamlit as st
import os
import json
import time
import re
import html as _html
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

# -- Project imports --
from config import RAGConfig
from logger_config import setup_logging, MetricsTracker, AuditLogger

logger = setup_logging(RAGConfig.LOG_DIR, RAGConfig.LOG_LEVEL)

# -- Constants from config --
CONFIG = RAGConfig.get_config()
INDEX_PATH = CONFIG.get("INDEX_PATH", RAGConfig.INDEX_PATH)
EMBEDDING_MODEL_NAME = CONFIG.get("EMBEDDING_MODEL", RAGConfig.EMBEDDING_MODEL)
RERANKER_MODEL_NAME = CONFIG.get("RERANKER_MODEL", RAGConfig.RERANKER_MODEL)
INITIAL_K = CONFIG.get("INITIAL_RETRIEVE_K", RAGConfig.INITIAL_RETRIEVE_K)
FINAL_K = CONFIG.get("FINAL_RETRIEVE_K", RAGConfig.FINAL_RETRIEVE_K)
RERANKING_THRESHOLD = CONFIG.get("RERANKING_THRESHOLD", RAGConfig.RERANKING_THRESHOLD)

HF_LLM_MODEL = "google/flan-t5-base"


# ==============================================================================
# CUSTOM CSS - Modern Dark Glass UI
# ==============================================================================
def inject_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --primary: #6C63FF;
        --primary-light: #8B83FF;
        --primary-dark: #4A42D4;
        --accent: #00D9FF;
        --accent-warm: #FF6B6B;
        --success: #00E676;
        --warning: #FFB74D;
        --bg-dark: #0F0F23;
        --bg-card: rgba(255, 255, 255, 0.03);
        --bg-glass: rgba(255, 255, 255, 0.05);
        --border-glass: rgba(255, 255, 255, 0.08);
        --text-primary: #E8E8F0;
        --text-secondary: #9B9BB0;
        --text-muted: #6B6B80;
        --radius: 16px;
        --radius-sm: 10px;
        --shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }

    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #13132D 0%, #1A1A3E 100%) !important;
        border-right: 1px solid var(--border-glass) !important;
    }

    section[data-testid="stSidebar"] .stMarkdown p {
        color: var(--text-secondary) !important;
        font-size: 0.85rem;
    }

    .main-header {
        text-align: center;
        padding: 2rem 0 1rem 0;
        margin-bottom: 1.5rem;
    }

    .main-header h1 {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6C63FF 0%, #00D9FF 50%, #6C63FF 100%);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: gradient-shift 4s ease infinite;
        margin-bottom: 0.3rem;
        letter-spacing: -0.02em;
    }

    .main-header .subtitle {
        color: var(--text-secondary);
        font-size: 1rem;
        font-weight: 400;
        letter-spacing: 0.02em;
    }

    @keyframes gradient-shift {
        0% { background-position: 0% center; }
        50% { background-position: 100% center; }
        100% { background-position: 0% center; }
    }

    .glass-card {
        background: var(--bg-glass);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid var(--border-glass);
        border-radius: var(--radius);
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: var(--shadow);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }

    .glass-card:hover {
        border-color: rgba(108, 99, 255, 0.3);
        box-shadow: 0 8px 32px rgba(108, 99, 255, 0.1);
    }

    .charge-card {
        background: linear-gradient(135deg, rgba(108, 99, 255, 0.08) 0%, rgba(0, 217, 255, 0.05) 100%);
        border: 1px solid rgba(108, 99, 255, 0.2);
        border-radius: var(--radius-sm);
        padding: 1.2rem 1.5rem;
        margin-bottom: 0.8rem;
        position: relative;
        overflow: hidden;
    }

    .charge-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 4px;
        height: 100%;
        background: linear-gradient(180deg, var(--primary) 0%, var(--accent) 100%);
        border-radius: 4px 0 0 4px;
    }

    .charge-card .law-name {
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--primary-light);
        margin-bottom: 0.4rem;
    }

    .charge-card .law-desc {
        color: var(--text-primary);
        font-size: 0.9rem;
        line-height: 1.5;
        margin-bottom: 0.8rem;
    }

    .charge-badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin-right: 0.5rem;
        margin-bottom: 0.3rem;
    }

    .badge-bailable { background: rgba(0, 230, 118, 0.15); color: #00E676; border: 1px solid rgba(0, 230, 118, 0.3); }
    .badge-nonbailable { background: rgba(255, 107, 107, 0.15); color: #FF6B6B; border: 1px solid rgba(255, 107, 107, 0.3); }
    .badge-cognizable { background: rgba(255, 183, 77, 0.15); color: #FFB74D; border: 1px solid rgba(255, 183, 77, 0.3); }
    .badge-imprisonment { background: rgba(108, 99, 255, 0.15); color: #8B83FF; border: 1px solid rgba(108, 99, 255, 0.3); }
    .badge-penalty { background: rgba(0, 217, 255, 0.15); color: #00D9FF; border: 1px solid rgba(0, 217, 255, 0.3); }

    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
    }

    .metric-card {
        flex: 1;
        background: var(--bg-glass);
        border: 1px solid var(--border-glass);
        border-radius: var(--radius-sm);
        padding: 1rem 1.2rem;
        text-align: center;
    }

    .metric-card .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--accent);
        font-family: 'JetBrains Mono', monospace;
    }

    .metric-card .metric-label {
        font-size: 0.75rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-top: 0.2rem;
    }

    .context-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid var(--border-glass);
        border-radius: var(--radius-sm);
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        transition: all 0.2s ease;
    }

    .context-card:hover {
        background: rgba(108, 99, 255, 0.05);
        border-color: rgba(108, 99, 255, 0.2);
    }

    .context-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.6rem;
    }

    .context-source {
        font-weight: 600;
        color: var(--primary-light);
        font-size: 0.85rem;
    }

    .context-score {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: var(--accent);
        background: rgba(0, 217, 255, 0.1);
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
    }

    .context-text {
        color: var(--text-secondary);
        font-size: 0.85rem;
        line-height: 1.6;
        max-height: 120px;
        overflow: hidden;
    }

    .context-meta {
        display: flex;
        gap: 1rem;
        margin-top: 0.5rem;
        font-size: 0.73rem;
        color: var(--text-muted);
    }

    .note-box {
        background: linear-gradient(135deg, rgba(0, 217, 255, 0.08) 0%, rgba(108, 99, 255, 0.05) 100%);
        border: 1px solid rgba(0, 217, 255, 0.2);
        border-radius: var(--radius-sm);
        padding: 1rem 1.2rem;
        margin-top: 1rem;
        color: var(--text-primary);
        font-size: 0.9rem;
        line-height: 1.6;
    }

    .note-box::before {
        content: 'Note';
        display: block;
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--accent);
        margin-bottom: 0.4rem;
    }

    .parties-row {
        display: flex;
        gap: 1rem;
        margin-bottom: 1.2rem;
    }

    .party-card {
        flex: 1;
        padding: 0.8rem 1.2rem;
        border-radius: var(--radius-sm);
        border: 1px solid var(--border-glass);
    }

    .party-card.victim {
        background: rgba(0, 230, 118, 0.06);
        border-color: rgba(0, 230, 118, 0.2);
    }

    .party-card.culprit {
        background: rgba(255, 107, 107, 0.06);
        border-color: rgba(255, 107, 107, 0.2);
    }

    .party-label {
        font-size: 0.65rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-bottom: 0.2rem;
    }

    .party-card.victim .party-label { color: #00E676; }
    .party-card.culprit .party-label { color: #FF6B6B; }

    .party-value {
        font-size: 0.95rem;
        font-weight: 500;
        color: var(--text-primary);
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .status-pill.online {
        background: rgba(0, 230, 118, 0.1);
        color: #00E676;
        border: 1px solid rgba(0, 230, 118, 0.3);
    }

    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #00E676;
        animation: pulse-dot 2s ease-in-out infinite;
    }

    @keyframes pulse-dot {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.5; transform: scale(0.8); }
    }

    .sidebar-stat {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
    }

    .sidebar-stat .stat-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: var(--accent);
        font-family: 'JetBrains Mono', monospace;
    }

    .sidebar-stat .stat-label {
        font-size: 0.7rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .section-title {
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: var(--text-muted);
        margin-bottom: 0.8rem;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid var(--border-glass);
    }

    .stChatInput > div {
        border-radius: var(--radius) !important;
        border: 1px solid var(--border-glass) !important;
        background: var(--bg-glass) !important;
    }

    .streamlit-expanderHeader {
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }

    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(108, 99, 255, 0.3); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(108, 99, 255, 0.5); }

    [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        color: var(--accent) !important;
    }

    [data-testid="stMetricLabel"] {
        color: var(--text-muted) !important;
        text-transform: uppercase !important;
        font-size: 0.7rem !important;
        letter-spacing: 0.08em !important;
    }
    </style>
    """, unsafe_allow_html=True)


# ==============================================================================
# CACHED RESOURCE LOADERS
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_retriever():
    from rag_research import FAISSRetrieverResearch
    return FAISSRetrieverResearch()


@st.cache_resource(show_spinner=False)
def load_hf_llm():
    # Must set offline flags before any HuggingFace import on corporate networks
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline as hf_pipeline
    tokenizer = AutoTokenizer.from_pretrained(HF_LLM_MODEL, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(HF_LLM_MODEL, local_files_only=True)
    gen = hf_pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        do_sample=False,
    )
    return gen


@st.cache_resource(show_spinner=False)
def load_deepseek_client():
    api_key = os.getenv(CONFIG.get("LLM_API_KEY_ENV", RAGConfig.LLM_API_KEY_ENV))
    api_base = os.getenv(CONFIG.get("LLM_API_BASE_URL_ENV", RAGConfig.LLM_API_BASE_URL_ENV))
    if not api_key:
        return None
    from openai import OpenAI
    return OpenAI(
        api_key=api_key,
        base_url=api_base,
        timeout=CONFIG.get("LLM_TIMEOUT", RAGConfig.LLM_TIMEOUT),
    )


def deepseek_available() -> bool:
    api_key = os.getenv(CONFIG.get("LLM_API_KEY_ENV", RAGConfig.LLM_API_KEY_ENV))
    return bool(api_key)


# ==============================================================================
# RETRIEVAL & LLM
# ==============================================================================
def retrieve_contexts(query: str, retriever, k: int, use_diversity: bool = False):
    """Retrieve using hybrid (BM25+dense) when available, else dense or diversity."""
    if use_diversity:
        return retriever.retrieve_with_diversity(query, k=k)
    if hasattr(retriever, 'hybrid_retrieve'):
        return retriever.hybrid_retrieve(query, k=k)
    return retriever.retrieve(query, k=k)


def build_system_prompt() -> str:
    return CONFIG.get("SYSTEM_PROMPT", RAGConfig.SYSTEM_PROMPT)


def build_user_prompt(query: str, contexts: List[str]) -> str:
    return f"""
TASK:
Analyze the given complaint and provided contexts.
Use ONLY the contexts and valid legal sources. Never hallucinate.
Select ONLY relevant laws/sections based on the complaint domain.
If context is insufficient, state so explicitly.

INPUT COMPLAINT:
{query}

CONTEXTS:
{chr(10).join(contexts)}

OUTPUT FORMAT (valid JSON only):
{{
    "victim": "Identified victim, if any",
    "culprit": "Identified culprit, if any",
    "charges": [
        {{
            "law": "Act + Section/Article",
            "description": "Brief description of the offence/violation",
            "bailable": "Yes/No (omit if not criminal)",
            "cognizable": "Yes/No (omit if not criminal)",
            "max_imprisonment": "e.g., Up to 3 years (omit if N/A)",
            "penalty": "Fine details (omit if N/A)"
        }}
    ],
    "note": "Clarifications, limitations, or next steps"
}}

RULES:
- Use current Indian laws (BNS/BNSS/BSA/IT Act), not outdated (IPC/CrPC/IEA).
- Omit unclear or unsupported laws. No text outside JSON. Be brief and correct.
"""


def generate_with_deepseek(query: str, contexts: List[str], client) -> str:
    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(query, contexts)
    model_name = CONFIG.get("LLM_MODEL", RAGConfig.LLM_MODEL)
    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=CONFIG.get("LLM_TEMPERATURE", RAGConfig.LLM_TEMPERATURE),
        top_p=CONFIG.get("LLM_TOP_P", RAGConfig.LLM_TOP_P),
        max_tokens=CONFIG.get("LLM_MAX_TOKENS", RAGConfig.LLM_MAX_TOKENS),
    )
    return completion.choices[0].message.content


def generate_with_hf(query: str, contexts: List[str], hf_pipe) -> str:
    ctx_block = "\n\n".join(contexts[:3])
    prompt = (
        "You are a legal assistant specializing in Indian law. "
        "Answer using ONLY the provided legal contexts. "
        "Cite the relevant Act, Section, or Article. "
        "If context is insufficient, say so.\n\n"
        f"Contexts:\n{ctx_block}\n\n"
        f"Question: {query}\n\nAnswer:"
    )
    result = hf_pipe(prompt, max_new_tokens=512)
    return result[0]["generated_text"]


def parse_json_response(text: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    patterns = [r'```json\s*(.*?)\s*```', r'```\s*(.*?)\s*```', r'\{.*\}']
    for pat in patterns:
        matches = re.findall(pat, text, re.DOTALL)
        for m in matches:
            try:
                return json.loads(m)
            except json.JSONDecodeError:
                continue
    try:
        cleaned = re.sub(r',(\s*[}\]])', r'\1', text)
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def save_feedback(query: str, response: str, rating: str) -> None:
    """Persist user feedback to feedback_logs/feedback.jsonl."""
    feedback_dir = Path(RAGConfig.LOG_DIR).parent / "feedback_logs"
    feedback_dir.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "query": query[:1000],
        "response": response[:500],
        "rating": rating,
    }
    try:
        with open(feedback_dir / "feedback.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError as exc:
        logger.warning(f"Could not write feedback: {exc}")


def load_feedback_count() -> int:
    """Return total number of feedback entries saved."""
    feedback_file = Path(RAGConfig.LOG_DIR).parent / "feedback_logs" / "feedback.jsonl"
    if not feedback_file.exists():
        return 0
    try:
        return sum(1 for _ in feedback_file.open(encoding="utf-8"))
    except OSError:
        return 0


# ==============================================================================
# DISPLAY COMPONENTS
# ==============================================================================
def render_structured_response(response_data: Dict[str, Any]):
    """Render the structured legal analysis with modern cards."""
    # Escape all LLM-generated text before embedding in HTML to prevent XSS
    victim_raw = response_data.get("victim")
    culprit_raw = response_data.get("culprit")
    victim = _html.escape(str(victim_raw)) if victim_raw else ""
    culprit = _html.escape(str(culprit_raw)) if culprit_raw else ""
    if victim or culprit:
        parties_html = '<div class="parties-row">'
        if victim:
            parties_html += f'''<div class="party-card victim">
                <div class="party-label">Victim</div>
                <div class="party-value">{victim}</div>
            </div>'''
        if culprit:
            parties_html += f'''<div class="party-card culprit">
                <div class="party-label">Accused / Culprit</div>
                <div class="party-value">{culprit}</div>
            </div>'''
        parties_html += '</div>'
        st.markdown(parties_html, unsafe_allow_html=True)

    charges = response_data.get("charges", [])
    if charges:
        st.markdown('<div class="section-title">Applicable Charges</div>', unsafe_allow_html=True)
        for charge in charges:
            badges = ""
            bailable_val = str(charge.get("bailable") or "").lower()
            cognizable_val = str(charge.get("cognizable") or "").lower()
            if bailable_val:
                badge_cls = "badge-bailable" if bailable_val == "yes" else "badge-nonbailable"
                label = "Bailable" if bailable_val == "yes" else "Non-Bailable"
                badges += f'<span class="charge-badge {badge_cls}">{label}</span>'
            if cognizable_val:
                label = "Cognizable" if cognizable_val == "yes" else "Non-Cognizable"
                badges += f'<span class="charge-badge badge-cognizable">{label}</span>'
            if charge.get("max_imprisonment"):
                badges += f'<span class="charge-badge badge-imprisonment">{_html.escape(str(charge["max_imprisonment"]))}</span>'
            if charge.get("penalty"):
                badges += f'<span class="charge-badge badge-penalty">{_html.escape(str(charge["penalty"]))}</span>'

            law_name = _html.escape(str(charge.get("law") or "N/A"))
            law_desc = _html.escape(str(charge.get("description") or "N/A"))
            st.markdown(f'''
            <div class="charge-card">
                <div class="law-name">{law_name}</div>
                <div class="law-desc">{law_desc}</div>
                <div>{badges}</div>
            </div>
            ''', unsafe_allow_html=True)

    if response_data.get("note"):
        note_text = _html.escape(str(response_data["note"]))
        st.markdown(f'<div class="note-box">{note_text}</div>', unsafe_allow_html=True)


def render_metrics(total_time: float, retrieval_time: float, llm_time: float, n_contexts: int):
    st.markdown(f'''
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-value">{total_time:.2f}s</div>
            <div class="metric-label">Total Time</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{retrieval_time:.2f}s</div>
            <div class="metric-label">Retrieval</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{llm_time:.2f}s</div>
            <div class="metric-label">LLM Generation</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{n_contexts}</div>
            <div class="metric-label">Contexts Used</div>
        </div>
    </div>
    ''', unsafe_allow_html=True)


def render_contexts(results: List[Dict[str, Any]]):
    st.markdown('<div class="section-title">Retrieved Legal Contexts</div>', unsafe_allow_html=True)
    for i, r in enumerate(results, 1):
        meta = r["metadata"]
        scores = r.get("scores", {})
        rerank_score = scores.get("reranking", r.get("reranking_score", 0))
        retrieval_score = scores.get("retrieval", r.get("retrieval_score", 0))
        # Escape index-derived text to prevent XSS via malformed PDF content
        content_preview = _html.escape(
            r["content"][:300] + ("..." if len(r["content"]) > 300 else "")
        )
        source_file = _html.escape(str(meta.get('source_file', 'Unknown')))
        act_name = _html.escape(str(meta.get('act_name', 'N/A')))
        page = meta.get('page_number', '?')
        section = _html.escape(str(meta.get('section_number', '')))

        with st.expander(f"#{i}  {meta.get('source_file', 'Unknown')} - Page {page} | Score: {rerank_score:.3f}"):
            st.markdown(f'''
            <div class="context-card">
                <div class="context-header">
                    <span class="context-source">{act_name}{f" - {section}" if section else ""}</span>
                    <span class="context-score">{rerank_score:.4f}</span>
                </div>
                <div class="context-text">{content_preview}</div>
                <div class="context-meta">
                    <span>Page {page}</span>
                    <span>Dense: {retrieval_score:.4f}</span>
                    <span>Rerank: {rerank_score:.4f}</span>
                </div>
            </div>
            ''', unsafe_allow_html=True)


# ==============================================================================
# MAIN APP
# ==============================================================================
def main():
    st.set_page_config(
        page_title="Legal RAG Assistant",
        page_icon="\u2696\uFE0F",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()

    # -- Sidebar --
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 1rem 0 0.5rem 0;">
            <div style="font-size: 2rem;">&#9878;</div>
            <div style="font-size: 1.1rem; font-weight: 700;
                        background: linear-gradient(135deg, #6C63FF, #00D9FF);
                        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                        background-clip: text;">Legal RAG</div>
            <div style="font-size: 0.7rem; color: #6B6B80; margin-top: 0.2rem;">Intelligent Legal Analysis</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        has_api = deepseek_available()
        llm_options = []
        if has_api:
            llm_options.append(f"DeepSeek API ({CONFIG.get('LLM_MODEL', RAGConfig.LLM_MODEL)})")
        llm_options.append(f"Local HF ({HF_LLM_MODEL})")

        selected_llm = st.selectbox("LLM Backend", llm_options, label_visibility="collapsed")
        use_deepseek = "DeepSeek" in selected_llm

        st.markdown("---")

        st.markdown('<div class="section-title">Retrieval Settings</div>', unsafe_allow_html=True)
        top_k = st.slider("Top K Results", 3, 20, FINAL_K, label_visibility="collapsed")
        use_diversity = st.toggle("Diversity Filter", value=True,
                                  help="Avoid redundant results from same Act")
        show_contexts = st.toggle("Show Contexts", value=True)
        show_raw_json = st.toggle("Show Raw JSON", value=False)

        st.markdown("---")

        retriever = load_retriever()
        doc_count = len(set(m.get('source_file', '') for m in retriever.metadatas)) if hasattr(retriever, 'metadatas') else 0
        st.markdown(f'''
        <div class="sidebar-stat">
            <div class="stat-value">{retriever.index.ntotal:,}</div>
            <div class="stat-label">Indexed Vectors</div>
        </div>
        ''', unsafe_allow_html=True)

        st.markdown(f'''
        <div class="sidebar-stat">
            <div class="stat-value">{doc_count}</div>
            <div class="stat-label">Legal Documents</div>
        </div>
        ''', unsafe_allow_html=True)

        feedback_count = load_feedback_count()
        st.markdown(f'''
        <div class="sidebar-stat">
            <div class="stat-value">{feedback_count}</div>
            <div class="stat-label">Feedback Entries</div>
        </div>
        ''', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-title">Pipeline</div>', unsafe_allow_html=True)
        st.caption(f"Embeddings: {EMBEDDING_MODEL_NAME.split('/')[-1]}")
        st.caption(f"Reranker: {RERANKER_MODEL_NAME.split('/')[-1]}")
        st.caption(f"LLM: {selected_llm.split('(')[-1].rstrip(')')}")
        st.caption(f"Chunks: {CONFIG.get('CHUNK_SIZE', 700)} tokens / {CONFIG.get('CHUNK_OVERLAP', 85)} overlap")

    # -- Main Content --
    st.markdown('''
    <div class="main-header">
        <h1>Legal RAG Assistant</h1>
        <div class="subtitle">AI-powered Indian Legal Document Analysis</div>
    </div>
    ''', unsafe_allow_html=True)

    st.markdown('''
    <div style="text-align: center; margin-bottom: 2rem;">
        <span class="status-pill online">
            <span class="status-dot"></span>
            System Ready
        </span>
    </div>
    ''', unsafe_allow_html=True)

    # -- Load LLM --
    client = None
    hf_pipe = None
    if use_deepseek:
        client = load_deepseek_client()
        if client is None:
            st.error("DeepSeek API key not configured. Set the OPENAI_API_KEY environment variable.")
            st.stop()
    else:
        try:
            hf_pipe = load_hf_llm()
        except Exception as e:
            st.error(f"Failed to load HuggingFace model: {str(e)}")
            logger.error(f"HF model load failed: {str(e)}", exc_info=True)
            st.stop()

    # -- Chat History --
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("structured"):
                render_structured_response(msg["structured"])
            else:
                st.markdown(msg["content"])

    # -- User Input --
    query = st.chat_input("Describe your legal complaint or question...")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            pipeline_start = time.time()

            with st.status("Searching legal knowledge base (hybrid retrieval)...", expanded=False) as status:
                t0 = time.time()
                results = retrieve_contexts(query, retriever, k=top_k, use_diversity=use_diversity)
                retrieval_time = time.time() - t0
                search_mode = "BM25 + dense + rerank" if hasattr(retriever, 'bm25') and retriever.bm25 else "dense + rerank"
                status.update(label=f"Retrieved {len(results)} contexts via {search_mode} ({retrieval_time:.2f}s)", state="complete")

            if not results:
                st.error("No relevant documents found. Try rephrasing your query.")
                st.session_state.messages.append({"role": "assistant", "content": "No relevant documents found."})
                st.stop()

            formatted_contexts = []
            for r in results:
                meta = r["metadata"]
                source = f"[{meta.get('act_name', 'Unknown')}"
                if meta.get("section_number"):
                    source += f" - {meta['section_number']}"
                source += f" - Page {meta.get('page_number', '?')}]"
                formatted_contexts.append(f"{source}\n{r['content']}")

            with st.status("Generating legal analysis...", expanded=False) as status:
                t1 = time.time()
                try:
                    if use_deepseek:
                        raw_response = generate_with_deepseek(query, formatted_contexts, client)
                    else:
                        raw_response = generate_with_hf(query, formatted_contexts, hf_pipe)
                    llm_time = time.time() - t1
                    status.update(label=f"Analysis complete ({llm_time:.2f}s)", state="complete")
                except Exception as e:
                    llm_time = time.time() - t1
                    status.update(label="Generation failed", state="error")
                    st.error(f"LLM error: {str(e)}")
                    logger.error(f"LLM generation failed: {str(e)}", exc_info=True)
                    st.stop()

            # --- Evaluation Agent (structural gate, inline) ---
            with st.status("Evaluation Agent: reviewing response quality...", expanded=False) as eval_status:
                eval_parsed = None
                try:
                    eval_parsed = json.loads(raw_response)
                except Exception:
                    pass
                eval_pass = (
                    eval_parsed is not None
                    and isinstance(eval_parsed.get("charges"), list)
                    and len(eval_parsed["charges"]) > 0
                    and "error" not in eval_parsed
                )
                eval_label = "Evaluation Agent: PASS" if eval_pass else "Evaluation Agent: FAIL (structural)"
                eval_status.update(label=eval_label, state="complete" if eval_pass else "error")

            total_time = time.time() - pipeline_start

            parsed = parse_json_response(raw_response)

            if parsed:
                render_structured_response(parsed)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": raw_response,
                    "structured": parsed,
                    "raw": raw_response,
                })
            else:
                st.markdown(raw_response)
                st.session_state.messages.append({"role": "assistant", "content": raw_response})

            if show_raw_json and raw_response:
                with st.expander("Raw LLM Response"):
                    st.code(raw_response, language="json")

            render_metrics(total_time, retrieval_time, llm_time, len(results))

            # --- User feedback buttons ---
            st.markdown("---")
            fb_key = f"fb_{len(st.session_state.messages)}"
            fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 8])
            with fb_col1:
                if st.button("👍 Helpful", key=f"up_{fb_key}"):
                    save_feedback(query, raw_response, "positive")
                    st.session_state[f"rated_{fb_key}"] = "positive"
            with fb_col2:
                if st.button("👎 Not helpful", key=f"down_{fb_key}"):
                    save_feedback(query, raw_response, "negative")
                    st.session_state[f"rated_{fb_key}"] = "negative"
            if st.session_state.get(f"rated_{fb_key}"):
                st.caption("Thanks for your feedback!")

            if show_contexts:
                render_contexts(results)

            logger.info("Query processed", extra={"extra_fields": {
                "query_length": len(query),
                "total_time": total_time,
                "retrieval_time": retrieval_time,
                "llm_time": llm_time,
                "contexts_used": len(results),
                "llm_backend": selected_llm,
            }})


if __name__ == "__main__":
    main()
