"""
Enterprise Policy Copilot — ClimateSphere Atmospheric Midnight Navy Interface.

A sleek, modern, atmospheric AI interface matching the ClimateSphere visual design:
- Deep midnight navy background (#070B14) with subtle radial atmospheric gradient.
- Dark navy sidebar (#060911) with thin blue borders (#131E33).
- Slightly lighter navy chat composer (#0E1729) with glowing cyan/blue focus ring (#38BDF8).
- Zero red outlines or borders on focus anywhere in the application.
- Glowing blue/cyan enterprise logo badge (🏛️).
- White headings (#F8FAFC) and soft blue-grey body text (#94A3B8, #CBD5E1).
- ClimateSphere-style Chat History sidebar:
  - 'Chat History' heading
  - '➕ Start New Chat' button
  - 'Search conversations' input field
  - One scrollable list of real user conversation titles (NO date groupings, NO fake/sample
    pre-populated history, NO empty 'New Conversation' entries).
  - Selected conversation highlight with subtle cyan/blue indicator (#0E2038 / #38BDF8).
  - Per-conversation delete action.
  - Collapsible Policy Folders (HR, IT, Finance) and synthetic demo notice.
- ClimateSphere-style Integrated Message Composer:
  - ONE single rounded navy input container (.st-key-composer_container) with a thin blue border.
  - Left side, inside composer: Clean thin-stroke outline paperclip attachment icon (:material/attach_file:).
  - Middle: Input field with placeholder: 'Ask a policy question or attach policy files...'.
  - Right side, inside composer: Clean thin-stroke outline microphone icon (:material/mic:) and Send arrow button (➤).
  All controls reside inside the exact same rounded border box.
- Compact Paperclip Dropdown Menu directly from the paperclip:
  - Add images (opens image file picker)
  - Add files (opens document file picker)
  - Add link (opens compact URL input with 'Paste a webpage URL...')
  - Zero red focus outlines, zero large modal panels, compact dark navy dropdown.
- Completely removed Tools buttons, menus, and icons.
- Grounded citations, formal audit footnotes, and safe guardrail refusals directing to the HR Help Desk.
- 100% offline local CPU execution on approved synthetic sample enterprise policies.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

# Ensure repository root is on sys.path
repo_root = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.generation.llm_client import MockLLMClient
from src.generation.prompt_builder import STANDARD_REFUSAL_MESSAGE
from src.pipeline import EnterprisePolicyCopilot


# ---------------- DETERMINISTIC EMBEDDINGS (OFFLINE) ----------------
class DemoEmbeddingModel:
    """Fast deterministic token-hash embedding model for local offline demo."""

    def __init__(self, dimension: int = 64):
        self.dim = dimension

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, sentences: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(sentences, str):
            sentences = [sentences]
        embeddings = []
        for s in sentences:
            vec = np.zeros(self.dim, dtype=np.float32)
            tokens = re.findall(r"\b[a-z0-9]+\b", s.lower())
            for t in tokens:
                token_hash = int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16)
                vec[token_hash % self.dim] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec)
        return np.array(embeddings, dtype=np.float32)


# ---------------- CACHED PIPELINE INITIALIZATION ----------------
@st.cache_resource(show_spinner="Initializing Enterprise Policy Copilot & Ingesting Policy Corpus...")
def initialize_copilot() -> EnterprisePolicyCopilot:
    """Initialize copilot facade, ingest synthetic documents, and build hybrid index."""
    embedding_model = DemoEmbeddingModel(dimension=64)
    register_path = repo_root / "data" / "sample" / "synthetic_document_register.json"
    fixtures_dir = repo_root / "data" / "sample" / "fixtures"

    copilot = EnterprisePolicyCopilot(
        register=register_path,
        embedding_model=embedding_model,
        as_of_date="2025-06-01",
    )

    copilot.load_and_index_documents(
        documents_dir=fixtures_dir,
        recursive=True,
        filter_active_versions=True,
    )
    return copilot


# ---------------- PAGE CONFIG & CLIMATESPHERE THEME ----------------
st.set_page_config(
    page_title="Enterprise Policy Copilot",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ClimateSphere Deep Midnight Navy Atmospheric Theme
st.markdown(
    """
    <style>
    /* ============================================================== */
    /* CHAT SMOOTH SCROLLING                                          */
    /* ============================================================== */
    html, body, [data-testid="stAppViewContainer"], section.main {
        scroll-behavior: smooth !important;
    }

    /* ============================================================== */
    /* GLOBAL RESETS: COMPLETELY ELIMINATE RED OUTLINES ACROSS APP    */
    /* ============================================================== */
    *,
    *:focus,
    *:focus-visible,
    *:focus-within {
        outline: none !important;
        outline-color: transparent !important;
        outline-width: 0 !important;
    }

    input,
    textarea,
    select,
    button,
    div[data-baseweb="input"],
    div[data-baseweb="base-input"],
    [data-testid="stTextInput"],
    [data-testid="stTextInputRootElement"],
    [data-baseweb="input"]:focus,
    [data-baseweb="input"]:focus-within,
    [data-baseweb="base-input"]:focus,
    [data-baseweb="base-input"]:focus-within {
        outline: none !important;
        outline-color: transparent !important;
        outline-style: none !important;
        border-color: #1A2844 !important;
        box-shadow: none !important;
        -webkit-box-shadow: none !important;
    }

    /* Subtle cyan focus style for inputs outside composer */
    [data-baseweb="input"]:focus-within {
        border-color: #38BDF8 !important;
        box-shadow: 0 0 0 1px #38BDF8 !important;
        outline: none !important;
    }

    /* Global Application Background: Midnight Navy with Atmospheric Glow */
    .stApp {
        background: radial-gradient(circle at 50% -10%, #11203A 0%, #070B14 75%) !important;
        background-color: #070B14 !important;
        color: #F8FAFC !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    /* Dark Navy Sidebar (#060911) with Thin Blue Border */
    [data-testid="stSidebar"] {
        background-color: #060911 !important;
        color: #E2E8F0 !important;
        border-right: 1px solid #131E33 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #162540 !important;
        margin: 0.75rem 0 !important;
    }
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown span {
        color: #94A3B8 !important;
    }
    [data-testid="stSidebar"] .stExpander {
        border: 1px solid #162540 !important;
        background-color: #0B1220 !important;
        border-radius: 8px !important;
        margin-bottom: 0.4rem !important;
    }

    /* Start New Chat Button (ClimateSphere style with Cyan Hover) */
    [data-testid="stSidebar"] button[key="new_chat_btn"] {
        background: #0E1729 !important;
        border: 1px solid #1E2D4A !important;
        color: #F8FAFC !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        border-radius: 8px !important;
        padding: 0.5rem 0.85rem !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.3) !important;
        transition: all 0.15s ease !important;
    }
    [data-testid="stSidebar"] button[key="new_chat_btn"]:hover {
        background: #14233C !important;
        border-color: #38BDF8 !important;
        color: #38BDF8 !important;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.2) !important;
    }

    /* Search Conversations Input in Sidebar */
    [data-testid="stSidebar"] input {
        background-color: #0B1220 !important;
        color: #F8FAFC !important;
        border: 1px solid #1A2844 !important;
        border-radius: 8px !important;
        font-size: 0.82rem !important;
        padding: 0.45rem 0.75rem !important;
    }
    [data-testid="stSidebar"] input::placeholder {
        color: #64748B !important;
    }
    [data-testid="stSidebar"] input:focus {
        border-color: #38BDF8 !important;
        box-shadow: 0 0 0 1px #38BDF8 !important;
    }

    /* Compact Text-Style Conversation History Items */
    [data-testid="stSidebar"] button[kind="secondary"] {
        background-color: transparent !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
        text-align: left !important;
        justify-content: flex-start !important;
        color: #94A3B8 !important;
        font-size: 0.82rem !important;
        font-weight: 400 !important;
        padding: 0.35rem 0.5rem !important;
        margin: 0 !important;
        border-radius: 6px !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        white-space: nowrap !important;
        min-height: 32px !important;
        height: auto !important;
    }
    [data-testid="stSidebar"] button[kind="secondary"]:hover {
        background-color: #0D1629 !important;
        color: #F8FAFC !important;
        border-color: #1A2844 !important;
    }

    /* Selected Conversation Highlight (Atmospheric Cyan Accent) */
    [data-testid="stSidebar"] button[kind="primary"] {
        background-color: #0E2038 !important;
        border: 1px solid #0284C7 !important;
        text-align: left !important;
        justify-content: flex-start !important;
        color: #38BDF8 !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        padding: 0.35rem 0.5rem !important;
        margin: 0 !important;
        border-radius: 6px !important;
        box-shadow: 0 0 8px rgba(2, 132, 199, 0.25) !important;
        min-height: 32px !important;
        height: auto !important;
    }

    /* Small Delete Chat Button */
    [data-testid="stSidebar"] button[key^="del_btn_"] {
        background-color: transparent !important;
        border: none !important;
        color: #64748B !important;
        font-size: 0.8rem !important;
        padding: 0.2rem 0.3rem !important;
        min-height: 30px !important;
        height: auto !important;
    }
    [data-testid="stSidebar"] button[key^="del_btn_"]:hover {
        color: #F87171 !important;
        background-color: #1B1322 !important;
    }

    /* Main Welcome Section (Minimalist, Zero Sample Questions) */
    .main-welcome-container {
        text-align: center;
        max-width: 760px;
        margin: 4.5rem auto 2.5rem auto;
        padding: 0 1rem;
    }
    .main-brand-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: #0B192E;
        border: 1px solid #0F496B;
        color: #38BDF8;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        border-radius: 20px;
        padding: 0.3rem 0.85rem;
        margin-bottom: 1rem;
        box-shadow: 0 0 12px rgba(56, 189, 248, 0.15);
    }
    .main-welcome-title {
        font-size: 2.35rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.6px;
        margin-bottom: 0.75rem;
        line-height: 1.25;
    }
    .main-welcome-subtitle {
        font-size: 1.05rem;
        color: #94A3B8;
        line-height: 1.6;
        margin-bottom: 1.6rem;
    }
    .disclaimer-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: #0A1324;
        border: 1px solid #162540;
        color: #94A3B8;
        font-size: 0.78rem;
        font-weight: 500;
        border-radius: 6px;
        padding: 0.4rem 0.8rem;
        margin-bottom: 1rem;
    }

    /* ============================================================== */
    /* CLIMATESPHERE COMPOSER: ALL ICONS INSIDE ONE ROUNDED CONTAINER */
    /* ============================================================== */
    .st-key-composer_container {
        background-color: #0E1729 !important;
        border: 1.5px solid #1E2D4A !important;
        border-radius: 28px !important;
        padding: 3px 8px !important;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3) !important;
        transition: all 0.2s ease !important;
        position: sticky !important;
        bottom: 1rem !important;
        z-index: 99 !important;
        max-width: 860px !important;
        margin: 1.2rem auto 0.5rem auto !important;
    }
    .st-key-composer_container:focus-within {
        border-color: #38BDF8 !important;
        box-shadow: 0 0 16px rgba(56, 189, 248, 0.25) !important;
        outline: none !important;
    }

    /* Remove extra margin/padding on columns inside composer */
    .st-key-composer_container [data-testid="column"] {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        padding: 0 2px !important;
    }

    /* Remove separate rectangular outline around the text field inside composer */
    .st-key-composer_container [data-testid="stTextInput"],
    .st-key-composer_container [data-testid="stTextInputRootElement"],
    .st-key-composer_container [data-baseweb="input"],
    .st-key-composer_container [data-baseweb="base-input"],
    .st-key-composer_container div[data-baseweb="input"],
    .st-key-composer_container div[data-baseweb="input"]:focus-within,
    .st-key-composer_container div[data-baseweb="input"]:focus,
    .st-key-composer_container div[data-baseweb="base-input"]:focus-within,
    .st-key-composer_container div[data-baseweb="base-input"]:focus,
    .st-key-composer_container input,
    .st-key-composer_container input:focus,
    .st-key-composer_container input:focus-visible,
    .st-key-composer_container input:active {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        border-color: transparent !important;
        outline: none !important;
        outline-style: none !important;
        outline-width: 0 !important;
        box-shadow: none !important;
        -webkit-box-shadow: none !important;
    }

    /* Middle Text Input styling inside composer */
    .st-key-composer_container input {
        font-size: 0.95rem !important;
        color: #F8FAFC !important;
        padding: 0.45rem 0.3rem !important;
    }
    .st-key-composer_container input::placeholder {
        color: #64748B !important;
    }

    /* Left Paperclip Attachment Button (ClimateSphere outline style) */
    .st-key-composer_container [data-testid="stPopover"] button {
        background-color: transparent !important;
        border: none !important;
        border-radius: 8px !important;
        color: #94A3B8 !important;
        width: 36px !important;
        height: 36px !important;
        min-height: 36px !important;
        max-height: 36px !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        box-shadow: none !important;
        padding: 0 !important;
        margin: 0 !important;
        transition: all 0.15s ease !important;
        cursor: pointer !important;
    }
    .st-key-composer_container [data-testid="stPopover"] button:hover {
        background-color: #15243E !important;
        color: #38BDF8 !important;
    }
    /* Hide the default down caret / chevron on the attachment popover button */
    .st-key-composer_container [data-testid="stPopover"] button [data-testid="stIconChevron"],
    .st-key-composer_container [data-testid="stPopover"] button svg[data-testid="stIconChevron"],
    .st-key-composer_container [data-testid="stPopover"] button svg:not([data-testid="stIconMaterial"]),
    .st-key-composer_container [data-testid="stPopover"] button span:has(svg:not([data-testid="stIconMaterial"])) {
        display: none !important;
    }

    /* Right Microphone Button (ClimateSphere outline style) */
    .st-key-composer_container button[key="mic_btn"],
    .st-key-composer_container .st-key-mic_btn button {
        background-color: transparent !important;
        border: none !important;
        color: #94A3B8 !important;
        width: 36px !important;
        height: 36px !important;
        min-height: 36px !important;
        max-height: 36px !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        box-shadow: none !important;
        padding: 0 !important;
        margin: 0 !important;
        border-radius: 8px !important;
        transition: all 0.15s ease !important;
        cursor: pointer !important;
    }
    .st-key-composer_container button[key="mic_btn"]:hover,
    .st-key-composer_container .st-key-mic_btn button:hover {
        background-color: #15243E !important;
        color: #38BDF8 !important;
    }

    /* Consistent Icon Size, Stroke Weight, and Alignment (ClimateSphere style) */
    .st-key-composer_container [data-testid="stPopover"] button [data-testid="stIconMaterial"],
    .st-key-composer_container .st-key-mic_btn button [data-testid="stIconMaterial"],
    .st-key-composer_container button[key="mic_btn"] [data-testid="stIconMaterial"],
    .st-key-composer_container [data-testid="stPopover"] button .material-symbols-rounded,
    .st-key-composer_container .st-key-mic_btn button .material-symbols-rounded,
    .st-key-composer_container button[key="mic_btn"] .material-symbols-rounded {
        font-size: 20px !important;
        font-variation-settings: 'FILL' 0, 'wght' 300, 'GRAD' 0, 'opsz' 20 !important;
        color: #94A3B8 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        line-height: 1 !important;
        transition: color 0.15s ease !important;
    }
    .st-key-composer_container [data-testid="stPopover"] button:hover [data-testid="stIconMaterial"],
    .st-key-composer_container .st-key-mic_btn button:hover [data-testid="stIconMaterial"],
    .st-key-composer_container button[key="mic_btn"]:hover [data-testid="stIconMaterial"],
    .st-key-composer_container [data-testid="stPopover"] button:hover .material-symbols-rounded,
    .st-key-composer_container .st-key-mic_btn button:hover .material-symbols-rounded,
    .st-key-composer_container button[key="mic_btn"]:hover .material-symbols-rounded {
        color: #38BDF8 !important;
    }

    /* Right Send Arrow Button (➤) inside composer */
    .st-key-composer_container button[key="send_btn"],
    .st-key-composer_container .st-key-send_btn button {
        background: #0284C7 !important;
        border: none !important;
        color: #FFFFFF !important;
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        width: 36px !important;
        height: 36px !important;
        min-height: 36px !important;
        max-height: 36px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        border-radius: 50% !important;
        padding: 0 !important;
        box-shadow: 0 0 10px rgba(2, 132, 199, 0.4) !important;
        transition: all 0.15s ease !important;
    }
    .st-key-composer_container button[key="send_btn"]:hover,
    .st-key-composer_container .st-key-send_btn button:hover {
        background: #0EA5E9 !important;
        box-shadow: 0 0 14px rgba(14, 165, 233, 0.6) !important;
    }

    /* ============================================================== */
    /* COMPACT ATTACHMENT DROPDOWN MENU (CLIMATESPHERE STYLE)         */
    /* ============================================================== */
    [data-testid="stPopoverBody"] {
        background-color: #0B1220 !important;
        border: 1px solid #1E2D4A !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5) !important;
        color: #F8FAFC !important;
        border-radius: 10px !important;
        width: 195px !important;
        min-width: 180px !important;
        max-width: 210px !important;
        padding: 6px !important;
    }

    /* Dropdown Option Buttons */
    [data-testid="stPopoverBody"] button {
        background-color: transparent !important;
        border: none !important;
        color: #CBD5E1 !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 0.45rem 0.65rem !important;
        margin: 2px 0 !important;
        border-radius: 6px !important;
        box-shadow: none !important;
        min-height: 32px !important;
        height: auto !important;
        transition: all 0.12s ease !important;
        width: 100% !important;
    }
    [data-testid="stPopoverBody"] button:hover {
        background-color: #14233C !important;
        color: #38BDF8 !important;
    }

    /* Attachment Chip Styling */
    .attachment-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: #0C1E34;
        border: 1px solid #134E5E;
        border-radius: 14px;
        padding: 0.2rem 0.65rem;
        font-size: 0.78rem;
        color: #2DD4BF;
        font-weight: 500;
        margin-right: 6px;
        margin-bottom: 6px;
    }

    /* Answer & Citation Cards (Atmospheric Dark Navy) */
    .answer-card {
        background-color: #0C1424;
        border: 1px solid #162540;
        border-left: 4px solid #2DD4BF;
        border-radius: 10px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
        margin-bottom: 0.8rem;
    }
    .badge-verified {
        background-color: #08262C;
        color: #2DD4BF;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 0.2rem 0.55rem;
        border-radius: 8px;
        border: 1px solid #0F766E;
    }
    .refusal-card {
        background-color: #0E1626;
        border: 1px solid #1A2844;
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 0.8rem;
    }
    .badge-refusal {
        background-color: #142138;
        color: #38BDF8;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 0.2rem 0.55rem;
        border-radius: 8px;
        border: 1px solid #1E3A5F;
    }
    .citation-box {
        background-color: #080E1A;
        border: 1px solid #142036;
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 0.45rem;
    }
    .tag-pill {
        display: inline-block;
        background-color: #111C33;
        color: #94A3B8;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        margin-right: 0.4rem;
    }
    .tag-pill-teal {
        display: inline-block;
        background-color: #092632;
        color: #2DD4BF;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        margin-right: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    """Initialize local multi-session chat history and state with zero fake entries."""
    if "sessions" not in st.session_state:
        # Start completely clean: ONLY real conversations started by the user appear here!
        st.session_state["sessions"] = {}

    # Draft session state when on fresh screen (no history item created until first query sent)
    if "active_session_id" not in st.session_state:
        st.session_state["active_session_id"] = None

    if "draft_messages" not in st.session_state:
        st.session_state["draft_messages"] = []

    if "staged_attachments" not in st.session_state:
        st.session_state["staged_attachments"] = []

    if "selected_policy_doc" not in st.session_state:
        st.session_state["selected_policy_doc"] = None

    if "input_counter" not in st.session_state:
        st.session_state["input_counter"] = 0

    if "show_mic_dialog" not in st.session_state:
        st.session_state["show_mic_dialog"] = False

    if "active_picker" not in st.session_state:
        st.session_state["active_picker"] = None


def inject_chat_autoscroll() -> None:
    """Inject robust auto-scroll script to smoothly scroll to the bottom of the chat."""
    scroll_js = """
    <script>
    function scrollChatToBottom() {
        try {
            const parentDoc = window.parent.document;
            const anchor = parentDoc.getElementById('chat-bottom-anchor');
            if (anchor) {
                anchor.scrollIntoView({ behavior: 'smooth', block: 'end' });
                return;
            }
            const mainSection = parentDoc.querySelector('section.main') || parentDoc.querySelector('.main');
            if (mainSection) {
                mainSection.scrollTo({ top: mainSection.scrollHeight, behavior: 'smooth' });
                return;
            }
            window.parent.scrollTo({ top: parentDoc.body.scrollHeight, behavior: 'smooth' });
        } catch (err) {
            window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
        }
    }
    scrollChatToBottom();
    setTimeout(scrollChatToBottom, 60);
    setTimeout(scrollChatToBottom, 180);
    setTimeout(scrollChatToBottom, 400);
    </script>
    """
    components.html(scroll_js, height=0, width=0)


def main() -> None:
    init_session_state()
    copilot = initialize_copilot()

    active_id = st.session_state["active_session_id"]

    # If active_id points to an existing conversation, use its messages; otherwise use draft messages
    if active_id and active_id in st.session_state["sessions"]:
        current_session = st.session_state["sessions"][active_id]
        messages = current_session["messages"]
    else:
        active_id = None
        st.session_state["active_session_id"] = None
        messages = st.session_state["draft_messages"]

    # ---------------- LEFT SIDEBAR (CLIMATESPHERE STYLE) ----------------
    with st.sidebar:
        # Glowing Blue/Cyan Logo Treatment
        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:1rem;">
                <div style="background: linear-gradient(135deg, #0284C7, #0D9488); color:white; font-size:20px; font-weight:bold; width:36px; height:36px; border-radius:8px; display:flex; align-items:center; justify-content:center; box-shadow: 0 0 14px rgba(13, 148, 136, 0.4);">
                    🏛️
                </div>
                <div>
                    <div style="font-weight:700; font-size:1rem; color:#F8FAFC; line-height:1.2;">Enterprise Policy</div>
                    <div style="font-size:0.72rem; color:#38BDF8; font-weight:600; letter-spacing:0.8px;">COPILOT AI</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Start New Chat Button (ClimateSphere style)
        if st.button("➕ Start New Chat", use_container_width=True, key="new_chat_btn"):
            st.session_state["active_session_id"] = None
            st.session_state["draft_messages"] = []
            st.session_state["selected_policy_doc"] = None
            st.session_state["staged_attachments"] = []
            st.session_state["show_mic_dialog"] = False
            st.session_state["active_picker"] = None
            st.rerun()

        # Search Conversations Input
        search_query = st.text_input(
            "Search conversations",
            placeholder="Search conversations...",
            key="search_conversations_input",
            label_visibility="collapsed",
        )

        st.markdown("---")

        # Chat History Heading & List (NO date groupings, NO fake history entries)
        st.markdown(
            '<div style="font-size:0.74rem; font-weight:700; color:#64748B; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:0.4rem; padding-left:0.2rem;">Chat History</div>',
            unsafe_allow_html=True,
        )

        all_sessions = list(st.session_state["sessions"].items())
        if search_query.strip():
            sq = search_query.strip().lower()
            sessions_to_display = [s for s in all_sessions if sq in s[1].get("title", "").lower()]
        else:
            sessions_to_display = all_sessions

        if not sessions_to_display:
            st.caption("No conversations yet. Start a chat by asking a question!")

        for s_id, s_data in sessions_to_display:
            is_active = (s_id == active_id)
            title_text = s_data.get("title", "Conversation")
            display_title = (title_text[:22] + "...") if len(title_text) > 22 else title_text
            msg_count = len(s_data.get("messages", []))
            subtitle_info = f"{msg_count} msg{'s' if msg_count != 1 else ''}"

            col_title, col_del = st.columns([0.83, 0.17])
            with col_title:
                btn_type = "primary" if is_active else "secondary"
                btn_label = f"💬 {display_title}"
                if st.button(
                    btn_label,
                    key=f"hist_btn_{s_id}",
                    type=btn_type,
                    use_container_width=True,
                    help=f"{title_text} ({subtitle_info})",
                ):
                    st.session_state["active_session_id"] = s_id
                    st.session_state["selected_policy_doc"] = None
                    st.session_state["show_mic_dialog"] = False
                    st.rerun()

            with col_del:
                if st.button("🗑️", key=f"del_btn_{s_id}", help="Delete chat", use_container_width=True):
                    del st.session_state["sessions"][s_id]
                    if st.session_state["active_session_id"] == s_id:
                        st.session_state["active_session_id"] = None
                        st.session_state["draft_messages"] = []
                    st.rerun()

        st.markdown("---")

        # Collapsible Policy Folders Section (HR, IT, Finance)
        st.markdown(
            '<div style="font-size:0.74rem; font-weight:700; color:#64748B; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:0.35rem; padding-left:0.2rem;">Policy Folders</div>',
            unsafe_allow_html=True,
        )

        with st.expander("👥 Human Resources (HR)", expanded=False):
            st.caption("Active HR policies and employee benefit documents:")
            if st.button("📄 Remote Work Policy (POL-RW-001)", key="f_rw", use_container_width=True):
                st.session_state["selected_policy_doc"] = {
                    "doc_id": "POL-RW-001",
                    "title": "Remote Work Policy",
                    "version": "2.0",
                    "effective": "2025-02-01",
                    "summary": "Covers remote eligibility, core working hours (10:00 AM - 4:00 PM), and ergonomic home office allowances.",
                }
            if st.button("📄 Annual Leave Policy (POL-AL-001)", key="f_al", use_container_width=True):
                st.session_state["selected_policy_doc"] = {
                    "doc_id": "POL-AL-001",
                    "title": "Annual Leave Policy",
                    "version": "2.0",
                    "effective": "2024-06-01",
                    "summary": "Grants 25 days annual leave per year under active v2.0 rules with up to 5 days carry-forward allowed.",
                }
            if st.button("📄 Sick Leave Policy (POL-SL-002)", key="f_sl", use_container_width=True):
                st.session_state["selected_policy_doc"] = {
                    "doc_id": "POL-SL-002",
                    "title": "Sick Leave Policy",
                    "version": "1.3",
                    "effective": "2025-03-01",
                    "summary": "12 paid sick leave days per calendar year. Medical certificates required for absences exceeding 2 consecutive days.",
                }

        with st.expander("💻 IT & Security", expanded=False):
            st.caption("Corporate cybersecurity and technology standards:")
            if st.button("📄 InfoSec & Encryption (POL-SEC-004)", key="f_sec", use_container_width=True):
                st.session_state["selected_policy_doc"] = {
                    "doc_id": "POL-SEC-004",
                    "title": "Information Security Policy",
                    "version": "2.2",
                    "effective": "2025-04-01",
                    "summary": "Enforces 14-character minimum password complexity, AES-256 disk encryption, and 4-hour security incident notifications.",
                }

        with st.expander("💼 Finance & Operations", expanded=False):
            st.caption("Expense guidelines, per diems, and compensation tiers:")
            if st.button("📄 Travel & Expense Policy (POL-TE-002)", key="f_te", use_container_width=True):
                st.session_state["selected_policy_doc"] = {
                    "doc_id": "POL-TE-002",
                    "title": "Travel and Expense Policy",
                    "version": "1.5",
                    "effective": "2025-03-15",
                    "summary": "Governs authorized travel expenses: $50 daily dinner limit, receipt attachments, and 30-day claim submission window.",
                }
            if st.button("📄 Compensation Bands (POL-SB-003)", key="f_sb", use_container_width=True):
                st.session_state["selected_policy_doc"] = {
                    "doc_id": "POL-SB-003",
                    "title": "Compensation and Salary Band Policy",
                    "version": "3.0",
                    "effective": "2025-01-01",
                    "summary": "Defines base salary schedules, geographic tier adjustments, and performance review cycles.",
                }

        st.markdown("---")

        # Bottom Synthetic Demo Notice
        st.markdown(
            """
            <div style="background:#0B1220; border:1px solid #162540; border-radius:8px; padding:0.75rem; margin-top:0.4rem;">
                <div style="font-weight:700; color:#38BDF8; font-size:0.76rem; display:flex; align-items:center; gap:6px;">
                    <span>🛡️</span> Synthetic Demo Sandbox
                </div>
                <div style="font-size:0.72rem; color:#64748B; margin-top:4px; line-height:1.4;">
                    100% offline local CPU execution on approved synthetic sample policies. Zero external APIs or cloud database connections.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------------- POLICY FOLDER SELECTION PREVIEW ----------------
    if st.session_state.get("selected_policy_doc") is not None:
        p_doc = st.session_state["selected_policy_doc"]
        st.info(
            f"📁 **Selected Policy: {p_doc['title']}** (`{p_doc['doc_id']}`) — *Version {p_doc['version']} (Effective: {p_doc['effective']})*\n\n"
            f"**Overview:** {p_doc['summary']}"
        )
        col_c1, col_c2 = st.columns([2, 5])
        with col_c1:
            if st.button(f"Ask about {p_doc['title']}", key="ask_selected_btn", type="primary"):
                st.session_state["prefill_prompt"] = f"Summarize key employee rules in the {p_doc['title']}."
                st.session_state["selected_policy_doc"] = None
                st.rerun()
        with col_c2:
            if st.button("Close Policy Details", key="close_selected_btn"):
                st.session_state["selected_policy_doc"] = None
                st.rerun()
        st.markdown("---")

    # ---------------- MAIN CHAT OR WELCOME SCREEN ----------------
    has_messages = len(messages) > 0

    if not has_messages:
        # Minimal initial screen (strictly NO sample questions, NO quick cards)
        st.markdown(
            """
            <div class="main-welcome-container">
                <div class="main-brand-pill">
                    <span>🏛️</span> Enterprise Policy Copilot
                </div>
                <div class="main-welcome-title">Your Enterprise Policy Assistant</div>
                <div class="main-welcome-subtitle">
                    Ask questions about company policies, upload policy documents, or share a webpage link to get grounded answers with verified sources.
                </div>
                <div class="disclaimer-badge">
                    <span>🛡️</span>
                    <span><strong>Synthetic Data Demonstration</strong>: Operates entirely on synthetic corporate policies on local CPU.</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------------- DISPLAY CONVERSATION MESSAGES ----------------
    if has_messages:
        for msg in messages:
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.write(msg["content"])
            else:
                with st.chat_message("assistant", avatar="🏛️"):
                    answer_obj = msg.get("answer_obj")
                    if answer_obj is not None:
                        render_answer_card(answer_obj)
                    else:
                        st.write(msg["content"])

        st.markdown('<div id="chat-bottom-anchor" style="height:1px; margin-bottom:0.4rem;"></div>', unsafe_allow_html=True)
        inject_chat_autoscroll()

    # ---------------- ATTACHMENT CHIPS (IF ANY STAGED) ----------------
    staged = st.session_state.get("staged_attachments", [])
    if staged:
        chips_html = '<div style="display:flex; flex-wrap:wrap; align-items:center; max-width:860px; margin:0 auto 0.4rem auto;">'
        for att in staged:
            icon = "🖼️" if att.get("type") == "image" else ("🔗" if att.get("type") == "link" else "📄")
            if att.get("type") == "link":
                chips_html += f'<span class="attachment-chip">{icon} {att["name"]} <small style="color:#94A3B8;">(Attached URL • Offline)</small></span>'
            else:
                chips_html += f'<span class="attachment-chip">{icon} {att["name"]} ({max(1, att["size"] // 1024)} KB)</span>'
        chips_html += '</div>'
        st.markdown(chips_html, unsafe_allow_html=True)
        col_cl1, _ = st.columns([2, 8])
        with col_cl1:
            if st.button("✕ Clear attachments", key="clear_attachments_btn", help="Remove staged attachments"):
                st.session_state["staged_attachments"] = []
                st.rerun()

    # ---------------- ACTIVE PICKER DIALOGS (IMAGES, FILES, LINK) ----------------
    active_picker = st.session_state.get("active_picker")

    if active_picker == "images":
        with st.container():
            st.markdown(
                """
                <div style="background:#0E1729; border:1px solid #1E2D4A; border-radius:12px; padding:10px 14px; max-width:860px; margin:0.4rem auto 0.6rem auto;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <span style="font-weight:600; color:#F8FAFC; font-size:0.88rem;">🖼️ Add Images</span>
                        <span style="font-size:0.75rem; color:#94A3B8;">PNG, JPG, JPEG, TIFF, WEBP</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            col_p1, col_p2 = st.columns([0.92, 0.08])
            with col_p1:
                up_imgs = st.file_uploader(
                    "Select image file(s):",
                    type=["png", "jpg", "jpeg", "tiff", "webp"],
                    accept_multiple_files=True,
                    key="active_img_uploader",
                    label_visibility="collapsed",
                )
                if up_imgs:
                    for ui in up_imgs:
                        if not any(a["name"] == ui.name for a in st.session_state["staged_attachments"]):
                            st.session_state["staged_attachments"].append({
                                "name": ui.name,
                                "type": "image",
                                "size": ui.size,
                                "bytes": ui.getvalue(),
                            })
                    st.session_state["active_picker"] = None
                    st.rerun()
            with col_p2:
                if st.button("✕", key="close_img_picker", help="Close"):
                    st.session_state["active_picker"] = None
                    st.rerun()

    elif active_picker == "files":
        with st.container():
            st.markdown(
                """
                <div style="background:#0E1729; border:1px solid #1E2D4A; border-radius:12px; padding:10px 14px; max-width:860px; margin:0.4rem auto 0.6rem auto;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <span style="font-weight:600; color:#F8FAFC; font-size:0.88rem;">📄 Add Files</span>
                        <span style="font-size:0.75rem; color:#94A3B8;">PDF, DOCX, HTML, XLSX</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            col_p1, col_p2 = st.columns([0.92, 0.08])
            with col_p1:
                up_docs = st.file_uploader(
                    "Select document file(s):",
                    type=["pdf", "docx", "html", "xlsx"],
                    accept_multiple_files=True,
                    key="active_doc_uploader",
                    label_visibility="collapsed",
                )
                if up_docs:
                    for ud in up_docs:
                        if not any(a["name"] == ud.name for a in st.session_state["staged_attachments"]):
                            st.session_state["staged_attachments"].append({
                                "name": ud.name,
                                "type": "file",
                                "size": ud.size,
                                "bytes": ud.getvalue(),
                            })
                    st.session_state["active_picker"] = None
                    st.rerun()
            with col_p2:
                if st.button("✕", key="close_doc_picker", help="Close"):
                    st.session_state["active_picker"] = None
                    st.rerun()

    elif active_picker == "link":
        with st.container():
            st.markdown(
                """
                <div style="background:#0E1729; border:1px solid #1E2D4A; border-radius:12px; padding:8px 12px; max-width:860px; margin:0.4rem auto 0.6rem auto;">
                    <div style="font-size:0.8rem; color:#94A3B8; margin-bottom:6px;">
                        🔒 <strong>Offline Sandbox Mode</strong>: Live webpage fetching is disabled. The URL will be attached as evidence metadata.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            col_u1, col_u2, col_u3 = st.columns([0.8, 0.12, 0.08], vertical_alignment="center")
            with col_u1:
                url_input = st.text_input(
                    "Paste a webpage URL...",
                    placeholder="Paste a webpage URL...",
                    key="active_url_input",
                    label_visibility="collapsed",
                )
            with col_u2:
                if st.button("Attach", key="btn_attach_url", type="primary", use_container_width=True):
                    if url_input and url_input.strip():
                        st.session_state["staged_attachments"].append({
                            "name": url_input.strip(),
                            "type": "link",
                            "size": len(url_input.strip()),
                            "bytes": b"",
                        })
                        st.session_state["active_picker"] = None
                        st.rerun()
            with col_u3:
                if st.button("✕", key="close_url_picker", help="Close"):
                    st.session_state["active_picker"] = None
                    st.rerun()

    # ---------------- VOICE INPUT RECOGNITION CARD (OPT-IN) ----------------
    if st.session_state.get("show_mic_dialog"):
        with st.container():
            st.markdown(
                """
                <div style="background:#0B1220; border:1px solid #162540; border-radius:12px; padding:12px 16px; max-width:860px; margin:0.5rem auto 1rem auto;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="font-weight:700; color:#F8FAFC; font-size:0.9rem;">Voice Input (Speech to Text)</span>
                        <span style="font-size:0.75rem; color:#38BDF8;">Browser Web Speech API</span>
                    </div>
                    <div style="font-size:0.84rem; color:#94A3B8; line-height:1.5;">
                        Click <strong>Transcribe Sample Voice Query</strong> or speak into your browser microphone.
                        If your browser denies microphone permissions or Web Speech is unavailable, please type your question directly into the composer.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            col_v1, col_v2, col_v3 = st.columns([2.5, 2.5, 5])
            with col_v1:
                spoken_sample = st.button("Transcribe Sample Voice Query", icon=":material/mic:", key="sample_voice_btn")
                if spoken_sample:
                    st.session_state["prefill_prompt"] = "What is the dinner meal reimbursement limit?"
                    st.session_state["show_mic_dialog"] = False
                    st.rerun()
            with col_v2:
                if st.button("Close Voice Input", key="close_voice_btn"):
                    st.session_state["show_mic_dialog"] = False
                    st.rerun()

    # ---------------- CLIMATESPHERE COMPOSER: ALL ICONS INSIDE ONE BOX ----------------
    # True integrated rounded navy container (.st-key-composer_container) containing:
    # [ Outline Paperclip (left) ]  [ Ask a policy question or attach policy files... (middle) ]  [ Outline Mic ]  [ ➤ Send (right) ]
    composer_key = f"query_input_{st.session_state.get('input_counter', 0)}"

    with st.container(border=True, key="composer_container"):
        c_clip, c_text, c_mic, c_send = st.columns([0.06, 0.82, 0.06, 0.06], vertical_alignment="center")

        with c_clip:
            # Paperclip Attachment Icon Popover Dropdown (ClimateSphere Outline Style)
            with st.popover("", icon=":material/attach_file:", help="Add attachments or links"):
                if st.button("Add images", icon=":material/image:", key="menu_add_images", use_container_width=True):
                    st.session_state["active_picker"] = "images"
                    st.rerun()
                if st.button("Add files", icon=":material/description:", key="menu_add_files", use_container_width=True):
                    st.session_state["active_picker"] = "files"
                    st.rerun()
                if st.button("Add link", icon=":material/link:", key="menu_add_link", use_container_width=True):
                    st.session_state["active_picker"] = "link"
                    st.rerun()

        with c_text:
            prefill_text = st.session_state.pop("prefill_prompt", "")
            current_input = st.text_input(
                "Ask a policy question or attach policy files...",
                value=prefill_text,
                placeholder="Ask a policy question or attach policy files...",
                label_visibility="collapsed",
                key=composer_key,
            )

        with c_mic:
            mic_clicked = st.button("", key="mic_btn", icon=":material/mic:", help="Voice input (Speech to Text)")
            if mic_clicked:
                st.session_state["show_mic_dialog"] = not st.session_state.get("show_mic_dialog", False)
                st.rerun()

        with c_send:
            send_clicked = st.button("➤", key="send_btn", help="Send question")

    # Submission Trigger: either user pressed Enter in text_input OR clicked send button
    prompt_to_run = None
    if current_input and current_input.strip() and (send_clicked or current_input != prefill_text):
        prompt_to_run = current_input.strip()
    elif send_clicked and current_input and current_input.strip():
        prompt_to_run = current_input.strip()

    if prompt_to_run:
        prompt_text = prompt_to_run.strip()

        # Create session if currently in draft mode (only on first message sent!)
        if active_id is None:
            new_id = f"session_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
            title_text = prompt_text[:30] + ("..." if len(prompt_text) > 30 else "")
            st.session_state["sessions"][new_id] = {
                "id": new_id,
                "title": title_text,
                "timestamp": datetime.datetime.now(),
                "messages": [],
            }
            st.session_state["active_session_id"] = new_id
            active_id = new_id
            current_session = st.session_state["sessions"][new_id]
            messages = current_session["messages"]
        else:
            current_session = st.session_state["sessions"][active_id]
            messages = current_session["messages"]

        # Append User Message
        messages.append({"role": "user", "content": prompt_text})

        # Process any staged attachments into local retrieval index
        if st.session_state.get("staged_attachments"):
            all_staged_secs = []
            for att in st.session_state["staged_attachments"]:
                if att.get("type") == "file":
                    suffix = Path(att["name"]).suffix.lower()
                    if suffix in [".pdf", ".docx", ".html", ".htm", ".xlsx"]:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{att['name']}") as tmp_f:
                            tmp_f.write(att["bytes"])
                            tmp_path = Path(tmp_f.name)
                        try:
                            secs = copilot.ingestion.ingest_file(tmp_path)
                            if secs:
                                all_staged_secs.extend(secs)
                        except Exception:
                            pass
                        finally:
                            if tmp_path.is_file():
                                try:
                                    os.remove(tmp_path)
                                except Exception:
                                    pass
            if all_staged_secs:
                copilot.load_and_index_sections(all_staged_secs)
            st.session_state["staged_attachments"] = []

        # Display and execute query
        with st.chat_message("user"):
            st.write(prompt_text)

        with st.chat_message("assistant", avatar="🏛️"):
            with st.spinner("Searching verified policy corpus & applying safety guardrails..."):
                answer = copilot.ask(prompt_text, top_k=5)
                render_answer_card(answer)

        # Save assistant message
        messages.append({
            "role": "assistant",
            "content": answer.answer,
            "answer_obj": answer,
        })

        inject_chat_autoscroll()

        # Reset input box cleanly by incrementing input counter
        st.session_state["input_counter"] = st.session_state.get("input_counter", 0) + 1
        st.rerun()


def render_answer_card(answer: Any) -> None:
    """Render a clean enterprise answer card with verified citations or safe refusal."""
    if answer.is_refusal:
        # Refusal Presentation
        is_guardrail = "guardrail" in str(answer.status).lower()
        badge_label = "SECURITY GUARDRAIL INTERCEPT" if is_guardrail else "UNSUPPORTED POLICY INQUIRY"

        st.markdown(
            f"""
            <div class="refusal-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.6rem;">
                    <span style="font-weight:700; color:#38BDF8; font-size:0.85rem; letter-spacing:0.5px;">
                        ⚠️ {badge_label}
                    </span>
                    <span class="badge-refusal">{answer.status}</span>
                </div>
                <div style="font-size:0.98rem; color:#CBD5E1; line-height:1.6; margin-bottom:0.75rem;">
                    {answer.answer}
                </div>
                <div style="background:#080E1A; border:1px solid #142036; border-radius:6px; padding:0.65rem 0.9rem; font-size:0.84rem; color:#94A3B8; display:flex; align-items:center; gap:8px;">
                    <span>📩</span>
                    <span>Submit official inquiries to the <strong>HR Help Desk</strong> at <code>hr-helpdesk@company.com</code> or file a ticket in the Employee Self-Service portal.</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if answer.refusal_reason:
            st.caption(f"**Diagnostic Rationale:** {answer.refusal_reason}")

        if answer.guardrail_notes:
            with st.expander("🛡️ Security Guardrail Notes"):
                for note in answer.guardrail_notes:
                    st.write(f"• {note}")

    else:
        # Grounded Answer Presentation
        norm_q = (answer.provenance or {}).get("normalized_question")
        if norm_q and norm_q.strip().lower() != answer.question.strip().lower():
            st.caption(f"💡 *Interpreted as:* **{norm_q}**")

        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.75rem;">
                <span class="badge-verified">✓ VERIFIED ENTERPRISE POLICY</span>
                <span style="font-size:0.8rem; color:#38BDF8; font-weight:600;">Status: {answer.status}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(answer.answer)

        # Expandable Verified Source Cards
        if answer.citations:
            with st.expander(f"📚 Verified Sources & Citations ({len(answer.citations)} sources)", expanded=True):
                for i, cite in enumerate(answer.citations, 1):
                    st.markdown(
                        f"""
                        <div class="citation-box">
                            <div style="font-weight:700; font-size:0.92rem; color:#F8FAFC;">
                                [{i}] {cite.document_title}
                            </div>
                            <div style="margin-top:0.35rem;">
                                <span class="tag-pill">Doc ID: {cite.doc_id}</span>
                                <span class="tag-pill-teal">Section: {cite.section_heading}</span>
                                <span class="tag-pill">v{cite.version}</span>
                                <span class="tag-pill">Effective: {cite.effective_date or 'Current'}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # Formal Audit Footnotes
        with st.expander("📄 View Formal Audit Text with Footnotes"):
            st.code(answer.formatted_answer(), language="markdown")


if __name__ == "__main__":
    main()
