"""
Streamlit Web Application: @SpotifyCares AI Customer Support Agent Demo.
Interactive interface to test intent classification, escalation triage,
historical evidence retrieval, and grounded reply generation.
"""
import copy
import json
import os
import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.simple_baseline import SimpleBaselineAgent
from baselines.trivial import TrivialBaselineAgent
from src.agent import SpotifySupportAgent
from src.config import DATA_DIR, EscalationAction, IntentType
from src.escalation_engine import ProductionEscalationEngine

# Configure Streamlit page
st.set_page_config(
    page_title="@SpotifyCares AI Support Agent",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .stApp, .stApp :is(h1,h2,h3,h4,p,li,label,input,textarea,button), [data-testid="stMetric"] * { font-family: "Times New Roman", serif !important; }
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1DB954;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #888888;
        margin-bottom: 1.5rem;
    }
    .badge-auto {
        background-color: #1DB954;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .badge-escalate {
        background-color: #E22134;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .reply-box {
        background-color: #121212;
        border-left: 4px solid #1DB954;
        padding: 14px;
        border-radius: 6px;
        font-size: 1.05rem;
        line-height: 1.5;
        margin: 10px 0;
        color: #F8F8F8;
    }
    .evidence-card {
        background-color: #121212;
        border: 1px solid #1DB954;
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def open_demo():
    st.session_state.demo = True


def open_home():
    st.session_state.demo = False


# Landing page: shown first, before the models load
if not st.session_state.get("demo"):
    st.markdown(
        "<style>@keyframes float{50%{transform:translateY(-10px)}}"
        ".card{background:#121212;border:1px solid #1DB954;border-radius:12px;padding:16px;margin:14px 0;animation:float 5s ease-in-out infinite}"
        ".card b{color:#1DB954}.steps{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-end;margin-top:3rem}"
        ".step{flex:1;min-width:150px;border-radius:10px;padding:16px;color:#000}.step p{margin:0;color:#000}</style>"
        "<h3 style='color:#1DB954'>🎧 SupportAI</h3>",
        unsafe_allow_html=True,
    )
    left, right = st.columns(2, gap="large")
    left.markdown(
        "<h1 style='font-size:3.4rem;line-height:1.15;margin-top:2rem'>A reply for every tweet. A human for the risky ones.</h1>"
        "<p style='font-size:1.2rem'>AI customer support that sorts, decides and drafts.</p>",
        unsafe_allow_html=True,
    )
    left.button("Try the demo", type="primary", on_click=open_demo)
    cards = [
        ("“I was charged twice!”", "Billing → Human", "-3deg", "0s"),
        ("“App keeps crashing offline.”", "App crash → Auto reply", "2deg", "1s"),
        ("“My account was hacked.”", "Security → Human", "-1deg", "2s"),
    ]
    right.markdown(
        "".join(
            f"<div style='rotate:{tilt}'><div class='card' style='animation-delay:{wait}'>{tweet}<br><b>{tag}</b></div></div>"
            for tweet, tag, tilt, wait in cards
        ),
        unsafe_allow_html=True,
    )
    steps = [("Tweet", "A customer writes", "#b7e4c7", 90), ("Sort", "Pick the category", "#74d69a", 115),
             ("Decide", "Auto or human", "#3fc873", 140), ("Reply", "Draft is ready", "#1DB954", 165)]
    st.markdown(
        "<div class='steps'>" + "".join(
            f"<div class='step' style='background:{color};height:{height}px'><p><b>{name}</b></p><p>{text}</p></div>"
            for name, text, color, height in steps
        ) + "</div>",
        unsafe_allow_html=True,
    )
    st.caption("Student project built on SpotifyCares tweets. Not an official Spotify app.")
    st.stop()


@st.cache_resource
def load_agents():
    """Cache models in memory for fast interactive inference."""
    proposed_agent = SpotifySupportAgent()
    simple_agent = SimpleBaselineAgent()
    trivial_agent = TrivialBaselineAgent()
    return proposed_agent, simple_agent, trivial_agent


proposed_agent, simple_agent, trivial_agent = load_agents()

# Sidebar controls
st.sidebar.markdown("## 🎧")
st.sidebar.title("@SpotifyCares Agent")
st.sidebar.button("← Home", on_click=open_home)
st.sidebar.markdown("**AI Support System for Twitter**")

model_choice = st.sidebar.radio(
    "Active Architecture:",
    [
        "Proposed AI Support Agent (Dense RAG + Policy)",
        "Baseline 2: Simple TF-IDF + Rules",
        "Baseline 1: Trivial Majority Baseline",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ System Policy Settings")
conf_thresh = st.sidebar.slider("Confidence Fallback Threshold", 0.10, 0.60, 0.25, 0.05)
st.sidebar.caption("Calibrated for 6-class softmax where uniform prior = 0.166.")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Benchmark Snapshot (N=200)")
st.sidebar.markdown(
    """
    - **Intent Accuracy**: `0.640` (Macro F1: `0.623`)
    - **Escalation Recall**: `79.7%` (Catching critical tickets)
    - **Miss Rate**: `20.3%` (vs. 66.1% baseline)
    - **Judge vs Human Agreement**: `r = 0.8112`
    """
)

# Header
st.markdown("<div class='main-title'>🎵 @SpotifyCares AI Support Agent</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-title'>Grounded Customer Support Agent with Intent Classification, Policy Escalation & Verified Historical RAG</div>",
    unsafe_allow_html=True,
)

# Preset Example Queries
PRESETS = {
    "💳 Billing Double-Charge": "Why was I charged $9.99 twice for Spotify Premium this month on my credit card?",
    "💥 App Crash / Offline": "The app keeps crashing immediately every time I try to download songs offline on Android.",
    "🚨 Compromised Account": "My account was hacked and someone changed my email address! Please help me get it back.",
    "💿 Missing Music / Licensing": "Why did Jay-Z's 4:44 album turn grey on my playlist today? Did it get removed?",
    "📶 Bluetooth / Car Audio": "Spotify stops playing music after 20 seconds whenever I connect to my car via Bluetooth.",
    "❤️ Praise / Community": "Just wanted to say the new desktop player redesign looks fantastic! Love you guys.",
    "⚠️ Sarcasm Edge Case": "Thanks for deleting 5 years of my playlists with your latest update, what a wonderful app :) :)",
}

st.markdown("#### ⚡ Quick Presets")
preset_cols = st.columns(4)
selected_query = None

for i, (label, query_text) in enumerate(PRESETS.items()):
    if preset_cols[i % 4].button(label, key=f"btn_{i}", use_container_width=True):
        selected_query = query_text

# Text input
query_input = st.text_area(
    "Incoming Customer Tweet:",
    value=selected_query or "Why did my bank card get charged twice for Spotify Premium?",
    height=85,
    placeholder="Type any customer tweet directed to @SpotifyCares...",
)

col_run, col_clear = st.columns([1, 8])
process_btn = col_run.button("Process Tweet", type="primary")

if query_input:
    # Select agent
    if "Proposed" in model_choice:
        # Copy so one visitor's slider does not change the shared cached agent
        agent = copy.copy(proposed_agent)
        agent.escalation_engine = ProductionEscalationEngine(confidence_threshold=conf_thresh)
        output = agent(query_input)
    elif "Baseline 2" in model_choice:
        output = simple_agent(query_input)
    else:
        output = trivial_agent(query_input)

    st.markdown("---")

    # Main Output Display
    res_col1, res_col2 = st.columns([1, 1])

    with res_col1:
        st.markdown("### 📋 Triage & Classification")

        # Intent Badge
        intent_name = output.get("intent", "UNKNOWN")
        intent_conf = output.get("intent_confidence", 0.0)
        st.metric(
            label="Detected Intent",
            value=intent_name,
            delta=f"Confidence: {intent_conf:.1%}",
        )

        # Decision Badge
        decision = output.get("decision", "AUTO_HANDLE")
        st.markdown("#### Operational Decision")
        if decision in ("ESCALATE", "ESCALATE_TO_HUMAN"):
            st.markdown(
                f"<span class='badge-escalate'>🚨 ESCALATE TO HUMAN</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<span class='badge-auto'>✅ AUTO-HANDLE</span>",
                unsafe_allow_html=True,
            )

        st.markdown(f"**Policy Reason:** `{output.get('escalation_reason', 'None')}`")

    with res_col2:
        st.markdown("### 💬 Drafted Support Response")
        st.markdown(f"<div class='reply-box'>{output.get('reply', '')}</div>", unsafe_allow_html=True)
        st.caption(f"Character Count: {len(output.get('reply', ''))} / 280 (Twitter Limit)")

    # Grounding Evidence
    st.markdown("### 🔍 Retrieved Historical Evidence (Knowledge Base Grounding)")
    evidence = output.get("evidence", [])
    if evidence:
        for idx, ev in enumerate(evidence):
            with st.expander(f"Historical Match #{idx+1} — Similarity: {ev.get('similarity', 0.0):.3f}", expanded=(idx == 0)):
                st.markdown(f"**Customer Query:** *\"{ev.get('customer_message', '')}\"*")
                st.markdown(f"**Verified Staff Resolution:** *\"{ev.get('historical_reply', '')}\"*")
    else:
        st.info("No prior public resolution retrieved; request escalated directly to private DM under security/billing policy.")

    # Structured JSON output toggle
    with st.expander("🛠️ View Raw Structured Agent JSON (Section 6 Specification)"):
        st.code(json.dumps(output, indent=2), language="json")

# Footer
st.markdown("---")
st.caption("Developed for Hiver SDE Intern Take-Home Assignment | Candidate: Keerthana S | Model: @SpotifyCares Support Agent")
