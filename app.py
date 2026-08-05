"""
app.py
------
Streamlit front-end for the LLMOps Multi-Agent Platform.

This file only handles the USER INTERFACE:
    - takes a business task from the user
    - runs the multi-agent pipeline (graph.py)
    - displays each agent's output as a dashboard card

All the AI / orchestration logic lives in agents.py and graph.py,
so this file stays simple and easy to read.
"""

import json
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from agents import RateLimitError
from graph import run_pipeline

# Load MISTRAL_API_KEY (and any other variables) from the .env file
load_dotenv()

st.set_page_config(
    page_title="LLMOps Multi-Agent Platform",
    page_icon="🌐",
    layout="wide",
)

# ----------------------------------------------------------------------
# Theme (dark navy background with cyan accents, matching brand style)
# ----------------------------------------------------------------------
st.markdown(
    """
    <style>
        .stApp {
            background-color: #0a1628;
            color: #cfd8e3;
        }
        h1, h2, h3 {
            color: #e6ecf5;
        }
        .platform-title {
            font-size: 54px;
            font-weight: 900;
            color: #e6ecf5;
        }
        .platform-title span {
            color: #38bdf8;
        }
        .platform-subtitle {
            font-size: 18px;
            color: #9fb0c3;
            margin-bottom: 18px;
            line-height: 1.6;
        }
        .agent-card {
            background: linear-gradient(180deg, #11203c 0%, #0b1524 100%);
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 18px;
            padding: 22px;
            margin-bottom: 18px;
            box-shadow: 0 18px 36px rgba(5, 18, 36, 0.24);
            transition: transform 0.25s ease;
        }
        .agent-card:hover {
            transform: translateY(-4px);
        }
        .agent-card h4 {
            color: #38bdf8;
            margin-top: 0;
            letter-spacing: 0.02em;
        }
        .agent-card .agent-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            margin-left: 10px;
            background: rgba(56, 189, 248, 0.12);
            color: #a5f3fc;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .pipeline-stage {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 16px;
            flex-wrap: wrap;
        }
        .pipeline-dot {
            width: 16px;
            height: 16px;
            border-radius: 50%;
            background: #1e3a5f;
            box-shadow: inset 0 0 0 3px rgba(56, 189, 248, 0.18);
            position: relative;
        }
        .pipeline-dot.active {
            background: #38bdf8;
            box-shadow: 0 0 0 6px rgba(56, 189, 248, 0.16);
            animation: pulse 1.8s infinite;
        }
        @keyframes pulse {
            0% { transform: scale(1); }
            50% { transform: scale(1.12); }
            100% { transform: scale(1); }
        }
        div.stButton > button {
            background-color: #38bdf8;
            color: #0a1628;
            font-weight: 700;
            border-radius: 20px;
            border: none;
            padding: 12px 30px;
            transition: background-color 0.2s ease;
        }
        div.stButton > button:hover {
            background-color: #0ea5e9;
            color: white;
        }
        textarea, .stTextArea textarea {
            background-color: #101f36 !important;
            color: #e6ecf5 !important;
            border: 1px solid #1e3a5f !important;
        }
        .block-container {
            padding-top: 24px;
            padding-bottom: 24px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.markdown(
    '<div class="platform-title">LLMOps <span>Multi-Agent</span> Studio</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="platform-subtitle">A more interactive dashboard with agent controls, pipeline visualization, and exportable results.</div>',
    unsafe_allow_html=True,
)

if "task_description" not in st.session_state:
    st.session_state.task_description = ""

if "run_history" not in st.session_state:
    st.session_state.run_history = []

TASK_TEMPLATES = {
    "Customer support chatbot": "Deploy a customer support chatbot for an e-commerce platform that handles returns, product questions, and order tracking.",
    "Sales insights assistant": "Build a sales insights assistant to help marketing identify upsell opportunities from customer conversations.",
    "Risk monitoring agent": "Create an LLM-based observability system that flags model drift, latency issues, and compliance concerns for fintech operations.",
}

AGENT_LABELS = [
    "Data Preprocessing Agent",
    "Model Evaluation Agent",
    "Prompt Optimization Agent",
    "Observability Agent",
    "Retraining Agent",
]

AGENT_MAP = {
    "Data Preprocessing Agent": "data_preprocessing",
    "Model Evaluation Agent": "model_evaluation",
    "Prompt Optimization Agent": "prompt_optimization",
    "Observability Agent": "observability",
    "Retraining Agent": "retraining",
}

OUTPUT_KEYS = {
    "data_preprocessing": "preprocessing_output",
    "model_evaluation": "evaluation_output",
    "prompt_optimization": "prompt_optimization_output",
    "observability": "observability_output",
    "retraining": "retraining_output",
}

# ----------------------------------------------------------------------
# Sidebar - advanced controls and animation settings
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("Pipeline controls")
    selected_template = st.selectbox("Choose a task starter", list(TASK_TEMPLATES.keys()))
    if st.button("Load template"):
        st.session_state.task_description = TASK_TEMPLATES[selected_template]

    temperature = st.slider(
        "Agent creativity",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
        help="Higher values make agents more exploratory and creative.",
    )
    selected_agents = st.multiselect(
        "Enable pipeline agents",
        AGENT_LABELS,
        default=AGENT_LABELS,
        help="Toggle which agents should run in this execution.",
    )

    st.markdown("---")
    st.header("About this project")
    st.markdown(
        """
        - Interactive pipeline controls
        - Animated agent stages
        - Run history and output export
        - Configurable agent creativity
        """
    )

# ----------------------------------------------------------------------
# Input and execution area
# ----------------------------------------------------------------------
col1, col2 = st.columns((3, 1))
with col1:
    task_description = st.text_area(
        "Describe the LLM business task you want the agents to work on:",
        value=st.session_state.task_description,
        height=160,
        placeholder="Example: Deploy a customer support chatbot for an e-commerce platform",
    )
    st.session_state.task_description = task_description
    run_clicked = st.button("Run Multi-Agent Pipeline")

with col2:
    st.metric("Enabled agents", len(selected_agents))
    st.metric("Selected creativity", f"{temperature:.2f}")
    st.info("Use the sidebar to toggle agents or load a task template.")

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def render_agent_card(agent_name: str, output: str, status: str = "Complete") -> str:
    return f"""
    <div class=\"agent-card\">
        <h4>{agent_name}<span class=\"agent-badge\">{status}</span></h4>
        <p>{output}</p>
    </div>
    """


def render_pipeline_status(active_stage: str) -> str:
    items = []
    for label in AGENT_LABELS:
        status_class = "active" if AGENT_MAP[label] == active_stage else ""
        icon = "●" if AGENT_MAP[label] == active_stage else "○"
        items.append(f"<span class=\"pipeline-dot {status_class}\"></span> {label}")
    return f"<div class=\"pipeline-stage\">{' '.join(items)}</div>"

# ----------------------------------------------------------------------
# Run pipeline and display results
# ----------------------------------------------------------------------
if run_clicked:
    if not task_description.strip():
        st.warning("Please enter a task description first.")
    elif not selected_agents:
        st.warning("Select at least one agent in the sidebar first.")
    else:
        selected_agent_keys = [AGENT_MAP[label] for label in selected_agents]
        step_containers = {label: st.empty() for label in selected_agents}
        status_placeholder = st.empty()
        progress_bar = st.progress(0)

        def progress_fn(step: int, total: int, agent_key: str, current_state: dict) -> None:
            progress_bar.progress(int(step / total * 100))
            status_placeholder.markdown(
                render_pipeline_status(agent_key),
                unsafe_allow_html=True,
            )
            label = next(label for label, key in AGENT_MAP.items() if key == agent_key)
            output_key = OUTPUT_KEYS.get(agent_key, f"{agent_key}_output")
            step_containers[label].markdown(
                render_agent_card(label, current_state.get(output_key, ""), status="Running" if step < total else "Complete"),
                unsafe_allow_html=True,
            )

        with st.spinner("Agents are collaborating on your task..."):
            try:
                result = run_pipeline(
                    task_description,
                    enabled_agents=selected_agent_keys,
                    temperature=temperature,
                    progress_fn=progress_fn,
                )
            except RateLimitError as e:
                st.error(f"Pipeline failed: {e}")
                st.info("This is a Mistral rate limit. Please wait a minute before retrying or lower the creativity slider.")
                result = None
            except Exception as e:
                st.error(f"Pipeline failed: {e}")
                result = None

        if result:
            st.success("Pipeline completed successfully!")

            for agent_label in selected_agents:
                agent_key = AGENT_MAP[agent_label]
                output_key = OUTPUT_KEYS.get(agent_key, f"{agent_key}_output")
                output_text = result.get(output_key, "No output available")
                step_containers[agent_label].markdown(
                    render_agent_card(agent_label, output_text, status="Complete"),
                    unsafe_allow_html=True,
                )

            run_record = {
                "task": task_description,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "enabled_agents": selected_agents,
                "temperature": temperature,
            }
            st.session_state.run_history.insert(0, run_record)

            with st.expander("Download full pipeline output"):
                st.download_button(
                    "Export JSON report",
                    data=json.dumps(result, indent=2),
                    file_name="llmops_pipeline_output.json",
                    mime="application/json",
                )

            if st.session_state.run_history:
                with st.expander("Run history"):
                    for record in st.session_state.run_history[:5]:
                        st.write(f"**{record['timestamp']}** — {record['task']} | creativity: {record['temperature']:.2f}")
