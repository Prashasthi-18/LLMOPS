# LLMOps Multi-Agent Platform

A simple, working platform that operationalizes large language models (LLMs)
by coordinating multiple specialized AI agents across the LLM lifecycle —
data preparation, evaluation, prompt optimization, monitoring, and retraining.

Built with **Python**, **LangChain**, **LangGraph**, **Mistral AI**, and **Streamlit**.

## How it works

The platform runs a business task through 5 specialized agents, one after
another, using a shared orchestration layer built with LangGraph:

1. **Data Preprocessing Agent** — prepares and validates data pipelines
2. **Model Evaluation Agent** — assesses model quality and readiness
3. **Prompt Optimization Agent** — improves prompt design
4. **Observability Agent** — monitors health, latency, drift, compliance
5. **Retraining Agent** — decides if/when retraining is needed

Each agent uses the Mistral LLM (via LangChain) to generate its report,
and passes its findings to the next agent in the pipeline. All outputs are
displayed on a Streamlit dashboard.

## Project structure

```
llmops-platform/
├── app.py              # Streamlit UI (dashboard)
├── graph.py             # LangGraph orchestration (connects the agents)
├── agents.py             # The 5 individual agent definitions
├── requirements.txt      # Python dependencies
├── .env                  # Your Mistral API key (not committed to git)
├── .gitignore
└── README.md
```

## Setup

1. **Clone / unzip the project** and move into the folder:
   ```bash
   cd llmops-platform
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Add your Mistral API key** to the `.env` file:
   ```
   MISTRAL_API_KEY=your_mistral_api_key_here
   ```
   Get a free API key from [console.mistral.ai](https://console.mistral.ai).

5. **Run the app:**
   ```bash
   streamlit run app.py
   ```

6. Open the link shown in your terminal (usually `http://localhost:8501`).

## Usage

1. Enter a business task, e.g. *"Deploy a customer support chatbot for an
   e-commerce platform"*.
2. Click **Run Multi-Agent Pipeline**.
3. Watch each agent produce its report on the dashboard, in order.

## Tech stack

| Layer          | Technology       |
|----------------|------------------|
| LLM            | Mistral AI       |
| LLM framework  | LangChain        |
| Orchestration  | LangGraph        |
| UI             | Streamlit        |
| Config         | python-dotenv    |

## Notes

- All 5 agents share one state object that flows through the LangGraph
  pipeline, so each agent can see the previous agents' findings.
- The code is intentionally kept simple and well-commented so it is easy
  to read, explain, and extend.
