"""
agents.py
---------
Defines the individual agents used in the LLMOps Multi-Agent Platform.

Each agent has ONE clear responsibility in the LLM lifecycle:
    1. Data Preprocessing Agent   -> cleans / prepares data for the pipeline
    2. Model Evaluation Agent     -> evaluates model performance
    3. Prompt Optimization Agent  -> improves prompts for better results
    4. Observability Agent        -> monitors the system and flags issues
    5. Retraining Agent           -> decides if/when retraining is needed

Every agent follows the SAME simple pattern:
    - receives the current pipeline state (a Python dict)
    - builds a role-specific prompt
    - calls the Mistral LLM through LangChain
    - writes its answer back into the state
    - returns the updated state

This keeps the code easy to read and easy to explain.
"""

import os
import random
import time
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage

MAX_RETRIES = 5
RETRY_BACKOFF = 2


class RateLimitError(RuntimeError):
    pass


def get_llm(temperature: float = 0.3) -> ChatMistralAI:
    """Creates and returns a single Mistral chat model instance."""
    return ChatMistralAI(
        model="mistral-large-latest",
        temperature=temperature,
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
    )


def run_agent(role_description: str, task_description: str, context: str = "", temperature: float = 0.3) -> str:
    """
    Shared helper used by every agent.

    role_description : what this agent's job is (its "system" instructions)
    task_description  : the original business task from the user
    context           : output from previous agents, so each agent
                         builds on the work already done
    temperature       : controls agent creativity and exploration
    """
    llm = get_llm(temperature)

    system_prompt = (
        f"You are an AI agent inside an LLMOps Multi-Agent Platform. "
        f"Your specific role is: {role_description}. "
        f"Answer clearly, in a short professional report (max 150 words)."
    )

    human_prompt = f"Business task:\n{task_description}\n\nPrevious agent findings:\n{context}"

    attempt = 0
    while True:
        try:
            response = llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt),
            ])
            return response.content
        except Exception as exc:
            attempt += 1
            message = str(exc).lower()
            is_rate_limited = (
                "rate limit" in message
                or "rate_limited" in message
                or "429" in message
            )

            if not is_rate_limited:
                raise

            if attempt >= MAX_RETRIES:
                raise RateLimitError(
                    f"Rate limit exceeded after {MAX_RETRIES} retries. "
                    "Please wait a moment and try again, or lower the agent creativity."
                ) from exc

            wait = RETRY_BACKOFF ** attempt + random.random()
            time.sleep(wait)


# ----------------------------------------------------------------------
# Individual agent functions
# Each one takes the shared "state" dictionary, updates it, and returns it.
# ----------------------------------------------------------------------

def data_preprocessing_agent(state: dict, temperature: float = 0.3) -> dict:
    output = run_agent(
        role_description="Data Preprocessing Agent responsible for cleaning, "
                          "validating and preparing data pipelines for LLM training/use",
        task_description=state["task_description"],
        temperature=temperature,
    )
    state["preprocessing_output"] = output
    return state


def model_evaluation_agent(state: dict, temperature: float = 0.3) -> dict:
    output = run_agent(
        role_description="Model Evaluation Agent responsible for assessing model "
                          "accuracy, quality and readiness for deployment",
        task_description=state["task_description"],
        context=state["preprocessing_output"],
        temperature=temperature,
    )
    state["evaluation_output"] = output
    return state


def prompt_optimization_agent(state: dict, temperature: float = 0.3) -> dict:
    output = run_agent(
        role_description="Prompt Optimization Agent responsible for improving "
                          "prompt design to increase output quality and reduce cost",
        task_description=state["task_description"],
        context=state["evaluation_output"],
        temperature=temperature,
    )
    state["prompt_optimization_output"] = output
    return state


def observability_agent(state: dict, temperature: float = 0.3) -> dict:
    output = run_agent(
        role_description="Observability Agent responsible for monitoring system "
                          "health, latency, drift and compliance in production",
        task_description=state["task_description"],
        context=state["prompt_optimization_output"],
        temperature=temperature,
    )
    state["observability_output"] = output
    return state


def retraining_agent(state: dict, temperature: float = 0.3) -> dict:
    output = run_agent(
        role_description="Retraining Agent responsible for deciding if/when the "
                          "model should be retrained and outlining the retraining plan",
        task_description=state["task_description"],
        context=state["observability_output"],
        temperature=temperature,
    )
    state["retraining_output"] = output
    return state
