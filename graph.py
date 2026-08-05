"""
graph.py
--------
This is the "shared orchestration layer" that connects all the agents
together using LangGraph.

The agents run one after another, in a simple straight line (a pipeline):

    START
      -> Data Preprocessing Agent
      -> Model Evaluation Agent
      -> Prompt Optimization Agent
      -> Observability Agent
      -> Retraining Agent
    END

Each agent reads and writes to the same shared "state" dictionary,
so the whole pipeline works together as one coordinated system.
"""

from typing import Callable, TypedDict
from langgraph.graph import StateGraph, START, END

from agents import (
    data_preprocessing_agent,
    model_evaluation_agent,
    prompt_optimization_agent,
    observability_agent,
    retraining_agent,
)


class PipelineState(TypedDict):
    """The shared data that flows through every agent."""
    task_description: str
    preprocessing_output: str
    evaluation_output: str
    prompt_optimization_output: str
    observability_output: str
    retraining_output: str


AGENT_SEQUENCE = [
    ("data_preprocessing", data_preprocessing_agent, "preprocessing_output"),
    ("model_evaluation", model_evaluation_agent, "evaluation_output"),
    ("prompt_optimization", prompt_optimization_agent, "prompt_optimization_output"),
    ("observability", observability_agent, "observability_output"),
    ("retraining", retraining_agent, "retraining_output"),
]


def build_graph():
    """Builds and compiles the LangGraph multi-agent pipeline."""
    graph = StateGraph(PipelineState)

    # Register each agent as a node in the graph
    graph.add_node("data_preprocessing", data_preprocessing_agent)
    graph.add_node("model_evaluation", model_evaluation_agent)
    graph.add_node("prompt_optimization", prompt_optimization_agent)
    graph.add_node("observability", observability_agent)
    graph.add_node("retraining", retraining_agent)

    # Connect the nodes in the order the lifecycle should run
    graph.add_edge(START, "data_preprocessing")
    graph.add_edge("data_preprocessing", "model_evaluation")
    graph.add_edge("model_evaluation", "prompt_optimization")
    graph.add_edge("prompt_optimization", "observability")
    graph.add_edge("observability", "retraining")
    graph.add_edge("retraining", END)

    return graph.compile()


def run_pipeline(
    task_description: str,
    enabled_agents: list[str] | None = None,
    temperature: float = 0.3,
    progress_fn: Callable[[int, int, str, dict], None] | None = None,
) -> dict:
    """Runs the full multi-agent pipeline for a given business task."""
    selected = [agent for agent, _, _ in AGENT_SEQUENCE] if enabled_agents is None else enabled_agents
    selected = [agent for agent in selected if agent in {name for name, *_ in AGENT_SEQUENCE}]

    initial_state: PipelineState = {
        "task_description": task_description,
        "preprocessing_output": "",
        "evaluation_output": "",
        "prompt_optimization_output": "",
        "observability_output": "",
        "retraining_output": "",
    }

    state = initial_state
    executed = 0
    total = len(selected)

    for agent_name, agent_fn, _ in AGENT_SEQUENCE:
        if agent_name not in selected:
            continue

        state = agent_fn(state, temperature=temperature)
        executed += 1

        if progress_fn is not None:
            progress_fn(executed, total, agent_name, state)

    return state
