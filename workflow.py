"""
LangGraph 工作流
learner_simulator -> diagnosis_agent -> path_recommender -> END
"""
from __future__ import annotations
from langgraph.graph import StateGraph, END
from agents.learner_simulator import learner_simulator_node
from agents.diagnosis_agent import diagnosis_agent_node
from agents.path_recommender import path_recommender_node


def build_workflow():
    graph = StateGraph(dict)

    graph.add_node("learner_simulator", learner_simulator_node)
    graph.add_node("diagnosis_agent",   diagnosis_agent_node)
    graph.add_node("path_recommender",  path_recommender_node)

    graph.set_entry_point("learner_simulator")
    graph.add_edge("learner_simulator", "diagnosis_agent")
    graph.add_edge("diagnosis_agent",   "path_recommender")
    graph.add_edge("path_recommender",  END)

    return graph.compile()


# 单例，供外部直接 import
workflow = build_workflow()
