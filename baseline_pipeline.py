"""
基线流程（单流程对照）
behavior_input -> direct_diagnosis -> direct_path_generation
不使用 LangGraph，直接串行调用，用于与多智能体方案对比。
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from graphrag_adapter.adapter import search_prerequisite_candidates, get_target_subgraph


def _get_llm():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model="gpt-4o-mini", temperature=0.2)


# ── Step 1: 行为输入（直接构造，不模拟） ──
def behavior_input(learner_id: str, target_concept: str, raw_behavior: dict) -> dict:
    return {"learner_id": learner_id, "target_concept": target_concept, **raw_behavior}


# ── Step 2: 直接诊断 ──
DIAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是知识诊断器，输出 JSON。"),
    ("human", "目标概念：{target_concept}\n行为：{behavior}\n前置候选：{prereqs}\n\n输出：missing_prerequisites(list), reasoning(str)"),
])

def direct_diagnosis(behavior: dict) -> dict:
    prereqs = search_prerequisite_candidates(behavior["target_concept"])[:8]
    chain = DIAG_PROMPT | _get_llm() | JsonOutputParser()
    return chain.invoke({
        "target_concept": behavior["target_concept"],
        "behavior": str(behavior),
        "prereqs": [p["source"] for p in prereqs],
    })


# ── Step 3: 直接路径生成 ──
PATH_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是路径推荐器，输出 JSON。"),
    ("human", "目标：{target_concept}\n缺失：{missing}\n子图边：{edges}\n\n输出：top_path(list[str]), rationale(str)"),
])

def direct_path_generation(target_concept: str, diagnosis: dict) -> dict:
    subgraph = get_target_subgraph(target_concept, depth=2)
    edges = sorted(subgraph["edges"], key=lambda e: e.get("weight", 0), reverse=True)[:15]
    chain = PATH_PROMPT | _get_llm() | JsonOutputParser()
    return chain.invoke({
        "target_concept": target_concept,
        "missing": diagnosis.get("missing_prerequisites", []),
        "edges": [{"src": e["source"], "tgt": e["target"]} for e in edges],
    })


# ── 主流程 ──
def run_baseline(learner_id: str, target_concept: str, raw_behavior: dict | None = None):
    if raw_behavior is None:
        raw_behavior = {"study_records": [], "quiz_performance": {}, "error_types": []}

    print(f"\n=== Baseline Pipeline ===")
    print(f"目标概念: {target_concept}\n")

    behavior = behavior_input(learner_id, target_concept, raw_behavior)
    print("[Step1] 行为输入:", list(behavior.keys()))

    diagnosis = direct_diagnosis(behavior)
    print("[Step2] 诊断结果:", json.dumps(diagnosis, ensure_ascii=False, indent=2))

    path = direct_path_generation(target_concept, diagnosis)
    print("[Step3] 推荐路径:", json.dumps(path, ensure_ascii=False, indent=2))

    return {"behavior": behavior, "diagnosis": diagnosis, "path": path}


if __name__ == "__main__":
    run_baseline("baseline_learner", "多层感知机")
