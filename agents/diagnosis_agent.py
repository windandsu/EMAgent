"""
诊断智能体
输入：state.learner_behavior + GraphRAG 查询
输出：填充 state.diagnosis_result
"""
from __future__ import annotations
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from schemas.state import AgentState, DiagnosisResult, KnowledgeState
from graphrag_adapter.adapter import search_prerequisite_candidates, get_entity


def _get_llm():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model="deepseek-chat", base_url="https://api.deepseek.com",temperature=0.2)


PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是一个知识诊断智能体。根据学习者行为和知识图谱信息，诊断知识状态，输出严格 JSON。"),
    ("human", """
目标概念：{target_concept}
学习行为：{behavior_summary}
知识图谱前置候选：{prerequisite_candidates}

输出 JSON，字段：
- mastered: list[str]  已掌握知识点
- partial: list[str]   部分掌握
- missing: list[str]   缺失前置知识
- confidence: dict[str, float]  各知识点置信度(0-1)
- missing_prerequisites: list[str]  需要补充的前置知识（优先级排序）
- diagnosis_reasoning: str  推理摘要
"""),
])


def diagnosis_agent_node(state: dict) -> dict:
    s = AgentState(**state)
    if s.learner_behavior is None:
        s.errors.append("diagnosis_agent: missing learner_behavior")
        return {**state, "errors": s.errors}

    # GraphRAG 查询
    prereqs = search_prerequisite_candidates(s.target_concept)
    prereq_summary = [{"concept": p["source"], "weight": p["weight"]} for p in prereqs[:10]]

    llm = _get_llm()
    chain = PROMPT | llm | JsonOutputParser()

    try:
        result = chain.invoke({
            "target_concept": s.target_concept,
            "behavior_summary": str(s.learner_behavior),
            "prerequisite_candidates": str(prereq_summary),
        })
        ks = KnowledgeState(
            mastered=result.get("mastered", []),
            partial=result.get("partial", []),
            missing=result.get("missing", []),
            confidence=result.get("confidence", {}),
        )
        diagnosis = DiagnosisResult(
            knowledge_state=ks,
            missing_prerequisites=result.get("missing_prerequisites", []),
            diagnosis_reasoning=result.get("diagnosis_reasoning", ""),
        )
    except Exception as e:
        diagnosis = DiagnosisResult(
            knowledge_state=KnowledgeState(),
            missing_prerequisites=[],
        )
        s.errors.append(f"diagnosis_agent: {e}")

    return {**state, "diagnosis_result": diagnosis.model_dump(), "errors": s.errors}
