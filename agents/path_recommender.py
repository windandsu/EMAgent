"""
路径推荐智能体
输入：state.diagnosis_result + GraphRAG 子图
输出：填充 state.path_recommendation
"""
from __future__ import annotations
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from schemas.state import AgentState, PathRecommendation, RecommendedPath, PathNode
from graphrag_adapter.adapter import get_target_subgraph, search_prerequisite_candidates


def _get_llm():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model="gpt-4o-mini", temperature=0.3)


PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是一个个性化学习路径推荐智能体。根据缺失知识和知识图谱子图，生成排序后的学习路径，输出严格 JSON。"),
    ("human", """
目标概念：{target_concept}
缺失前置知识：{missing_prerequisites}
知识图谱子图节点：{subgraph_nodes}
知识图谱子图边（关系）：{subgraph_edges}

请生成 2-3 条候选学习路径，输出 JSON，字段：
- recommended_paths: list of {{
    path: list of {{concept: str, relation: str, weight: float, description: str}},
    score: float,
    rationale: str
  }}
- top_path: list[str]  最优路径概念名列表
"""),
])


def path_recommender_node(state: dict) -> dict:
    s = AgentState(**state)
    if s.diagnosis_result is None:
        s.errors.append("path_recommender: missing diagnosis_result")
        return {**state, "errors": s.errors}

    missing = s.diagnosis_result.get("missing_prerequisites", [])

    # GraphRAG 查询：获取子图
    subgraph = get_target_subgraph(s.target_concept, depth=2)
    # 关系加权筛选：只保留 weight > 0 的边，按 weight 降序
    edges = sorted(subgraph["edges"], key=lambda e: e.get("weight", 0), reverse=True)[:20]

    llm = _get_llm()
    chain = PROMPT | llm | JsonOutputParser()

    try:
        result = chain.invoke({
            "target_concept": s.target_concept,
            "missing_prerequisites": missing,
            "subgraph_nodes": subgraph["nodes"][:30],
            "subgraph_edges": [{"src": e["source"], "tgt": e["target"], "w": e["weight"]} for e in edges],
        })
        paths = []
        for rp in result.get("recommended_paths", []):
            nodes = [PathNode(**n) if isinstance(n, dict) else PathNode(concept=n) for n in rp.get("path", [])]
            paths.append(RecommendedPath(path=nodes, score=rp.get("score", 0.0), rationale=rp.get("rationale", "")))

        recommendation = PathRecommendation(
            target_concept=s.target_concept,
            recommended_paths=paths,
            top_path=result.get("top_path", []),
        )
    except Exception as e:
        recommendation = PathRecommendation(
            target_concept=s.target_concept,
            recommended_paths=[],
            top_path=[],
        )
        s.errors.append(f"path_recommender: {e}")

    return {**state, "path_recommendation": recommendation.model_dump(), "errors": s.errors}
