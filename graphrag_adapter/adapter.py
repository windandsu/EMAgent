"""
GraphRAG 只读适配器
读取 /output/*.parquet，提供三个核心查询接口。
不修改任何 GraphRAG 输出文件。
"""
from __future__ import annotations
import pandas as pd
from pathlib import Path
from functools import lru_cache
from typing import Any

GRAPHRAG_OUTPUT = Path("/home/u202430507103/LLM/graphrag/code/update/else/output")


@lru_cache(maxsize=1)
def _load_tables() -> dict[str, pd.DataFrame]:
    return {
        "entities":      pd.read_parquet(GRAPHRAG_OUTPUT / "create_final_entities.parquet"),
        "relationships": pd.read_parquet(GRAPHRAG_OUTPUT / "create_final_relationships.parquet"),
        "nodes":         pd.read_parquet(GRAPHRAG_OUTPUT / "create_final_nodes.parquet"),
        "communities":   pd.read_parquet(GRAPHRAG_OUTPUT / "create_final_communities.parquet"),
    }


def _tables() -> dict[str, pd.DataFrame]:
    return _load_tables()


# ─────────────────────────────────────────────
# 公共接口
# ─────────────────────────────────────────────

def get_entity(concept: str) -> dict[str, Any] | None:
    """按 title 精确查找实体，返回 dict 或 None。"""
    t = _tables()
    row = t["entities"][t["entities"]["title"] == concept]
    if row.empty:
        return None
    return row.iloc[0].to_dict()


def get_neighbors(concept: str) -> list[dict[str, Any]]:
    """
    返回与 concept 直接相连的所有关系列表。
    每条记录包含 source / target / description / weight。
    """
    t = _tables()
    rel = t["relationships"]
    mask = (rel["source"] == concept) | (rel["target"] == concept)
    rows = rel[mask][["source", "target", "description", "weight"]].copy()
    return rows.to_dict(orient="records")


def get_target_subgraph(target_concept: str, depth: int = 2) -> dict[str, Any]:
    """
    以 target_concept 为中心，BFS 扩展 depth 跳，
    返回 {nodes: [...], edges: [...]}。
    """
    t = _tables()
    rel = t["relationships"]

    visited: set[str] = set()
    frontier = {target_concept}
    all_edges: list[dict] = []

    for _ in range(depth):
        if not frontier:
            break
        mask = rel["source"].isin(frontier) | rel["target"].isin(frontier)
        batch = rel[mask][["source", "target", "description", "weight"]]
        all_edges.extend(batch.to_dict(orient="records"))
        new_nodes = set(batch["source"]) | set(batch["target"])
        visited |= frontier
        frontier = new_nodes - visited

    all_nodes = {e["source"] for e in all_edges} | {e["target"] for e in all_edges}
    return {"nodes": list(all_nodes), "edges": all_edges}


def search_prerequisite_candidates(target_concept: str) -> list[dict[str, Any]]:
    """
    在 relationships 中查找以 target_concept 为 target 的边，
    这些 source 节点是潜在前置知识候选。
    按 weight 降序返回。
    """
    t = _tables()
    rel = t["relationships"]
    mask = rel["target"] == target_concept
    candidates = (
        rel[mask][["source", "description", "weight"]]
        .sort_values("weight", ascending=False)
        .to_dict(orient="records")
    )
    return candidates
