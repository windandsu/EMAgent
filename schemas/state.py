"""
统一 State Schema —— 贯穿整个 LangGraph 工作流
"""
from __future__ import annotations
from typing import Any, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# 1. 学习者模拟智能体输出
# ─────────────────────────────────────────────
class LearnerBehavior(BaseModel):
    learner_id: str
    target_concept: str                          # 本次学习目标概念
    study_records: list[str] = Field(default_factory=list)   # 已学章节/知识点
    quiz_performance: dict[str, float] = Field(default_factory=dict)  # {知识点: 得分0-1}
    error_types: list[str] = Field(default_factory=list)     # 错误类型标签
    help_requests: list[str] = Field(default_factory=list)   # 求助记录
    chapter_progress: dict[str, str] = Field(default_factory=dict)   # {章节: 状态}


# ─────────────────────────────────────────────
# 2. 诊断智能体输出
# ─────────────────────────────────────────────
class KnowledgeState(BaseModel):
    mastered: list[str] = Field(default_factory=list)        # 已掌握知识点
    partial: list[str] = Field(default_factory=list)         # 部分掌握
    missing: list[str] = Field(default_factory=list)         # 缺失知识点（前置）
    confidence: dict[str, float] = Field(default_factory=dict)  # {知识点: 置信度}


class DiagnosisResult(BaseModel):
    knowledge_state: KnowledgeState
    missing_prerequisites: list[str]             # 需要补充的前置知识
    diagnosis_reasoning: str = ""                # LLM 推理摘要


# ─────────────────────────────────────────────
# 3. 路径推荐智能体输出
# ─────────────────────────────────────────────
class PathNode(BaseModel):
    concept: str
    relation: str = ""                           # 与上一节点的关系类型
    weight: float = 1.0
    description: str = ""


class RecommendedPath(BaseModel):
    path: list[PathNode]
    score: float = 0.0
    rationale: str = ""


class PathRecommendation(BaseModel):
    target_concept: str
    recommended_paths: list[RecommendedPath]     # 排序后的候选路径
    top_path: list[str]                          # 最优路径（概念名列表，便于展示）


# ─────────────────────────────────────────────
# 4. LangGraph 全局 State
# ─────────────────────────────────────────────
class AgentState(BaseModel):
    # 输入
    learner_id: str = "learner_001"
    target_concept: str = ""

    # 各节点输出（逐步填充）
    learner_behavior: Optional[LearnerBehavior] = None
    diagnosis_result: Optional[DiagnosisResult] = None
    path_recommendation: Optional[PathRecommendation] = None

    # 调试 / 元信息
    errors: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
