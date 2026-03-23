"""
学习者模拟智能体
输入：AgentState（learner_id, target_concept）
输出：填充 state.learner_behavior
"""
from __future__ import annotations
import json
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from schemas.state import AgentState, LearnerBehavior

# 延迟导入 LLM，避免启动时强依赖
def _get_llm():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model="deepseek-chat", base_url="https://api.deepseek.com", temperature=0.3)


PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是一个学习者行为模拟器。根据学习者信息，生成真实的学习行为记录，以 JSON 格式输出。"),
    ("human", """
学习者 ID：{learner_id}
目标学习概念：{target_concept}

请生成该学习者的行为记录，输出严格 JSON，字段：
- study_records: list[str]  已学知识点列表
- quiz_performance: dict[str, float]  各知识点得分(0-1)
- error_types: list[str]  错误类型
- help_requests: list[str]  求助记录
- chapter_progress: dict[str, str]  章节进度状态(not_started/in_progress/completed)
"""),
])


def learner_simulator_node(state: dict) -> dict:
    s = AgentState(**state)
    llm = _get_llm()
    chain = PROMPT | llm | JsonOutputParser()

    try:
        result = chain.invoke({
            "learner_id": s.learner_id,
            "target_concept": s.target_concept,
        })
        behavior = LearnerBehavior(
            learner_id=s.learner_id,
            target_concept=s.target_concept,
            **result,
        )
    except Exception as e:
        # 降级：返回空行为，不中断流程
        behavior = LearnerBehavior(
            learner_id=s.learner_id,
            target_concept=s.target_concept,
        )
        s.errors.append(f"learner_simulator: {e}")

    return {**state, "learner_behavior": behavior.model_dump(), "errors": s.errors}
