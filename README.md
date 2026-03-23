# 基于多智能体的个性化学习路径推荐系统 v0.1

## 项目简介

利用 LangGraph + LangChain 编排三个智能体，结合 GraphRAG 知识图谱输出，为学习者生成个性化学习路径推荐。

## 目录结构

```
multi_agent_lp/
├── schemas/
│   └── state.py              # 统一 State Schema（Pydantic）
├── graphrag_adapter/
│   └── adapter.py            # GraphRAG 只读查询接口
├── agents/
│   ├── learner_simulator.py  # 智能体1：学习者行为模拟
│   ├── diagnosis_agent.py    # 智能体2：知识状态诊断
│   └── path_recommender.py   # 智能体3：学习路径推荐
├── workflow.py               # LangGraph 工作流编排
├── demo.py                   # MVP 运行入口
└── baseline_pipeline.py      # 单流程基线对照
```

## 工作流

```
learner_simulator → diagnosis_agent → path_recommender → END
```

| 智能体 | 输入 | 输出 |
|--------|------|------|
| learner_simulator | learner_id, target_concept | 学习记录、答题表现、错误类型、求助反馈、章节进度 |
| diagnosis_agent | 学习行为 + GraphRAG 前置候选 | 知识状态表示、缺失前置知识集合 |
| path_recommender | 缺失知识 + GraphRAG 子图 | 排序后的候选学习路径 |

## 依赖

- Python 3.10
- langgraph 1.0.5
- langchain 1.2.0
- langchain-openai 1.0.0
- pandas / pyarrow（读取 GraphRAG parquet 输出）
- DeepSeek API（`OPENAI_API_KEY` 环境变量）

## 快速开始

```bash
conda activate test
cd multi_agent_lp

export OPENAI_API_KEY=<your_deepseek_api_key>

# 多智能体流程
python demo.py --concept 多层感知机 --learner student_001

# 单流程基线对照
python baseline_pipeline.py
```

## GraphRAG 数据源

只读，不重建索引。数据目录：
```
/home/u202430507103/LLM/graphrag/code/update/else/output/
├── create_final_entities.parquet      # 知识点实体（2272条）
├── create_final_relationships.parquet # 知识点关系（2371条）
├── create_final_nodes.parquet
└── ...
```

适配器提供三个接口：
- `get_neighbors(concept)` — 直接相邻关系
- `get_target_subgraph(concept, depth=2)` — BFS 子图
- `search_prerequisite_candidates(concept)` — 前置知识候选（按权重排序）

## 已知问题（v0.1）

- `langchain_core 1.2.5` 与 `transformers` 存在兼容性问题，已通过修改 `base.py` 的 `except` 子句临时修复
- 学习者行为目前由 LLM 模拟生成，后续替换为真实数据集
- 路径推荐尚未接入评估指标
