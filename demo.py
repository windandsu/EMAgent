"""
MVP Demo 运行脚本
用法：
    cd multi_agent_lp
    conda activate test
    python demo.py --concept 多层感知机 --learner student_001
"""
import argparse, json, sys
from pathlib import Path

# 确保项目根目录在 sys.path
sys.path.insert(0, str(Path(__file__).parent))

from workflow import workflow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concept",  default="多层感知机", help="目标学习概念")
    parser.add_argument("--learner",  default="learner_001", help="学习者 ID")
    args = parser.parse_args()

    init_state = {
        "learner_id":     args.learner,
        "target_concept": args.concept,
        "learner_behavior":    None,
        "diagnosis_result":    None,
        "path_recommendation": None,
        "errors":   [],
        "metadata": {},
    }

    print(f"\n=== 多智能体学习路径推荐 ===")
    print(f"目标概念: {args.concept}  学习者: {args.learner}\n")

    final_state = workflow.invoke(init_state)

    # ── 输出各阶段结果 ──
    print("【学习者行为】")
    print(json.dumps(final_state.get("learner_behavior"), ensure_ascii=False, indent=2))

    print("\n【诊断结果】")
    print(json.dumps(final_state.get("diagnosis_result"), ensure_ascii=False, indent=2))

    print("\n【推荐路径】")
    rec = final_state.get("path_recommendation", {})
    print("最优路径:", " -> ".join(rec.get("top_path", [])))
    for i, p in enumerate(rec.get("recommended_paths", []), 1):
        print(f"  路径{i} (score={p.get('score',0):.2f}): {[n['concept'] for n in p.get('path',[])]}")
        print(f"    理由: {p.get('rationale','')}")

    if final_state.get("errors"):
        print("\n[WARN] 运行中出现错误：")
        for e in final_state["errors"]:
            print(" -", e)


if __name__ == "__main__":
    main()
