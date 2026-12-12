"""CLI: python main.py "Data Analyst" "Bangalore" [--details "remote ok"]"""
import argparse, json, uuid, pathlib
from langgraph.types import Command
from scout.graph import build_graph


def run(role, location, details="", outdir=None):
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}   # same thread_id => resume same run
    result = graph.invoke({"request": {"role": role, "location": location, "details": details}}, cfg)
    while "__interrupt__" in result:                            # paused: clarify OR plan approval
        payload = result["__interrupt__"][0].value
        if "questions" in payload:
            print("\nI need a bit more information:")
            for i, q in enumerate(payload["questions"], 1):
                print(f"  {i}. {q}")
            answer = input("Your answer: ")
        else:
            print("\nProposed search plan:")
            print(json.dumps(payload["plan"], indent=2))
            answer = input("Press Enter to approve, or describe a change: ")
        result = graph.invoke(Command(resume=answer), cfg)
    print("\n" + result["markdown"])
    if outdir:
        p = pathlib.Path(outdir); p.mkdir(parents=True, exist_ok=True)
        (p / "brief.json").write_text(json.dumps(result["brief"], indent=2))
        (p / "brief.md").write_text(result["markdown"])
        (p / "questions.json").write_text(json.dumps(result.get("qa_log", []), indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("role"); ap.add_argument("location")
    ap.add_argument("--details", default=""); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run(a.role, a.location, a.details, a.out)
