"""Sequential pipeline (replace by a LangGraph graph later)."""
import sys
from pathlib import Path

from state import EvalState
from agents.perception import perception_agent
from agents.layout import layout_agent
from agents.accessibility import accessibility_agent

AGENTS = [perception_agent, layout_agent, accessibility_agent]


def run_pipeline(image_path: str, out_dir: str = "outputs") -> EvalState:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    state = EvalState(image_path=image_path, out_dir=out_dir)
    for agent in AGENTS:
        state = agent(state)
    state.to_json(str(Path(out_dir) / "report.json"))
    return state


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python pipeline.py path/to/screenshot.png")
    s = run_pipeline(sys.argv[1])
    print(f"{len(s.elements)} elements, {len(s.issues)} issues -> outputs/report.json")
    for i in s.issues:
        print(f"[{i.id}] {i.severity:6} {i.claim} ({i.confidence})\n      {i.evidence}")