import shutil
from langgraph.types import interrupt
from src import config

def human_review(state):
    decision = interrupt({
        "cover_path": state["cover_path"],
        "title": state["vibe"]["title"],
        "attempt": state["attempt"],
    })

    if decision["approved"]:
        return {"approved": True}
    fb = decision.get("feedback") or "user disliked it (no reason given)"
    return {"approved": False,
            "feedback_history": [f"attempt {state['attempt']}: {fb}"]}

def save_final(state):
    final = config.OUTPUT_DIR / state.get("run_id", "run") / "final_cover.jpg"
    shutil.copyfile(state["cover_path"], final)      # copy the approved attempt
    print("approved! saved:", final)
    return {"final_path": str(final), "status": "approved"}

def give_up(state):
    print(f"no cover approved after {state['attempt']} attempts")
    return {"status": "gave up"}                     # nothing is finalised

