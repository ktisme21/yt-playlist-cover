import uuid
from langgraph.types import Command
from src.graph import build_graph, pending_review

def main():
    graph = build_graph()
    run_id = str(uuid.uuid4())[:8]
    cfg = {"configurable": {"thread_id": run_id}}
    text = open("tracks.txt", encoding="utf-8").read()
    graph.invoke({"tracklist_text": req.tracklist_text, "run_id": job_id, "art_mode": req.art_mode}, ...)

    while info := pending_review(graph, cfg):
        print(f"\nAttempt {info['attempt']}: '{info['title']}' → open {info['cover_path']}")
        answer = input("Approve? (y / or type what to change): ").strip()
        if answer.lower() == "y":
            graph.invoke(Command(resume={"approved": True}), cfg)
        else:
            graph.invoke(Command(resume={"approved": False, "feedback": answer}), cfg)

    final = graph.get_state(cfg).values
    print("\nSTATUS:", final.get("status"))

if __name__ == "__main__":
    main()