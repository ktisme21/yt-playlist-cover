import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel

from src import config
from src.graph import build_graph, pending_review

app = FastAPI(title="Playlist Cover Agent API")
graph = build_graph()                                  # one graph + one MemorySaver for the server

config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=config.OUTPUT_DIR), name="outputs")   # serve the images


# ---------- what the front end sends ----------
class StartRequest(BaseModel):
    playlist_url: str = ""
    tracklist_text: str = ""

class ReviewRequest(BaseModel):
    approved: bool
    feedback: str = ""


# ---------- helpers ----------
def cfg(job_id):
    return {"configurable": {"thread_id": job_id}}

def to_url(path):
    """outputs file path → URL the browser can load, e.g. /outputs/a1b2c3d4/attempt_1.jpg"""
    if not path:
        return None
    return "/outputs/" + Path(path).relative_to(config.OUTPUT_DIR).as_posix()

import traceback

def run_graph(payload, job_id):
    try:
        graph.invoke(payload, cfg(job_id))
    except Exception as e:
        traceback.print_exc()                    # NEW: full error + line number in the terminal
        raise HTTPException(503, f"Agent failed: {type(e).__name__}: {e}")
    
def job_view(job_id):
    """Turn the graph state into a small JSON answer for the front end."""
    snap = graph.get_state(cfg(job_id))
    v = snap.values
    if not v:
        raise HTTPException(404, "Job not found")

    info = pending_review(graph, cfg(job_id))
    if info:
        stage = "review"
    elif v.get("status") == "approved":
        stage = "approved"
    elif v.get("status") == "gave up":
        stage = "gave_up"
    else:
        stage = "empty"                                # stopped early: no tracks

    return {
        "job_id": job_id,
        "stage": stage,
        "attempt": v.get("attempt", 0),
        "max_attempts": config.MAX_ATTEMPTS,
        "vibe": v.get("vibe"),
        "cover_url": to_url(v.get("cover_path")),
        "final_url": to_url(v.get("final_path")),
        "feedback_history": v.get("feedback_history", []),
    }


# ---------- endpoints ----------
@app.post("/api/covers")
def start_job(req: StartRequest):
    job_id = uuid.uuid4().hex[:8]
    run_graph({"playlist_url": req.playlist_url, "tracklist_text": req.tracklist_text,
               "run_id": job_id}, job_id)
    return job_view(job_id)

@app.get("/api/covers/{job_id}")
def get_job(job_id: str):
    return job_view(job_id)

@app.post("/api/covers/{job_id}/review")
def review_job(job_id: str, req: ReviewRequest):
    job_view(job_id)                                   # NEW: raises 404 if the job doesn't exist
    if not pending_review(graph, cfg(job_id)):
        raise HTTPException(409, "This job is not waiting for a review")
    run_graph(Command(resume=req.model_dump()), job_id)
    return job_view(job_id)