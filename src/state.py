from typing import TypedDict, Annotated
import operator

class State(TypedDict, total=False):
    tracklist_text: str
    tracks: list[str]
    artists: list[str]
    vibe: dict
    styles: list[dict]
    cover_path: str
    image_prompt: str 
    attempt: int
    cover_path: str
    approved: bool
    feedback_history: Annotated[list[str], operator.add]
    final_path: str
    status: str
    run_id: str
    top_tags: list[str]
    playlist_url: str
