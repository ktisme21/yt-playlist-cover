from typing import TypedDict
from langgraph.graph import StateGraph, START, END
import re

NOISE = re.compile(r"\s*[\(\[][^\)\]]*(official|video|audio|lyric|4k|hd|mv)[^\)\]]*[\)\]]",
                   re.IGNORECASE)

def clean_title(title):
    title = NOISE.sub("", title)       # remove (Official Video), [4K], (Lyrics) ...
    return title.strip()

def split_artist(track):                                   # NEW
    if " - " in track:
        artist, song = track.split(" - ", 1)
        return artist.strip(), song.strip()
    return "", track.strip()

class State(TypedDict, total=False):
    tracklist_text: str                                    # NEW: the input
    tracks: list[str]
    artists: list[str]                                     # NEW
    title: str
    cover_path: str

def fetch_tracks(state):                                   # CHANGED: no longer fake
    text = state.get("tracklist_text", "")
    tracks = [clean_title(line) for line in text.splitlines()]
    tracks = [t for t in tracks if t]                      # drop empty lines
    artists = sorted({split_artist(t)[0] for t in tracks} - {""})
    print("fetched", len(tracks), "tracks; artists:", artists)
    return {"tracks": tracks, "artists": artists}

def analyze_vibe(state):
    print("vibe, got", len(state["tracks"]), "tracks")
    return {"title": "Late Night Drive"}

def generate_cover(state):
    print("cover for", state["title"])
    return {"cover_path": "cover.jpg"}

g = StateGraph(State)
g.add_node("fetch", fetch_tracks)
g.add_node("vibe", analyze_vibe)
g.add_node("cover", generate_cover)
g.add_edge(START, "fetch")
g.add_edge("fetch", "vibe")
g.add_edge("vibe", "cover")
g.add_edge("cover", END)

text = open("tracks.txt").read()                           # CHANGED: real input
print(g.compile().invoke({"tracklist_text": text}))