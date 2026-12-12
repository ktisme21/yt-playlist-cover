from typing import TypedDict
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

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

def fetch_tracks(state):                                   # CHANGED: no longer fake
    text = state.get("tracklist_text", "")
    tracks = [clean_title(line) for line in text.splitlines()]
    tracks = [t for t in tracks if t]                      # drop empty lines
    artists = sorted({split_artist(t)[0] for t in tracks} - {""})
    print("fetched", len(tracks), "tracks; artists:", artists)
    return {"tracks": tracks, "artists": artists}

# node 1
class VibeOutput(BaseModel):
    title: str = Field(description="Short, original playlist title in Gen Z slang, 5-7 words. Never an artist or song name")
    mood: list[str] = Field(description="list of moods, e.g. ['romantic', 'upbeat', 'nostalgic']")
    genre: str = Field(description="Main genre")
    palette: list[str] = Field(description="list of hex colors, e.g. ['#ff0000', '#00ff00']")
    subject: str = Field(description="main subject of the cover, e.g. 'a car', 'a city skyline', 'a person', 'a cartoon'")


class State(TypedDict, total=False):
    tracklist_text: str                                    # NEW: the input
    tracks: list[str]
    artists: list[str]                                     # NEW
    vibe: dict
    cover_path: str

SYSTEM = """You are a music curator and album-art director. From a playlist's tracklist, describe its overall vibe for a cover image.
Rules:
- The title must be original, in Gen Z slang.
- The subject must be ONE object or scene. Never brands, logos or text.
- It mmust in cartoon style, with a limited color palette."""

vibe_llm = ChatOllama(model="llama3.2", temperature=0.9).with_structured_output(VibeOutput)

# tracks = "Kavinsky - Nightcall\nThe Midnight - Sunset\nFM-84 - Running in the Night" #dummy
# result = structured.invoke(f"Describe the vibe of this playlist for a cover image:\n{tracks}")

# print(type(result))
# print(result)
# print(result.title, "|", result.genre)


def analyze_vibe(state):
    tracklist = "\n".join(state["tracks"])
    result = vibe_llm.invoke([
        SystemMessage(content=SYSTEM),
        HumanMessage(content=f"Tracklist:\n{tracklist}"),
    ])
    print("vibe", result)
    return {"vibe": result.model_dump()}  # real_result

def generate_cover(state):
    print("cover for", state["vibe"]["title"])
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