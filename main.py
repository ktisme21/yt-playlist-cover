from typing import TypedDict
import re
import json

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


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
    styles: list[dict]
    cover_path: str
    image_prompt: str 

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


#  node 2: styles
# [0.12, -0.53, 0.88, ... 768 numbers] 
emb = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma(collection_name="cover_styles", embedding_function=emb,
            persist_directory="chroma_db")

def build_index():
    # load the data
    rows = [json.loads(line) for line in open("data/styles.jsonl", encoding="utf-8") if line.strip()]

    # create page context and metadata for each row and add to the database
    if not rows:
        raise SystemExit("data/styles.jsonl is empty: did you save it?")
    docs = [Document(page_content=f"{r['genres']} | {r['moods']} | {r['text']}",
                     metadata={"genres": r["genres"], "rule": r["text"]})
            for r in rows]
    db.add_documents(docs, ids=[r["id"] for r in rows])
    print("indexed", len(docs), "styles")

if not db.get(limit=1)["ids"]:                              # NEW: only build when the shelf is empty
    build_index()

# change to query and select the top 3 most similar styles for each query
# for query in ["synthwave | nostalgic, neon | retro car",
#               "lo-fi | calm, cozy | coffee cup",
#               "metal | aggressive | iron skull"]:
#     print("\nQUERY:", query)
#     for doc, score in db.similarity_search_with_score(query, k=3):
#         print(f"  {score:.3f}  {doc.metadata['genres']}  →  {doc.metadata['rule'][:50]}")

def retrieve_styles(state):                                 # NEW: the actual node
    v = state["vibe"]
    query = f"{v['genre']} | {', '.join(v['mood'])} | {v['subject']}"
    hits = db.similarity_search(query, k=3)
    styles = [h.metadata["rule"] for h in hits]
    print("query:", query)
    print("styles:", styles)
    return {"styles": styles}

def remove_names(text, names):
    for name in sorted(names, key=len, reverse=True):
        if len(name) >= 3:
            text = re.sub(re.escape(name), "", text, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", text).strip()

PROMPT_SYSTEM = """You write prompts for an image generator that makes square music-playlist covers.
Rules:
- Describe ONE clear subject, the background, lighting, colours and art style.
- Cartoon style with a limited colour palette.
- Leave a calm, empty area at the bottom for a title (it is added later).
- NEVER ask for text, letters, words, logos, people, faces or real names.
- Write ONE paragraph of 40-80 words. Output only the prompt."""

prompt_llm = ChatOllama(model="llama3.2", temperature=0.5)

def build_prompt(state):
    v = state["vibe"]
    user_msg = (
        f"Mood: {', '.join(v['mood'])}\n"
        f"Genre: {v['genre']}\n"
        f"Palette: {', '.join(v['palette'])}\n"
        f"Subject: {v['subject']}\n\n"
        "Style rules to follow:\n- " + "\n- ".join(state["styles"])
        
    )
    result = prompt_llm.invoke([
        SystemMessage(content=PROMPT_SYSTEM),
        HumanMessage(content=user_msg)
    ])
    prompt = remove_names(result.content, state["artists"])
    prompt += "No text, letters, words, logos, people, faces or real names."
    print("image prompt:", prompt)
    return {"image_prompt": prompt}

def generate_cover(state):
    print("cover for", state["vibe"]["title"], "| prompt length:", len(state["image_prompt"]))
    return {"cover_path": "cover.jpg"}

g = StateGraph(State)
g.add_node("prompt", build_prompt)
g.add_node("fetch", fetch_tracks)
g.add_node("vibe", analyze_vibe)
g.add_node("styles", retrieve_styles)
g.add_node("cover", generate_cover)
g.add_edge(START, "fetch")
g.add_edge("fetch", "vibe")
g.add_edge("vibe", "styles")
g.add_edge("styles", "prompt")
g.add_edge("prompt", "cover")
g.add_edge("cover", END)
graph = g.compile()

if __name__ == "__main__":
    text = open("tracks.txt", encoding="utf-8").read()                # CHANGED: encoding fixes â€¢
    final = graph.invoke({"tracklist_text": text})
    print("\nFINAL STATE:")
    for key, value in final.items():
        if key != "tracklist_text":
            print(f"  {key}: {value}")