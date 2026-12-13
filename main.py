from typing import TypedDict, Annotated
import re
import json
import operator
import random
import textwrap
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver


NOISE = re.compile(r"\s*[\(\[][^\)\]]*(official|video|audio|lyric|4k|hd|mv)[^\)\]]*[\)\]]",
                   re.IGNORECASE)

#  cleaning and splitting functions
def clean_title(title):
    title = NOISE.sub("", title)       # remove (Official Video), [4K], (Lyrics) ...
    return title.strip()

def split_artist(track):
    if " - " in track:
        artist, song = track.split(" - ", 1)
        return artist.strip(), song.strip()
    return "", track.strip()

def split_names(artist):
    artist = re.sub(r"\(.*?\)", "", artist)                         # drop "(of Red Velvet)"
    parts = re.split(r"\s+(?:feat\.?|ft\.?|&|x|and|with)\s+|,", artist, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]

def fetch_tracks(state):
    text = state.get("tracklist_text", "")
    tracks = [clean_title(line) for line in text.splitlines()]
    tracks = [t for t in tracks if t]                      # drop empty lines
    artists = sorted({name for t in tracks for name in split_names(split_artist(t)[0])})

    if not tracks:
        print("no tracks found in state; did you forget to set tracklist_text?")

    print("fetched", len(tracks), "tracks; artists:", artists)
    return {"tracks": tracks, "artists": artists}

def route_after_fetch(state):
    if state["tracks"]:          # a non-empty list counts as True
        return "has_tracks"
    return "empty"

# node 1
class VibeOutput(BaseModel):
    title: str = Field(description="Original playlist title in Gen Z slang, 3-6 words. Never an artist or song name")
    mood: list[str] = Field(description="3-5 plain English mood ADJECTIVES, e.g. ['energetic', 'confident', 'playful']. Not colours")
    genre: str = Field(description="The real music genre in plain words, e.g. 'k-pop', 'synthwave', 'lo-fi'. No slang")
    palette: list[str] = Field(description="2-4 hex colour codes starting with #, e.g. ['#FF2E88', '#1B1B3A']")
    subject: str = Field(description="ONE object or scene, max 12 words, e.g. 'a glossy cherry ice cream'. No people, faces, text, lyrics or screens with words")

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

SYSTEM = """You are a music curator and album-art director. From a playlist's tracklist, describe its overall vibe for a cover image.
Rules:
- The title must be original, in Gen Z slang.
- The subject must be ONE object or scene. Never brands, logos or text.
- It mmust in cartoon style, with a limited color palette."""

vibe_llm = ChatOllama(model="llama3.2", temperature=1.0).with_structured_output(VibeOutput)

# tracks = "Kavinsky - Nightcall\nThe Midnight - Sunset\nFM-84 - Running in the Night" #dummy
# result = structured.invoke(f"Describe the vibe of this playlist for a cover image:\n{tracks}")

# print(type(result))
# print(result)
# print(result.title, "|", result.genre)

HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")

def vibe_problems(v):
    problems = []
    if not all(HEX.match(c) for c in v.palette):
        problems.append("palette must be hex codes like #FF2E88")
    if any(m.startswith(("#", "$")) for m in v.mood):
        problems.append("mood must be words, not colours")
    if len(v.subject.split()) > 15:
        problems.append("subject must be max 12 words")
    return problems

def analyze_vibe(state):
    tracklist = "\n".join(state["tracks"])
    messages = [SystemMessage(content=SYSTEM), HumanMessage(content=f"Tracklist:\n{tracklist}")]
    for attempt in range(3):                              # up to 3 tries
        result = vibe_llm.invoke(messages)
        problems = vibe_problems(result)
        if not problems:
            break
        print(f"vibe attempt {attempt + 1} rejected:", problems)
        messages.append(HumanMessage(content="Fix these problems: " + "; ".join(problems)))
    print("vibe:", result)
    return {"vibe": result.model_dump()}


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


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

    feedback = state.get("feedback_history", [])
    if feedback:                                      # NEW
        user_msg += "\n\nFeedback on earlier covers (fix ALL of these):\n- " + "\n- ".join(feedback)

    result = prompt_llm.invoke([
        SystemMessage(content=PROMPT_SYSTEM),
        HumanMessage(content=user_msg)
    ])
    prompt = remove_names(result.content, state["artists"])
    prompt += " No text, no letters, no people. Square 1:1 composition."
    attempt = state.get("attempts", 0) + 1
    print(f"attempt {attempt} prompt:", prompt)
    return {"image_prompt": prompt, "attempt": attempt}

# node 3: generate cover image          
SIZE = 1024

def make_background(palette):
    colours = [hex_to_rgb(c) for c in palette]
    top, bottom = colours[0], colours[-1]
    img = Image.new("RGB", (SIZE, SIZE))
    draw = ImageDraw.Draw(img)

    # vertical gradient: blend from the top colour to the bottom colour, one line at a time
    for y in range(SIZE):
        t = y / SIZE                                     # 0.0 at the top → 1.0 at the bottom
        colour = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
        draw.line([(0, y), (SIZE, y)], fill=colour)

    # a few soft blurred circles in the palette colours, for some depth
    shapes = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))   # transparent layer
    sd = ImageDraw.Draw(shapes)
    for _ in range(6):
        r = random.randint(80, 300)
        x, y = random.randint(0, SIZE), random.randint(0, 700)
        c = random.choice(colours)
        sd.ellipse([x - r, y - r, x + r, y + r], fill=(*c, 120))   # 120 = semi-transparent
    shapes = shapes.filter(ImageFilter.GaussianBlur(40))
    return Image.alpha_composite(img.convert("RGBA"), shapes).convert("RGB")

def load_font(px):
    for path in ["C:/Windows/Fonts/arialbd.ttf",                    # Windows
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]:   # Mac
        try:
            return ImageFont.truetype(path, px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)                          # fallback

def add_title(img, title):
    w, h = img.size
    band_top = int(h * 0.75)                             # bottom 25% of the image

    # dark semi-transparent band so white text is always readable
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rectangle([0, band_top, w, h], fill=(0, 0, 0, 150))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(img)
    lines = textwrap.wrap(title.upper(), width=16)[:2]   # max 2 lines, ~16 characters each
    font = load_font(90 if len(lines) == 1 else 72)
    line_h = font.getbbox("Ag")[3] + 12                  # height of one line + gap
    y = band_top + ((h - band_top) - line_h * len(lines)) // 2   # vertically centred in the band
    for line in lines:
        x = (w - draw.textlength(line, font=font)) // 2  # horizontally centred
        draw.text((x, y), line, font=font, fill="white")
        y += line_h
    return img


def generate_cover(state):
    vibe = state["vibe"]
    img = make_background(vibe["palette"])     # later: replace with a real AI image from state["image_prompt"]
    img = add_title(img, vibe["title"])

    path = Path("outputs") / f"attempt_{state['attempt']}.jpg"
    path.parent.mkdir(exist_ok=True)           # create the outputs/ folder if it doesn't exist
    img.save(path, "JPEG", quality=90)
    print("saved cover:", path)
    return {"cover_path": str(path)}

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
    final = Path("outputs") / "final_cover.jpg"
    shutil.copyfile(state["cover_path"], final)      # copy the approved attempt
    print("approved! saved:", final)
    return {"final_path": str(final), "status": "approved"}

def give_up(state):
    print(f"no cover approved after {state['attempt']} attempts")
    return {"status": "gave up"}                     # nothing is finalised

MAX_ATTEMPTS = 3

def route_after_review(state):
    if state["approved"]:
        return "approved"
    if state["attempt"] < MAX_ATTEMPTS:
        return "retry"
    return "give_up"

g = StateGraph(State)
g.add_node("prompt", build_prompt)
g.add_node("fetch", fetch_tracks)
g.add_node("vibe", analyze_vibe)
g.add_node("styles", retrieve_styles)
g.add_node("cover", generate_cover)
g.add_node("review", human_review)
g.add_node("save_final", save_final)
g.add_node("give_up", give_up)
g.add_edge(START, "fetch")
g.add_conditional_edges(
    "fetch",
    route_after_fetch,
    {"has_tracks": "vibe",
     "empty": END},
)
g.add_edge("vibe", "styles")
g.add_edge("styles", "prompt")
g.add_edge("prompt", "cover")
g.add_edge("cover", "review")
g.add_conditional_edges("review", route_after_review,
                        {"approved": "save_final",
                         "retry": "prompt",          # ← the LOOP: back to build_prompt
                         "give_up": "give_up"})
g.add_edge("save_final", END)
g.add_edge("give_up", END)
graph = g.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "run-1"}}    # the "ticket number" for this job
    text = open("tracks.txt", encoding="utf-8").read()
    graph.invoke({"tracklist_text": text}, config)

    while True:
        snap = graph.get_state(config)                    # where is the graph now?
        if not snap.next:                                 # nothing left to run → finished
            break
        info = snap.tasks[0].interrupts[0].value          # the dict passed to interrupt()
        print(f"\nAttempt {info['attempt']}: '{info['title']}' → open {info['cover_path']}")
        answer = input("Approve? (y / or type what to change): ").strip()
        if answer.lower() == "y":
            graph.invoke(Command(resume={"approved": True}), config)
        else:
            graph.invoke(Command(resume={"approved": False, "feedback": answer}), config)

    final = graph.get_state(config).values
    print("\nSTATUS:", final.get("status"))
    print("FEEDBACK USED:", final.get("feedback_history"))