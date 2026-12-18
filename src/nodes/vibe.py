
import re
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from src import config

# node 1
class VibeOutput(BaseModel):
    title: str = Field(description="Original playlist title in Gen Z slang, 3-6 words. Never an artist or song name")
    mood: list[str] = Field(description="3-5 plain English mood ADJECTIVES, e.g. ['energetic', 'confident', 'playful']. Not colours")
    genre: str = Field(description="The real music genre in plain words, e.g. 'k-pop', 'synthwave', 'lo-fi'. No slang")
    palette: list[str] = Field(description="2-4 hex colour codes starting with #, chosen to fit the genre and mood")
    subject: str = Field(description="ONE object or scene, max 12 words, e.g. 'a glossy cherry ice cream'. No people, faces, text, lyrics or screens with words")

GENRE_PALETTES = {
    "r&b/soul":           ["#3B0A2A", "#7A1F3D", "#C9A227"],   # plum, burgundy, gold
    "pop":                ["#FF5FA2", "#7FD8FF", "#FFE66D"],   # bubblegum, sky blue, lemon
    "k-pop":              ["#FF6FB5", "#B78CFF", "#F5F5F5"],   # pink, lilac, white
    "j-pop":              ["#FF4FAE", "#38E1FF", "#FFF35C"],   # hot pink, electric cyan, yellow
    "anime":              ["#FF7A3D", "#3D5AFE", "#FFF1D6"],   # sunset orange, deep blue, cream
    "alternative":        ["#2E4A3F", "#C46B3B", "#E8DCC4"],   # forest, rust, cream
    "rock":               ["#1A1A1A", "#B22222", "#D9D9D9"],   # black, crimson, steel
    "metal":              ["#0D0D0D", "#5C0A0A", "#8C8C8C"],   # black, blood red, iron grey
    "hip-hop/rap":        ["#111111", "#D4AF37", "#8A1C1C"],   # black, gold, deep red
    "electronic":         ["#0A0A23", "#00F0FF", "#FF00C8"],   # midnight, cyan, magenta
    "dance":              ["#1B0033", "#FF2BD6", "#2BFFD5"],   # deep violet, neon pink, mint
    "jazz":               ["#1E2A44", "#C68B2C", "#F2E6D0"],   # navy, brass, ivory
    "blues":              ["#1F3A5F", "#8B5A2B", "#D8C3A5"],   # denim, worn wood, sand
    "classical":          ["#F5F0E6", "#8C6D46", "#2F3A2F"],   # parchment, walnut, dark green
    "country":            ["#7B4B2A", "#D9A441", "#F3E3C3"],   # leather, wheat, cream
    "singer/songwriter":  ["#6B7F5E", "#D8B894", "#F4EDE1"],   # sage, sand, linen
    "latin":              ["#FF6B1A", "#FF3D7F", "#9BE15D"],   # orange, hot pink, lime
    "reggae":             ["#1E8C3A", "#F2C200", "#C8102E"],   # green, gold, red
    "soundtrack":         ["#0F1A2B", "#2E7D9A", "#E3A857"],   # dark navy, teal, amber
}


def genre_palette(genre):
    """Find a palette for the genre: exact match first, then partial ('J-Pop Idol' → 'j-pop')."""
    g = genre.lower().strip()
    if g in GENRE_PALETTES:
        return GENRE_PALETTES[g]
    for key, palette in GENRE_PALETTES.items():
        if key in g or g in key:
            return palette
    return None                                   # unknown genre → keep the LLM's palette

SYSTEM = """You are a music curator and album-art director. From a playlist's tracklist, describe its overall vibe for a cover image.
Rules:
- If an online genre is given, use it EXACTLY as the genre, and base the mood and title on it.
- The title must be original and sound like a viral, modern internet meme (deadpan irony, absurd humour,
  or a hyper-specific relatable mood), and must fit the genre. Never use artist or song names.
- The subject must be ONE object or scene. Never people, faces, brands, logos or text."""

vibe_llm = ChatOllama(model="llama3.2", temperature=0.5, keep_alive = 0).with_structured_output(VibeOutput)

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
    human = f"Tracklist:\n{tracklist}"

    top_tags = state.get("top_tags", [])                          # NEW: send the online genres
    online_genre = top_tags[0].split(" (")[0] if top_tags else None    # "Pop (3 tracks)" → "Pop"
    if online_genre:
        human += (f"\n\nOnline genre (from a music database): {online_genre}"
                  f"\nAll online genres found: {', '.join(top_tags)}")

    messages = [SystemMessage(content=SYSTEM), HumanMessage(content=human)]
    for attempt in range(3):
        result = vibe_llm.invoke(messages)
        problems = vibe_problems(result)
        if not problems:
            break
        print(f"vibe attempt {attempt + 1} rejected:", problems)
        messages.append(HumanMessage(content="Fix these problems: " + "; ".join(problems)))

    data = result.model_dump()

    if online_genre:
        data["genre"] = online_genre

    palette = genre_palette(data["genre"])        # NEW: genre decides the colours
    if palette:
        data["palette"] = palette

    print("online genre:", online_genre, "| vibe:", data)
    return {"vibe": data}