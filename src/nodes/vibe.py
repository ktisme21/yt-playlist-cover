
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
    colours: list[str] = Field(description="2-4 colour names in plain English, e.g. 'deep red', 'gold'. No hex codes")
    subject: str = Field(description="ONE object or scene, max 12 words, e.g. 'a glossy cherry ice cream'. No people, faces, text, lyrics or screens with words")

GENRE_COLOURS = {
    "r&b/soul": "plum, burgundy, gold",          "pop": "bubblegum pink, sky blue, lemon yellow",
    "k-pop": "pink, lilac, white",                "j-pop": "hot pink, electric cyan, bright yellow",
    "anime": "sunset orange, deep blue, cream",   "alternative": "forest green, rust, cream",
    "rock": "black, crimson, steel grey",         "metal": "black, blood red, iron grey",
    "hip-hop/rap": "matte black, gold, deep red", "electronic": "midnight blue, cyan, magenta",
    "dance": "deep violet, neon pink, mint",      "jazz": "navy, brass, ivory",
    "blues": "denim blue, worn brown, sand",      "classical": "parchment, walnut, dark green",
    "country": "leather brown, wheat, cream",     "singer/songwriter": "sage, sand, linen",
    "latin": "orange, hot pink, lime",            "reggae": "green, gold, red",
    "soundtrack": "dark navy, teal, amber",
}


def genre_colours(genre):
    """Find the colours for the genre: exact match first, then partial ('J-Pop Idol' → 'j-pop')."""
    g = genre.lower().strip()
    for key in sorted(GENRE_COLOURS, key=len, reverse=True):     # longest keys first: "k-pop" before "pop"
        if key == g or key in g or g in key:
            return [c.strip() for c in GENRE_COLOURS[key].split(",")]   # "plum, burgundy" → ["plum", "burgundy"]
    return None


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
    if any(c.strip().startswith("#") for c in v.colours):
        problems.append("colours must be words like 'deep red', not hex codes")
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

    colours = genre_colours(data["genre"])        # NEW: genre decides the colours
    if colours:
        data["colours"] = colours

    print("online genre:", online_genre, "| vibe:", data)
    return {"vibe": data}