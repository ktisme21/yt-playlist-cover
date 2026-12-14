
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
    palette: list[str] = Field(description="2-4 hex colour codes starting with #, e.g. ['#FF2E88', '#1B1B3A']")
    subject: str = Field(description="ONE object or scene, max 12 words, e.g. 'a glossy cherry ice cream'. No people, faces, text, lyrics or screens with words")

SYSTEM = """You are a music curator and album-art director. From a playlist's tracklist, describe its overall vibe for a cover image.
Rules:
- The title must be original with sound like a viral, modern internet meme—using deadpan irony, absurd humor, or a hyper-specific relatable mood.
- The subject must be ONE object or scene. Never brands, logos or text.
- It must be in classical style, with a limited color palette."""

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

