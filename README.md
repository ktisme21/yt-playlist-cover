ai generated playlist cover

langgraph:

if 
playlist_track == 0, end



elif 
fetch youtube music api -> read playlist -> 


langchain:
analyze vibe, generate title(llm node 1) -> retrive visual trends (rag+db node 2) -> 


generate cover 1:1 (image api+pillow title ->jpeg) -> review(yes/no) -> approved -> publish back/download, end


node 1: 
- read track
- clean title
- create zero statement
- split artist and song name, return -> fields: {"tracks", "artists"}
- combine with llm
    - setup ollama locally
    - define output shape with pydantic
    - prompt: system message + human message
    - adjust temperature
- return  title, genre, mood, palette, vibe based on tracklists and artists


node 2: (RAG + chromedb)
- turn vibe into query text
- embed
- search chroma
- list top 3 style rules
- state["styles"]


goal: reinforcement learning/other learning (like/dislike)


"classical art + trend"


exp:
class VibeOutput(BaseModel):
    title: str                 # "Late Night Vice City"
    mood: list[str]            # ["nostalgic", "neon", "moody"]
    genre: str                 # "synthwave"
    palette: list[str]         # ["#FF2E88", "#1B1B3A"]
    subject: str               # "retro sports car silhouette"  (no people, no names)


    **vector database (stores sentence embeddings: one vector per chunk, produced by a transformer and pooled into a single vector) and vector search:
    ** higher temp => more creative but follows rules less carefully

limitations:
 din analyze the songs or read the lyrics - need to be solved and lyrics are copyrighted, x scraping
 plan: scrape from yt comments but there are still noise on it
