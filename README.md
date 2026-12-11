ai generated playlist cover

langgraph:

if 
playlist_track == 0, end



elif 
fetch youtube music api -> read playlist -> 


langchain:
analyze vibe, generate title(llm node 1) -> retrive visual trends (rag+db node 2) -> 


generate cover 1:1 (image api+pillow title ->jpeg) -> review(yes/no) -> approved -> publish back/download, end



goal: reinforcement learning/other learning (like/dislike)

exp:
class VibeOutput(BaseModel):
    title: str                 # "Late Night Vice City"
    mood: list[str]            # ["nostalgic", "neon", "moody"]
    genre: str                 # "synthwave"
    palette: list[str]         # ["#FF2E88", "#1B1B3A"]
    subject: str               # "retro sports car silhouette"  (no people, no names)


    **vector database (stores sentence embeddings: one vector per chunk, produced by a transformer and pooled into a single vector) and vector search:


limitations:
 din analyze the songs or read the lyrics - need to be solved and lyrics are copyrighted, x scraping
 plan: scrape from yt comments but there are still noise on it