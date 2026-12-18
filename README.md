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


Phase 1
"styles.jsonl card: genres + moods + text
        ↓
page_content = "synthwave, retrowave | nostalgic, neon, night | Neon grid horizon..."
        ↓ the librarian (nomic-embed-text) turns ONLY page_content into numbers
[0.12, -0.53, 0.88, ...]
        ↓
saved on the shelf: id + numbers + page_content + metadata"


Phase 2
vibe → query text "synthwave | nostalgic, neon | retro car"
        ↓ the same librarian turns the query into numbers
[0.10, -0.49, 0.91, ...]
        ↓ compared with every card's numbers on the shelf
        ↓ the 3 closest cards come back
read their metadata["rule"] → state["styles"]


page_content(numbers) + metadata(sticky note)
** turn each style card (genre, mood, text) into numbers and put the cards on my chroma shelf, with the rule saved as metadata
** then for each playlist, i turn the vibe into query and embed it with numbers, find the closest number and read their rules from the metadata


node 3:
node 5: generate_cover (Pillow, no AI yet)

background (placeholder for the real AI image later)
- convert palette hex → RGB numbers (hex_to_rgb)
    - "#FF2E88" → (255, 46, 136); int("FF", 16) reads base-16
- create a blank 1024×1024 canvas: Image.new("RGB", (1024, 1024))
- ImageDraw.Draw(img) = the "pen" that draws on the canvas
- vertical gradient: blend top colour → bottom colour line by line
    - t = y / SIZE → 0.0 at the top, 1.0 at the bottom
- add soft circles on a transparent RGBA layer, blur them (GaussianBlur)
    - RGBA = RGB + alpha (transparency: 0 invisible, 255 solid)
- alpha_composite → lay the transparent layer on the background
- kept in its own function (make_background) → swap for a real image API later without touching the rest

title overlay
- AI image models garble text → draw the title with Pillow instead (always spelled right)
- dark semi-transparent band over the bottom 25% → white text always readable, whatever the colours
    - matches the prompt rule "leave an empty area at the bottom for the title"
- textwrap.wrap(title.upper(), width=16)[:2] → max 2 lines
- font size depends on line count (90 for 1 line, 72 for 2)
- load_font: try Windows Arial Bold, then Mac, then Pillow's default (works on any computer)
- centre the text horizontally (textlength) and vertically inside the band (getbbox for line height)

save
- Path("outputs") / "cover.jpg" → builds the path correctly on Windows and Mac
- mkdir(exist_ok=True) → create the folder if missing, no error if it exists
- save as JPEG quality 90 → small file (well under the 2 MB limit), opens anywhere
- return {"cover_path": ...} → the next node knows where the file is
- outputs/ added to .gitignore (generated files don't go in Git)

checks
- opened the file (start outputs\cover.jpg): square? palette colours? title readable and centred?
- tested a long title → wraps to 2 lines
- random.seed(...) → same "random" picture each run (useful for testing)

lessons
- code handles exact things (colours, text, size); the AI handles creative things (the picture)
- separate the replaceable part (background) from the fixed part (title, saving)

choose React as frontend  (fullstack > notebook (streamlit))

frontend part
- create run_id make sure no overwrite image
- build api and test with react app/postman first
- build react with javascript
- run


click 👎 "warmer colours"
  REACT     review(false) → fetch POST /api/covers/a1b2c3d4/review  {"approved":false,"feedback":"warmer colours"}
  PROXY     Vite forwards it to localhost:8000
  FASTAPI   ReviewRequest validates the JSON → graph.invoke(Command(resume=...))
  GRAPH     human_review continues → route: retry → build_prompt → generate_cover → interrupt (paused)
  FASTAPI   job_view → {"stage":"review","attempt":2,"cover_url":"/outputs/a1b2c3d4/attempt_2.jpg",...}
  REACT     setJob(data) → page redraws → <img> loads attempt 2 through the proxy


run terminal 1: uvicorn api:app --reload --port 8000

run terminal 2: cd frontend
npm run dev

downloaded vite: files default created -> move original code to new code

-> improve the image generated. fine tuning? change model? flux schell from hugging face , testing... 
flux schell -> text to image model

probkem: llm guessing from names to build genre and title. use grounding to give llm facts from a music database (last.fm)

problem: system gave the wrong genre
root cause 1: llm guess the song names alone, it doesnt recognise other languages
root cause 2:


goal: reinforcement learning/other learning (like/dislike)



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
