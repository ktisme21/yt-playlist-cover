# 🎵 AI Generated Playlist Cover

A LangGraph agent that turns a playlist into an original cover image.
It reads the tracklist from a YouTube / YouTube Music playlist link (or a pasted list), looks up the real genre online, works out the vibe with an LLM,
retrieves matching visual styles from a vector database (RAG), generates the image locally,
and lets you approve or reject it with feedback before you download it.

Everything runs locally: LLMs through **Ollama**, images through **SDXL-Turbo** on the GPU.

---

## Architecture

```
YouTube playlist link (or pasted tracklist)
            │
                         ┌──────────────── LangGraph ────────────────┐
START → fetch_tracks ──[playlist_track == 0]──→ END
            │
            ▼
       lookup_tags        online genre lookup (iTunes Search API) → majority vote
            │
            ▼
       analyze_vibe       LLM node 1: title, mood, subject (genre + colours set by code)
            │
            ▼
       retrieve_styles    RAG + ChromaDB: 1 art style (optional) + 2 scene ideas
            │
            ▼
   ┌──→ build_prompt      LLM node 2: one short image prompt, uses all past feedback
   │        │
   │        ▼
   │   generate_cover     image model 1:1 (SDXL-Turbo) + Pillow title → JPEG
   │        │
   │        ▼
   │   human_review       interrupt(): 👍 approve / 👎 reject + feedback
   │        │
   └── 👎 (attempts < 3) ─┤
                          ├── 👍 → save_final → download → END
                          └── 👎 (3 attempts used) → give_up → END
```

Original plan (my notes):
```
langgraph:
if playlist_track == 0, end
elif fetch youtube music api -> read playlist ->

langchain:
analyze vibe, generate title (llm node 1) -> retrieve visual trends (rag+db node 2) ->

generate cover 1:1 (image api + pillow title -> jpeg) -> review (yes/no) -> approved -> publish back/download, end
```
What changed from the plan: the playlist is read with the YouTube Data API (a pasted tracklist also works),,
an online genre lookup node was added before the vibe, and the result is downloaded instead of
published back to YouTube Music.

## Tech stack

| Part | Tools |
|---|---|
| Agent / orchestration | LangGraph (StateGraph, conditional edges, `interrupt`, MemorySaver checkpointer) |
| LLM calls | LangChain + Ollama (`llama3.2`), Pydantic structured output |
| Genre grounding | iTunes Search API (free, no key) |
| Playlist input | YouTube Data API v3 (`playlistItems.list`, API key) |
| RAG | ChromaDB + `nomic-embed-text` embeddings, `data/styles.jsonl` (51 style cards) |
| Image | SDXL-Turbo via `diffusers` on an RTX 5070 Ti, Pillow for the title |
| Back end | FastAPI |
| Front end | React (Vite) |

## How to run

You need: Python venv, Ollama, Node.js, an NVIDIA GPU for real images (or `IMAGE_PROVIDER = "mock"`).
**YouTube API key (free):**
1. console.cloud.google.com → create a project → APIs & Services → Library → enable **YouTube Data API v3**
2. Credentials → Create credentials → **API key** (choose **Public data**), and restrict it to YouTube Data API v3
3. Create a `.env` file in the project root:
   ```
   YOUTUBE_API_KEY=your_key_here
   ```
   `.env` is in `.gitignore`, so the key never goes to GitHub.

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

**Terminal 1: back end** (project root, venv active)
```powershell
uvicorn api:app --port 8000
```
Don't use `--reload` while generating images: saving any Python file restarts the server,
kills the running job and reloads the image model.

**Terminal 2: front end**
```powershell
cd frontend
npm run dev
```
Open http://localhost:5173. Make sure Ollama is running.

Terminal-only version: `python cli.py` (reads `tracks.txt`).

Settings in `src/config.py`: `IMAGE_PROVIDER` (`"local"` / `"mock"`), `IMAGE_MODEL`, `TITLE_MODE`,
`ART_MODE` (`"auto"` / `"art"` / `"none"`), `MAX_ATTEMPTS`, `MAX_LOOKUPS`.

---

## How it works

### Node 1: fetch_tracks + analyze_vibe

- read track
  - from a playlist link: YouTube Data API → song titles, 50 per page (`nextPageToken`)
  - YouTube Music songs: title "Nightcall" + channel "Kavinsky - Topic" → "Kavinsky - Nightcall"
  - or from a pasted tracklist (backup when there's no key / no internet)
- clean title (regex removes `(Official Video)`, `[4K]`, `(Lyrics)`…)
- create zero statement: if the playlist has 0 tracks → END (conditional edge)
- split artist and song name, return → fields: `{"tracks", "artists"}`
  - collaborations are split too: `"Usher feat. Lil Jon & Ludacris"` → `Usher`, `Lil Jon`, `Ludacris`
  - artist names are kept only to strip them out of the image prompt later
- online genre lookup (`lookup_tags` node): each track is searched on the iTunes Search API,
  results are counted and the most common genre wins (majority vote)
- combine with llm
  - set up Ollama locally
  - define output shape with Pydantic (`VibeOutput`)
  - prompt: system message + human message (tracklist + online genre)
  - adjust temperature
  - validate the answer in code and retry with feedback if it breaks a rule
- return title, genre, mood, colours, subject (the vibe) based on tracklists and artists
  - **genre is set by code** from the online lookup, not by the LLM
  - **colours are set by code** from a genre → colour map (`GENRE_COLOURS`)

```python
class VibeOutput(BaseModel):
    title: str          # "Late Night Vice City"
    mood: list[str]     # ["nostalgic", "neon", "moody"]
    genre: str          # "synthwave"   (overwritten by the online genre)
    colours: list[str]  # ["hot pink", "midnight blue"]   (was: palette ["#FF2E88", "#1B1B3A"])
    subject: str        # "retro sports car"  (no people, no names)
```

### Node 2: retrieve_styles (RAG + ChromaDB)

- turn vibe into query text
- embed
- search chroma
- list top style rules: 1 art style (if `ART_MODE` allows) + 2 scene ideas, using metadata filters
- `state["styles"]`

**Phase 1: filling the shelf (done once)**
```
styles.jsonl card: genres + moods + text
        ↓
page_content = "synthwave, retrowave | nostalgic, neon, night | Neon grid horizon..."
        ↓ the librarian (nomic-embed-text) turns ONLY page_content into numbers
[0.12, -0.53, 0.88, ...]
        ↓
saved on the shelf: id + numbers + page_content + metadata
```

**Phase 2: searching (every playlist)**
```
vibe → query text "synthwave | nostalgic, neon | retro car"
        ↓ the same librarian turns the query into numbers
[0.10, -0.49, 0.91, ...]
        ↓ compared with every card's numbers on the shelf
        ↓ the closest cards come back
read their metadata["rule"] → state["styles"]
```

- page_content (numbers) + metadata (sticky note)
- turn each style card (genre, mood, text) into numbers and put the cards on my Chroma shelf, with the rule saved as metadata
- then for each playlist, turn the vibe into a query, embed it, find the closest numbers and read their rules from the metadata
- each card has a `type`: `scene` (what is in the picture) or `art` (how it is painted: Baroque, Rococo, Ukiyo-e, Pop Art, Batik…)
- `chroma_db/` is generated from `styles.jsonl`: after editing the file, delete `chroma_db/` so it rebuilds

### Node 3: build_prompt (LLM node 2)

- combines vibe + retrieved styles + **all earlier feedback** into one image prompt
- structured output (`ImagePrompt`) → only the prompt comes back, no chatty introduction
- 30–50 words, hard limit in code: SDXL-Turbo only reads ~77 tokens
- essentials first: `"Cartoon illustration, no text, no people. ..."`
- `remove_names()` strips any artist name the LLM lets through
- counts the attempt (counters change in nodes, never in edges)

### Node 4: generate_cover (image model + Pillow)

background
- real image: SDXL-Turbo, 2 steps, 512×512 → upscaled to 1024×1024, loaded once and kept on the GPU
- mock mode (no AI, for development): colour words → RGB (`name_to_rgb`, Pillow `ImageColor`)
  - (first version: palette hex → RGB numbers with `hex_to_rgb`: `"#FF2E88"` → `(255, 46, 136)`; `int("FF", 16)` reads base-16)
- create a blank 1024×1024 canvas: `Image.new("RGB", (1024, 1024))`
- `ImageDraw.Draw(img)` = the "pen" that draws on the canvas
- vertical gradient: blend top colour → bottom colour line by line
  - `t = y / SIZE` → 0.0 at the top, 1.0 at the bottom
- add soft circles on a transparent RGBA layer, blur them (GaussianBlur)
  - RGBA = RGB + alpha (transparency: 0 invisible, 255 solid)
- `alpha_composite` → lay the transparent layer on the background
- kept in its own function (`generate_image`) → swap the image model without touching the rest

title overlay
- AI image models garble text → draw the title with Pillow instead (always spelled right)
- dark semi-transparent band over the bottom 25% → white text always readable, whatever the colours
  - matches the prompt rule "leave an empty area at the bottom for the title"
- `textwrap.wrap(title.upper(), width=16)[:2]` → max 2 lines
- font size depends on line count (90 for 1 line, 72 for 2)
- `load_font`: try Windows Arial Bold, then Mac, then Pillow's default (works on any computer)
- centre the text horizontally (`textlength`) and vertically inside the band (`getbbox` for line height)

save
- `outputs/<run_id>/attempt_N.jpg` → each job has its own folder, nothing is overwritten
- `mkdir(parents=True, exist_ok=True)` → create the folder if missing, no error if it exists
- save as JPEG quality 90 → small file (well under 2 MB), opens anywhere
- return `{"cover_path": ...}` → the next node knows where the file is
- `outputs/` added to `.gitignore` (generated files don't go in Git)

checks
- opened the file: square? colours from the genre? title readable and centred?
- tested a long title → wraps to 2 lines
- `random.seed(...)` / fixed seed → same picture each run (useful for testing)

lessons
- code handles exact things (colours, text, size); the AI handles creative things (the picture)
- separate the replaceable part (image model) from the fixed part (title, saving)

### Node 5: human_review (human in the loop)

- `interrupt()` pauses the graph and shows the cover; the MemorySaver checkpointer stores the paused state
- `thread_id` = the ticket number of the job, used to resume the right one
- 👍 → `save_final` → `final_cover.jpg` → download
- 👎 + feedback → back to `build_prompt`; feedback is **appended** (`Annotated[list, operator.add]`), so every attempt remembers all earlier complaints
- after `MAX_ATTEMPTS` (3) rejections → `give_up`: a rejected cover is never saved as final

### Front end

Chose React as front end (full stack > notebook / Streamlit).

frontend part
- create `run_id` to make sure no image is overwritten
- build the API (FastAPI) and test it with the `/docs` page / Postman first
- build React with JavaScript (Vite)
- run

Request flow, e.g. click 👎 "warmer colours":
```
REACT     review(false) → fetch POST /api/covers/a1b2c3d4/review  {"approved":false,"feedback":"warmer colours"}
PROXY     Vite forwards it to localhost:8000
FASTAPI   ReviewRequest validates the JSON → graph.invoke(Command(resume=...))
GRAPH     human_review continues → route: retry → build_prompt → generate_cover → interrupt (paused)
FASTAPI   job_view → {"stage":"review","attempt":2,"cover_url":"/outputs/a1b2c3d4/attempt_2.jpg",...}
REACT     setJob(data) → page redraws → <img> loads attempt 2 through the proxy
```

API endpoints: `POST /api/covers` (start), `GET /api/covers/{id}` (status), `POST /api/covers/{id}/review` (approve / reject).

Setup note: created the Vite project with `npm create vite` (it generates `package.json`, `index.html`,
`main.jsx`), then moved my original `App.jsx`, `App.css` and `vite.config.js` into the new project.

---

## Problems solved (development log)

### Improving the generated image
- the first covers were blurry blobs because no image model was used (Pillow placeholder only)
- fine-tuning? Not needed: the fix was plugging in a real text-to-image model
- tried **FLUX.1-schnell** (text-to-image model from Hugging Face, gated: needs an account + token)
  - good quality, but on 16 GB VRAM it needs CPU offload → too slow
- switched to **SDXL-Turbo**: fits fully on the GPU, 1–4 steps, much faster; Pillow draws the title
- prompts were cut off at SDXL's 77-token limit (the "no text, no people" ending was lost)
  → structured output, 30–50 words, essentials first

### The system gave the wrong genre
problem: the LLM was guessing the genre and title from the song names alone.
fix: use **grounding**: give the LLM facts from a music database.
- first tried Last.fm (listener tags), then switched to the **iTunes Search API** (no key, no account)

root causes:
1. the LLM guessed from the song names alone; a small 3B model doesn't recognise many songs,
   especially in other languages (e.g. J-pop came out as "indie folk")
2. the lookup node existed but was not connected in `graph.py`, so it never ran
3. the online genres were never sent to the LLM (missing from the human message)
4. an image instruction ("classical style") in the vibe prompt leaked into the genre/mood

fix in the end:
- lookup each track → majority vote (one wrong match, e.g. a karaoke cover, is outvoted)
- send the genre to the LLM (so title and mood fit) **and** set it in code (so it can't be rewritten)
- rule: **facts come from data, creative work comes from the LLM**

### Other fixes
- **same title every time**: the model copied the example in the `Field` description → removed examples, banned overused words
- **every palette started with `#FF2E88`**: the model copied the hex example → replaced the hex palette with genre-based colour words
- **hex codes in the image prompt**: image models don't understand hex and it wastes tokens → colour words only
- **chatty prompt** ("I'm not sure I can fulfill the request…") → structured output
- **"Tyler, The Creator" split at the comma** → known edge case in artist splitting
- **server restarted mid-generation** → don't run uvicorn with `--reload` while generating

---

## Notes / concepts

- **vector database**: stores sentence embeddings (one vector per chunk, produced by a transformer
  and pooled into a single vector) and does vector search (finds the closest vectors to a query)
- **higher temperature** → more creative but follows rules less carefully
- **examples in prompts and `Field` descriptions are the strongest instruction**: small models copy them
- **grounding**: give the LLM real data instead of relying on its memory
- **validation + retry**: check LLM output in code, send the problems back, try again
- **human in the loop**: `interrupt()` + checkpointer + `Command(resume=...)`


## Limitations

- doesn't analyse the songs or read the lyrics: lyrics are copyrighted, and no scraping
  - plan: use YouTube comments as extra signal, but there is still noise in them
  - (if done: through the official YouTube Data API, not scraping)
- the genre depends on the database's labels (e.g. Imagine Dragons = "Alternative", not "pop rock")
- mixed playlists with no clear majority genre get whichever genre comes first
- the small LLM (3B) sometimes needs several retries to follow the output format
- each request waits until the cover is ready (no background jobs yet)
- paused jobs live in memory: restarting the server clears them
- only public or unlisted playlists can be read (private playlists would need Google sign-in / OAuth)

## Future work

- goal: learn from likes / dislikes
  - now: feedback is added to the next prompt within one job (no training)
  - next: save every 👍/👎 with its prompt and image as a dataset → later preference tuning
    (e.g. a LoRA on approved covers, or ranking prompts by approval rate)
- vision-model auto-check before human review (random text, people, mood mismatch)
- art-style dropdown in the React app (`ART_MODE`)
- bigger vibe model (e.g. `qwen2.5:7b`) to reduce retries
- background jobs + progress updates instead of waiting
- automated tests (pytest with fake LLMs)