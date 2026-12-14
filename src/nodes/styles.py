import json
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from src import config

_db = None

#  node 2: styles
# [0.12, -0.53, 0.88, ... 768 numbers] 
def get_db():
    global _db
    if _db is None:                           # first call only
        _db = Chroma(collection_name="cover_styles",
                     embedding_function=OllamaEmbeddings(model=config.EMBED_MODEL),
                     persist_directory=config.CHROMA_DIR)
        if not _db.get(limit=1)["ids"]:
            build_index(_db)
    return _db


def build_index(db):
    # load the data
    rows = [json.loads(l) for l in open(config.STYLES_FILE, encoding="utf-8-sig") if l.strip()]

    # create page context and metadata for each row and add to the database
    if not rows:
        raise SystemExit("data/styles.jsonl is empty: did you save it?")
    docs = [Document(page_content=f"{r['genres']} | {r['moods']} | {r['text']}",
                     metadata={"type": r["type"], "genres": r["genres"], "rule": r["text"]})   # + type
            for r in rows]
    db.add_documents(docs, ids=[r["id"] for r in rows])
    print("indexed", len(docs), "styles")


# change to query and select the top 3 most similar styles for each query
# for query in ["synthwave | nostalgic, neon | retro car",
#               "lo-fi | calm, cozy | coffee cup",
#               "metal | aggressive | iron skull"]:
#     print("\nQUERY:", query)
#     for doc, score in db.similarity_search_with_score(query, k=3):
#         print(f"  {score:.3f}  {doc.metadata['genres']}  →  {doc.metadata['rule'][:50]}")

def retrieve_styles(state):
    db = get_db()
    v = state["vibe"]
    query = f"{v['genre']} | {', '.join(v['mood'])} | {v['subject']}"
    mode = state.get("art_mode", config.ART_MODE)       # the front end can override it later

    scenes = db.similarity_search(query, k=2, filter={"type": "scene"})
    styles = [f"SCENE IDEA: {d.metadata['rule']}" for d in scenes]

    art = []
    if mode == "art":
        art = db.similarity_search(query, k=1, filter={"type": "art"})
    elif mode == "auto":
        best = db.similarity_search(query, k=1)          # no filter: best match of ANY type
        if best and best[0].metadata["type"] == "art":
            art = best

    styles = [f"ART STYLE: {d.metadata['rule']}" for d in art] + styles
    print(f"mode={mode} | styles:", styles)
    return {"styles": styles}