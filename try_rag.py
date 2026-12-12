import json
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

# [0.12, -0.53, 0.88, ... 768 numbers] 
emb = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma(collection_name="cover_styles", embedding_function=emb,
            persist_directory="chroma_db")

# load the data
rows = [json.loads(line) for line in open("data/styles.jsonl", encoding="utf-8") if line.strip()]
print("loaded", len(rows), "styles")

# create page context and metadata for each row and add to the database
docs = [Document(page_content=f"{r['genres']} | {r['moods']} | {r['text']}",
                 metadata={"genres": r["genres"], "rule": r["text"]})
        for r in rows]
db.add_documents(docs, ids=[r["id"] for r in rows])
print("in database:", len(db.get()["ids"]))

# change to query and select the top 3 most similar styles for each query
for query in ["synthwave | nostalgic, neon | retro car",
              "lo-fi | calm, cozy | coffee cup",
              "metal | aggressive | iron skull"]:
    print("\nQUERY:", query)
    for doc, score in db.similarity_search_with_score(query, k=3):
        print(f"  {score:.3f}  {doc.metadata['genres']}  →  {doc.metadata['rule'][:50]}")