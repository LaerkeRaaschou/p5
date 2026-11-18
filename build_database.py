"""Vector databases for the diabetes guidelines — one Chroma collection per diabetes type.

Build (after scraping with vector_db.py):
    python guideline_db.py build            # builds all
    python guideline_db.py build td2        # builds one

Search:
    python guideline_db.py search td1 "hvordan behandles ketoacidose?"

From other code:
    from guideline_db import build_db, search
    hits = search("td2", "behandlingsmål for HbA1c", k=5)
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "db" / "chroma"
MODEL_NAME = "intfloat/multilingual-e5-base"   # handles Danish; needs "passage: " / "query: " prefixes

# One entry per diabetes type -> one collection each
DATABASES = {
    "td1": {"collection": "dm1", "chunks": BASE_DIR / "db" / "td1" / "chunks.jsonl"},
    "td2": {"collection": "dm2", "chunks": BASE_DIR / "db" / "td2" / "chunks.jsonl"},
}


# ---------- shared resources (created once, reused) ----------

@lru_cache(maxsize=1)
def get_client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


@lru_cache(maxsize=1)
def get_embedding_function():
    # loading the model is slow, so do it only once per process
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)


def _config(db):
    if db not in DATABASES:
        raise ValueError(f"Unknown database '{db}'. Choose from: {', '.join(DATABASES)}")
    return DATABASES[db]


def get_collection(db):
    """Open an existing collection for a diabetes type (td1 / td2)."""
    return get_client().get_collection(
        _config(db)["collection"], embedding_function=get_embedding_function()
    )


# ---------- building ----------

def load_records(chunks_file):
    with open(chunks_file, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clean_meta(m):
    """Chroma metadata: no lists, no None."""
    m = {**m, "images": ",".join(m.get("images", []))}
    return {k: v for k, v in m.items() if v is not None}


def build_db(db, batch_size=64):
    """(Re)build the collection for one diabetes type from its chunks.jsonl.
    The old collection is dropped first, so stale chunks never survive a rebuild."""
    cfg = _config(db)
    records = load_records(cfg["chunks"])
    client = get_client()

    try:
        client.delete_collection(cfg["collection"])
    except Exception:
        pass   # did not exist yet

    col = client.create_collection(
        cfg["collection"],
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )

    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        col.add(
            ids=[r["id"] for r in batch],
            documents=["passage: " + r["text"] for r in batch],
            metadatas=[{**clean_meta(r["metadata"]), "text": r["text"]} for r in batch],
        )

    print(f"{db}: {len(records)} chunks -> collection '{cfg['collection']}'")
    return col


def build_all():
    for db in DATABASES:
        build_db(db)


# ---------- searching ----------

def search(db, query, k=5, where=None):
    """Search one diabetes type. Returns a list of hits (best first):
    {"id", "score", "heading_path", "text", "images", "source"}."""
    res = get_collection(db).query(
        query_texts=["query: " + query],
        n_results=k,
        where=where,
        include=["metadatas", "distances"],
    )
    hits = []
    for id_, m, dist in zip(res["ids"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "id": id_,
            "score": 1 - dist,                      # cosine similarity, higher is better
            "heading_path": m.get("heading_path"),
            "text": m.get("text"),
            "images": [p for p in m.get("images", "").split(",") if p],
            "source": m.get("source"),
        })
    return hits


def search_all(query, k=5):
    """Search every diabetes type and merge the results by score."""
    hits = []
    for db in DATABASES:
        hits += [{**h, "db": db} for h in search(db, query, k)]
    return sorted(hits, key=lambda h: h["score"], reverse=True)[:k]


def print_hits(hits, chars=200):
    for h in hits:
        print(f"{h['score']:.3f}  [{h.get('db', '')}] {h['heading_path']}")
        body = h["text"].split("\n\n", 1)[-1].replace("\n", " ")
        print(f"       {body[:chars]}{'…' if len(body) > chars else ''}\n")


"""Vector databases for the diabetes guidelines — one Chroma collection per diabetes type.

Usage from other code:
    from guideline_db import build_db, search
    build_all()                                   # after scraping with vector_db.py
    hits = search("td2", "behandlingsmål for HbA1c", k=5)
"""
import json
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "db" / "chroma"
MODEL_NAME = "intfloat/multilingual-e5-base"   # handles Danish; needs "passage: " / "query: " prefixes

# One entry per diabetes type -> one collection each
DATABASES = {
    "td1": {"collection": "dm1", "chunks": BASE_DIR / "db" / "td1" / "chunks.jsonl"},
    "td2": {"collection": "dm2", "chunks": BASE_DIR / "db" / "td2" / "chunks.jsonl"},
}


# ---------- shared resources (created once, reused) ----------

@lru_cache(maxsize=1)
def get_client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


@lru_cache(maxsize=1)
def get_embedding_function():
    # loading the model is slow, so do it only once per process
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)


def _config(db):
    if db not in DATABASES:
        raise ValueError(f"Unknown database '{db}'. Choose from: {', '.join(DATABASES)}")
    return DATABASES[db]


def get_collection(db):
    """Open an existing collection for a diabetes type (td1 / td2)."""
    return get_client().get_collection(
        _config(db)["collection"], embedding_function=get_embedding_function()
    )


# ---------- building ----------

def load_records(chunks_file):
    with open(chunks_file, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clean_meta(m):
    """Chroma metadata: no lists, no None."""
    m = {**m, "images": ",".join(m.get("images", []))}
    return {k: v for k, v in m.items() if v is not None}


def build_db(db, batch_size=64):
    """(Re)build the collection for one diabetes type from its chunks.jsonl.
    The old collection is dropped first, so stale chunks never survive a rebuild."""
    cfg = _config(db)
    records = load_records(cfg["chunks"])
    client = get_client()

    try:
        client.delete_collection(cfg["collection"])
    except Exception:
        pass   # did not exist yet

    col = client.create_collection(
        cfg["collection"],
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )

    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        col.add(
            ids=[r["id"] for r in batch],
            documents=["passage: " + r["text"] for r in batch],
            metadatas=[{**clean_meta(r["metadata"]), "text": r["text"]} for r in batch],
        )

    print(f"{db}: {len(records)} chunks -> collection '{cfg['collection']}'")
    return col


def build_all():
    for db in DATABASES:
        build_db(db)


# ---------- searching ----------

def search(db, query, k=5, where=None):
    """Search one diabetes type. Returns a list of hits (best first):
    {"id", "score", "heading_path", "text", "images", "source"}."""
    res = get_collection(db).query(
        query_texts=["query: " + query],
        n_results=k,
        where=where,
        include=["metadatas", "distances"],
    )
    hits = []
    for id_, m, dist in zip(res["ids"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "id": id_,
            "score": 1 - dist,                      # cosine similarity, higher is better
            "heading_path": m.get("heading_path"),
            "text": m.get("text"),
            "images": [p for p in m.get("images", "").split(",") if p],
            "source": m.get("source"),
        })
    return hits


def search_all(query, k=5):
    """Search every diabetes type and merge the results by score."""
    hits = []
    for db in DATABASES:
        hits += [{**h, "db": db} for h in search(db, query, k)]
    return sorted(hits, key=lambda h: h["score"], reverse=True)[:k]


def print_hits(hits, chars=200):
    for h in hits:
        print(f"{h['score']:.3f}  [{h.get('db', '')}] {h['heading_path']}")
        body = h["text"].split("\n\n", 1)[-1].replace("\n", " ")
        print(f"       {body[:chars]}{'…' if len(body) > chars else ''}\n")


# ---------- run directly ----------

if __name__ == "__main__":
    #build_all()                 # run after re-scraping
    #build_db("td2")             # or rebuild just one

    print_hits(search("td1", "hvordan behandles ketoacidose?"))
    print_hits(search("td2", "behandlingsmål for HbA1c", k=3))
    print_hits(search_all("hvor ofte skal patienten til kontrol?"))