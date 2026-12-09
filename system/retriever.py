
from __future__ import annotations
from pathlib import Path
import os
import json
from dataclasses import dataclass

import bm25s
import Stemmer
import chromadb
from chromadb.utils import embedding_functions
from functools import lru_cache
import numpy as np
from collections import Counter, defaultdict

from bm25s.stopwords import STOPWORDS_DANISH

@dataclass
class Chunk:
    id: str
    text: str               # body only, for display
    url: str
    heading_path: str = ""  # e.g. "Type 1-diabetes mellitus > Diagnostik"

    @property
    def index_text(self):
        """What BM25 and the embeddings see: header + body (the header helps retrieval)."""
        return f"{self.heading_path}\n\n{self.text}" if self.heading_path else self.text


def load_chunks(base_dir) -> list[Chunk]:
    """Read chunks.jsonl and split the repeated header off the text."""
    chunks = []
    with open(Path(base_dir) / "chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            meta = data["metadata"]
            heading = meta.get("heading_path") or ""
            text = data["text"]
            if heading and text.startswith(heading):
                text = text[len(heading):].lstrip("\n")
            chunks.append(Chunk(data["id"], text, meta["source"], heading))
    return chunks

class BM25():
    def __init__(self, path, normalizer, stopwords):
        self.base_dir = path
        self.normalizer = normalizer
        self.stopwords = stopwords
        self.chunks = load_chunks(self.base_dir)

        if os.path.exists(self.base_dir / "bm25s_index"):
            self.retriever = self.load_idx()
        else:
            self.retriever = self.create_idx()

    def tokenize(self, texts: list[str], return_ids=True):
        return bm25s.tokenize(texts, stopwords=self.stopwords, stemmer=self.normalizer, return_ids=return_ids, show_progress=False)

    def build_indices(self) -> bm25s.BM25:
        retriever = bm25s.BM25()
        corpus = self.tokenize([c.index_text for c in self.chunks])
        retriever.index(corpus, show_progress=True)
        return retriever, corpus

    def save_idx(self, retriever: bm25s.BM25):
        # Saves the sparse matrix, the vocab, params and the corpus
        retriever.save(self.base_dir / "bm25s_index")

    def load_idx(self):
            return bm25s.BM25.load(self.base_dir / "bm25s_index")

    def create_idx(self):
        retriever, corpus = self.build_indices()
        self.save_idx(retriever)
        return self.load_idx()

    def search(self, query: str, k=5):
        q = self.tokenize([query], return_ids=False)             # strings -> mapped via the index's vocab
        doc_ids, scores = self.retriever.retrieve(q, k=k, show_progress=False)
        return [(self.chunks[i], float(s)) for i, s in zip(doc_ids[0], scores[0])]


class Dense_embed():
    def __init__(self, path, model, device, rebuild=False) -> None:
        self.base_dir = Path(path)
        self.name = self.base_dir.name
        self.chunks = load_chunks(self.base_dir)
        self.by_id = {c.id: c for c in self.chunks}
        self.embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model, device=device)
        self.client = chromadb.PersistentClient(path=str(self.base_dir / "chroma"))

        col = None if rebuild else self.load_db()
        self.collection = col if col is not None else self.build_db()

    def clean_meta(self, m):
        """Chroma metadata: only str/int/float/bool, no None."""
        out = {}
        for k, v in m.items():
            if v is None:
                continue
            if isinstance(v, (list, tuple)):
                v = ",".join(map(str, v))
            elif isinstance(v, dict):
                v = json.dumps(v, ensure_ascii=False)
            out[k] = v
        return out

    def load_db(self):
        """Return the existing collection, or None if it's missing/empty."""
        try:
            col = self.client.get_collection(self.name, embedding_function=self.embedder)
        except Exception:
            return None
        return col if col.count() > 0 else None

    def build_db(self, batch_size=64):
        """(Re)build the collection from chunks.jsonl; old collection is dropped first."""
        try:
            self.client.delete_collection(self.name)
        except Exception:
            pass  # did not exist yet

        col = self.client.create_collection(
            self.name,
            embedding_function=self.embedder,
            metadata={"hnsw:space": "cosine"},
        )
        for i in range(0, len(self.chunks), batch_size):
            batch = self.chunks[i:i + batch_size]
            col.add(
                ids=[c.id for c in batch],                                  
                documents=["passage: " + c.index_text for c in batch],
                metadatas=[{"source": c.url} for c in batch],
            )
        print(f"{self.name}: {len(self.chunks)} chunks -> {self.base_dir / 'chroma'}")
        return col

    def search(self, query: str, k=5, where=None):
        res = self.collection.query(
            query_texts=["query: " + query],
            n_results=k,
            where=where,
            include=["distances"],
        )
        # Look chunks up by id, so text/header come from chunks.jsonl (not Chroma metadata)
        return [
            (self.by_id[id_], 1 - dist)
            for id_, dist in zip(res["ids"][0], res["distances"][0])
            if id_ in self.by_id
        ]

# Not coded self, taken from src="https://gist.github.com/srcecde/eec6c5dda268f9a58473e1c14735c7bb.js"
def reciprocal_rank_fusion(*list_of_list_ranks_system, K=60):
    """
    Fuse rank from multiple IR systems using Reciprocal Rank Fusion.
    
    Args:
    * list_of_list_ranks_system: Ranked results from different IR system.
    K (int): A constant used in the RRF formula (default is 60).
    
    Returns:
    Tuple of list of sorted documents by score and sorted documents
    """
    # Dictionary to store RRF mapping
    rrf_map = defaultdict(float)

    # Calculate RRF score for each result in each list
    for rank_list in list_of_list_ranks_system:
        for rank, item in enumerate(rank_list, 1):
            rrf_map[item] += 1 / (rank + K)

    # Sort items based on their RRF scores in descending order
    sorted_items = sorted(rrf_map.items(), key=lambda x: x[1], reverse=True)

    # Return tuple of list of sorted documents by score and sorted documents
    return sorted_items, [item for item, score in sorted_items]

def retrieve(query, k, corpus_path, diabetes_type, normalizer, stopwords, candidates=20):
    bm = BM25(corpus_path[diabetes_type], normalizer, stopwords)
    dense = Dense_embed(corpus_path[diabetes_type], "intfloat/multilingual-e5-base")
    results = []

    # Get top candidate ids
    bm_ids    = [c.id for c, s in bm.search(query, k=candidates) if s > 0] # drop 0 scored as they dont carry information
    dense_ids = [c.id for c, s in dense.search(query, k=candidates) if s > 0.818]

    # Sort hits based on rank between the two retrieval methods
    scored, ids = reciprocal_rank_fusion(bm_ids, dense_ids)
    by_id = {c.id: c for c in bm.chunks}
    return [(by_id[i], s) for i, s in scored[:k]]



## EXTRA: find if stopwords removes all needed ##

def doc_freq(bm):
    r = bm.retriever
    df = np.diff(r.scores["indptr"])                  # number of chunks per token
    id2tok = {i: t for t, i in r.vocab_dict.items()}
    n = r.scores["num_docs"]
    return sorted(((id2tok[i], int(d), d / n) for i, d in enumerate(df)),
                  key=lambda x: -x[1])

def top_words(bm, n=40):
    tokens = bm.tokenize([c.text for c in bm.chunks], return_ids=False)
    return Counter(t for doc in tokens for t in doc).most_common(n)


def main():
    # variables
    base_dir = Path(__file__).resolve().parent
    diabetes_type = "1"
    corpus_path = {"1": base_dir / "db" / "td1",
                   "2": base_dir / "db" / "td2",}
    normalizer = Stemmer.Stemmer("danish")
    stopwords = "da"  # bm25s' built-in Danish stopword list (from NLTK)
    print(STOPWORDS_DANISH)

    result = retrieve("Hvor ofte skal blodsukkeret måles?", 3, corpus_path, diabetes_type, normalizer, stopwords)
    print(result)

    bm = BM25(corpus_path[diabetes_type], normalizer, stopwords)
    
    print("Most chunks:")
    for tok, d, frac in doc_freq(bm)[:40]:
        print(f"  {tok:20} {d:6}  {frac:.0%}")
    
    print("Most occurrences:")
    for tok, count in top_words(bm, 40):
        print(f"  {tok:20} {count:6}")

    
    

if __name__ == "__main__":
    main()