
#Naive RAG: først index relevant data, hent information baseret på user-queries,
# og generer svar baseret på den indhentede information.

from __future__ import annotations  # so we can write "str | None" on older Python versions

import json
from dataclasses import dataclass
from pathlib import Path

import bm25s
import Stemmer

STEMMER = Stemmer.Stemmer("danish")
STOPWORDS = "da"  # bm25s' built-in Danish stopword list (from NLTK)


BASE_DIR = Path(__file__).resolve().parent
CORPUS_FILES = {
    "1": BASE_DIR / "db" / "td1" / "chunks.jsonl",
    "2": BASE_DIR / "db" / "td2" / "chunks.jsonl",
}


@dataclass
class Chunk:
    id: str
    text: str
    url: str


def load_chunks(path: Path) -> list[Chunk]:
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            data = json.loads(line)
            chunks.append(Chunk(data["id"], data["text"], data["metadata"]["source"]))
    return chunks


# lowercase, split into words, remove stopwords, stem
def tokenize(texts: list[str]):
    return bm25s.tokenize(texts, stopwords=STOPWORDS, stemmer=STEMMER, show_progress=False)



# Guideline index — one BM25 index per diabetes type ("Select corpus")

def build_indices(files: dict) -> dict:
    indices = {}
    for dtype, path in files.items():
        chunks = load_chunks(path)
        retriever = bm25s.BM25()
        retriever.index(tokenize([c.text for c in chunks]), show_progress=False)
        indices[dtype] = (retriever, chunks)
    return indices




def retrieve(indices: dict, query: str, dtype: str, k: int = 3) -> list:
    retriever, chunks = indices[dtype]
    k = min(k, len(chunks))  # bm25s gives an error if k is larger than the number of chunks

    ids, scores = retriever.retrieve(tokenize([query]), k=k, show_progress=False)
    # one row per query -> we only sent one query, so take row 0
    hits = []
    for i, score in zip(ids[0], scores[0]):
        if score > 0:                   # 0 = no words in common with the query
            hits.append((chunks[i], float(score)))
    return hits



# Query builder — one query per extracted item

@dataclass
class Item:
    kind: str                       # "medication" or "comorbidity"
    name: str                       # drug name or diagnosis
    start: str | None = None
    stop: str | None = None
    reason_stop: str | None = None
    note_ref: str = ""              # reference to the note in the record


def build_query(item: Item) -> str:
    query = item.name
    if item.kind == "medication" and item.reason_stop:
        query += f" {item.reason_stop}"
    return query


# Assessment — prompt for Qwen


def build_prompt(item: Item, hits: list) -> str:
    excerpts = ""
    for chunk, score in hits:
        excerpts += f"[{chunk.id}]\n{chunk.text}\n\n"

    return f"""Du er et støtteværktøj, ikke en beslutningstager.
Vurder om følgende element fra journalen stemmer overens med retningslinjerne.
Brug KUN de givne uddrag. Hvis uddragene ikke dækker elementet, svar "ikke_dækket".

Element: {item.kind} = {item.name}
Start: {item.start} | Stop: {item.stop} | Årsag til stop: {item.reason_stop}

Uddrag fra retningslinjer:
{excerpts}
Svar som JSON:
{{"vurdering": "i_overensstemmelse" | "afvigelse" | "ikke_dækket",
  "begrundelse": "...",
  "kilder": ["chunk-id", ...]}}"""


def call_llm(prompt: str) -> dict:
    # TODO: replace with the Qwen call 
    return {"vurdering": "ikke_dækket", "begrundelse": "LLM not connected yet", "kilder": []}




def check_item(indices: dict, item: Item, dtype: str, k: int = 3) -> dict:
    hits = retrieve(indices, build_query(item), dtype, k)

    if hits:
        result = call_llm(build_prompt(item, hits))
    else:
        # nothing retrieved -> no reason to ask the LLM
        result = {"vurdering": "ikke_dækket", "begrundelse": "Ingen relevante uddrag fundet", "kilder": []}

    return {
        "item": item.name,
        "note_ref": item.note_ref,
        "retrieved": [(chunk.id, round(score, 2), chunk.url) for chunk, score in hits],
        **result,
    }



# Retrieval evaluation

def recall_at_k(indices: dict, cases: list, k: int = 3) -> float:
    # cases = list of (item, diabetes_type, set of correct chunk ids)
    found = 0
    for item, dtype, relevant_ids in cases:
        retrieved_ids = {chunk.id for chunk, score in retrieve(indices, build_query(item), dtype, k)}
        if retrieved_ids & relevant_ids:    # at least one correct chunk in the top k
            found += 1
    return found / len(cases)



# Fake journal items: (item, diabetes type)
EXAMPLE_ITEMS = [
    # type 2
    (Item("medication", "metformin", start="2019-04", stop="2024-03",
          reason_stop="nedsat nyrefunktion eGFR 28", note_ref="note_2024-03-12"), "2"),
    (Item("medication", "empagliflozin", start="2022-09", note_ref="note_2022-09-20"), "2"),
    (Item("medication", "statin", start="2020-06", note_ref="note_2020-06-01"), "2"),
    (Item("comorbidity", "hjertesvigt", note_ref="note_2023-01-05"), "2"),
    (Item("comorbidity", "albuminuri", note_ref="note_2023-08-14"), "2"),
    # type 1
    (Item("medication", "insulinpumpe", start="2021-02", note_ref="note_2021-02-10"), "1"),
    (Item("comorbidity", "diabetisk ketoacidose", note_ref="note_2022-11-30"), "1"),
    (Item("comorbidity", "svær hypoglykæmi", note_ref="note_2024-05-02"), "1"),
]

TEST_CASES = []


if __name__ == "__main__":
    indices = build_indices(CORPUS_FILES)

    for item, dtype in EXAMPLE_ITEMS:
        # ensure_ascii=False makes æ, ø and å print correctly
        print(json.dumps(check_item(indices, item, dtype), ensure_ascii=False, indent=2))

    if TEST_CASES:
        print(f"\nRecall@3: {recall_at_k(indices, TEST_CASES):.2f}")














#Advanved RAG: laver mere strukturerede og semantisk meningsfulde datarepræsentationer,
# fremfor at bruge chunk metoden. Sliding windows tillader at overlappende chunks, 
# kan bibeholde context, og sikre at information der strækker sig over flere chunks
# ikke går tabt. 




#Jeg skal lave RAG. opsæt hydra fil måske, hvis det giver mening. Find ud af med stoyan om jeg eller han laver embedderen
#opsæt om vi skal have top-k retrieval eller om vi kan have et threshold med similarity score.
#RAG skal kunne håndtere forskellige typer af queries fra LLM, og returnere relevante informationer fra vector databasen.
#Jeg skal lave RAG som om Stoyan har lavet corpus
#Dokumenter implementeringen i implementeringsafsnittet
