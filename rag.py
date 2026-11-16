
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


# 1. Corpus (Each chunk is one JSONL line with id, text, diabetes_type ("1" or "2"), source, section and url.)

@dataclass
class Chunk:
    id: str
    text: str
    diabetes_type: str
    source: str
    section: str = ""
    url: str = ""


# Corpus placeholders for testing the pipeline

MOCK_CORPUS = [
    Chunk("mock-dt2-001", "Metformin er førstevalg ved type 2-diabetes, medmindre der er kontraindikationer som nedsat nyrefunktion.", "2", "MOCK T2D behandling", "Glukosesænkende behandling"),
    Chunk("mock-dt2-002", "Ved type 2-diabetes og hjertesvigt eller iskæmisk hjertesygdom bør SGLT2-hæmmer eller GLP-1-analog overvejes.", "2", "MOCK T2D behandling", "Kardiovaskulær sygdom"),
    Chunk("mock-dt2-003", "Ved eGFR under 30 skal metformin seponeres. Dosis reduceres ved eGFR mellem 30 og 45.", "2", "MOCK T2D behandling", "Nyrefunktion"),
     Chunk("mock-dt2-004", "Statinbehandling anbefales til de fleste patienter med diabetes over 40 år for at reducere kardiovaskulær risiko.", "2", "MOCK lipider", "Lipidsænkende behandling"),
    Chunk("mock-dt2-005", "Blodtryksmål ved diabetes er under 130/80 mmHg. ACE-hæmmer eller ARB er førstevalg ved albuminuri.", "2", "MOCK blodtryk", "Hypertension"),
    Chunk("mock-dt1-001", "Patienter med type 1-diabetes behandles med basal-bolus insulin eller insulinpumpe.", "1", "MOCK T1D behandling", "Insulinbehandling"),
]


def load_corpus(path: str | None = None) -> list[Chunk]:
    # No file given (or file not found) -> use the mock corpus
    if path is None or not Path(path).exists():
        return MOCK_CORPUS

    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":          
                continue
            data = json.loads(line)         # one line -> one dict
            chunks.append(Chunk(**data))    # dict -> Chunk (keys must match the field names)
    return chunks

# lowercase, split into words, remove stopwords, stem
def tokenize(texts: list[str]):
    return bm25s.tokenize(texts, stopwords=STOPWORDS, stemmer=STEMMER, show_progress=False)


# 2. Guideline index — one BM25 index per diabetes type ("Select corpus")

def build_indices(chunks: list[Chunk]) -> dict:
    indices = {}
    for dtype in ["1", "2"]:
        # keep only the chunks for this diabetes type
        subset = []
        for c in chunks:
            if c.diabetes_type == dtype:
                subset.append(c)

        texts = [c.text for c in subset]
        retriever = bm25s.BM25()
        retriever.index(tokenize(texts), show_progress=False)

        indices[dtype] = (retriever, subset)
    return indices


def retrieve(indices: dict, query: str, dtype: str, k: int = 3) -> list:
    retriever, subset = indices[dtype]
    k = min(k, len(subset))  # bm25s gives an error if k is larger than the number of chunks

    ids, scores = retriever.retrieve(tokenize([query]), k=k, show_progress=False)
    # ids and scores have one row per query -> we only sent one query, so take row 0
    ids = ids[0]
    scores = scores[0]

    hits = []
    for i in range(len(ids)):
        chunk = subset[ids[i]]          # position -> actual chunk
        score = float(scores[i])
        if score > 0:                   # 0 = no words in common with the query
            hits.append((chunk, score))
    return hits


# 3. Query builder — one query per extracted item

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
        query = query + " seponering " + item.reason_stop
    return query


# 4. Assessment — prompt for Qwen

def build_prompt(item: Item, hits: list) -> str:
    excerpts = ""
    for chunk, score in hits:
        excerpts += f"[{chunk.id}] ({chunk.source} – {chunk.section})\n{chunk.text}\n\n"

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
    # TODO: replace with the Qwen call (e.g. Ollama / vLLM / transformers).
    return {"vurdering": "ikke_dækket", "begrundelse": "LLM not connected yet", "kilder": []}


def check_item(indices: dict, item: Item, diabetes_type: str, k: int = 3) -> dict:
    query = build_query(item)
    hits = retrieve(indices, query, diabetes_type, k)

    if hits:
        prompt = build_prompt(item, hits)
        result = call_llm(prompt)
    else:
        # nothing retrieved -> no reason to ask the LLM
        result = {"vurdering": "ikke_dækket", "begrundelse": "Ingen relevante uddrag fundet", "kilder": []}

    retrieved = []
    for chunk, score in hits:
        retrieved.append((chunk.id, round(score, 2)))

    return {
        "item": item.name,
        "note_ref": item.note_ref,
        "retrieved": retrieved,
        "vurdering": result["vurdering"],
        "begrundelse": result["begrundelse"],
        "kilder": result["kilder"],
    }


# 5. Retrieval evaluation

def recall_at_k(indices: dict, cases: list, k: int = 3) -> float:
    # cases = list of (item, diabetes_type, set of correct chunk ids)
    found = 0
    for item, dtype, relevant_ids in cases:
        hits = retrieve(indices, build_query(item), dtype, k)
        retrieved_ids = [chunk.id for chunk, score in hits]

        # did at least one correct chunk show up in the top k?
        for chunk_id in retrieved_ids:
            if chunk_id in relevant_ids:
                found += 1
                break
    return found / len(cases)


if __name__ == "__main__":
    indices = build_indices(load_corpus())  # pass "corpus.jsonl" when the real corpus is ready

    items = [
        Item("medication", "metformin", start="2019", stop="2024", reason_stop="nedsat nyrefunktion eGFR", note_ref="note_2024-03-12"),
        Item("comorbidity", "hjertesvigt", note_ref="note_2023-01-05"),
        Item("medication", "statin", start="2020", note_ref="note_2020-06-01"),
    ]
    for it in items:
        print(json.dumps(check_item(indices, it, "2"), ensure_ascii=False, indent=2)) #ensure_ascii=False makes æ, ø and å print correctly.

    test_cases = [
        (items[0], "2", {"mock-dt2-003"}),
        (items[1], "2", {"mock-dt2-002"}),
        (items[2], "2", {"mock-dt2-004"}),
    ]
    print(f"\nRecall@3: {recall_at_k(indices, test_cases):.2f}")














#Advanved RAG: laver mere strukturerede og semantisk meningsfulde datarepræsentationer,
# fremfor at bruge chunk metoden. Sliding windows tillader at overlappende chunks, 
# kan bibeholde context, og sikre at information der strækker sig over flere chunks
# ikke går tabt. 




#Jeg skal lave RAG. opsæt hydra fil måske, hvis det giver mening. Find ud af med stoyan om jeg eller han laver embedderen
#opsæt om vi skal have top-k retrieval eller om vi kan have et threshold med similarity score.
#RAG skal kunne håndtere forskellige typer af queries fra LLM, og returnere relevante informationer fra vector databasen.
#Jeg skal lave RAG som om Stoyan har lavet corpus
#Dokumenter implementeringen i implementeringsafsnittet
