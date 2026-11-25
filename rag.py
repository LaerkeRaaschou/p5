
#Naive RAG: først index relevant data, hent information baseret på user-queries,
# og generer svar baseret på den indhentede information.

import json
import re
from pathlib import Path
from string import Template

import bm25s
import Stemmer
from typer import prompt

import prompts

from inference import load_llm, request_llm

STEMMER = Stemmer.Stemmer("danish")
STOPWORDS = "da"  # bm25s' built-in Danish stopword list (from NLTK)


BASE_DIR = Path(__file__).resolve().parent
CORPUS_FILES = {
    "1": BASE_DIR / "db" / "td1" / "chunks.jsonl",
    "2": BASE_DIR / "db" / "td2" / "chunks.jsonl",
}

PATIENTS_FILE = BASE_DIR / "data" / "data-analysis" / "patients.jsonl"

DTYPE = {"T1D": "1", "T2D": "2"}

_llm = None


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# lowercase, split into words, remove stopwords, stem
def tokenize(texts):
    return bm25s.tokenize(texts, stopwords=STOPWORDS, stemmer=STEMMER, show_progress=False)



# Guideline index — one BM25 index per diabetes type ("Select corpus")

def build_indices():
    indices = {}
    for dtype, path in CORPUS_FILES.items():
        chunks = load_jsonl(path)
        texts = []
        for chunk in chunks:
            texts.append(chunk["text"])

        retriever = bm25s.BM25()
        retriever.index(tokenize(texts), show_progress=False)
        indices[dtype] = (retriever, chunks)
    return indices



def retrieve(indices, query, dtype, k=3):
    retriever, chunks = indices[dtype]
    k = min(k, len(chunks))  # bm25s gives an error if k is larger than the number of chunks


    ids, scores = retriever.retrieve(tokenize([query]), k=k, show_progress=False)
   
    # one row per query -> we only sent one query, so take row 0
    hits = []
    for i, score in zip(ids[0], scores[0]): # row 0 = our single query
        if score > 0:                   # 0 = no words in common with the query
            hits.append((chunks[i], float(score)))
    return hits


# Query builder 

def extract(note):
    text = note["text"]
    treatment = text.partition("Aktuel behandling:")[2].split("\n\n")[0].strip()
    hba1c = re.findall(r"HbA1c\D*?(\d+(?:,\d+)?)", text)
    return treatment, hba1c


def build_queries(treatment, hba1c):
    queries = {}
    if treatment:
        queries["behandling"] = re.sub(r"\b\d+(?:[.,]\d+)?\b", " ", treatment)  # numbers are noise
    if hba1c:
        queries["hba1c"] = "HbA1c behandlingsmål"
    return queries


def retrieve_for_note(indices, treatment, hba1c, dtype, k=3):
    hits = []
    seen = set()
    for query in build_queries(treatment, hba1c).values():
        for chunk, score in retrieve(indices, query, dtype, k):
            if chunk["id"] not in seen:  # skip chunks we already have
                seen.add(chunk["id"])
                hits.append((chunk, score))
    return hits




# Assessment — prompt for Qwen
def build_prompt(treatment, hba1c, hits):
    excerpts = ""
    for chunk, score in hits:
        excerpts += Template(prompts.EXCERPT).substitute(chunk_id=chunk["id"], chunk_text=chunk["text"])

    return Template(prompts.CHECK_NOTE).substitute(
        treatment=treatment or "ikke angivet",
        hba1c=", ".join(hba1c) or "ikke angivet",
        excerpts=excerpts,
    )



def call_llm(prompt):
    global _llm
    if _llm is None:
        _llm = load_llm("Qwen/Qwen3.5-9B")
    tokenizer, model = _llm
    answer = request_llm(model, tokenizer, prompt)

    answer = answer.split("</think>")[-1]  
    start = answer.find("{")
    end = answer.rfind("}")
    if start == -1 or end == -1:
        return {"vurdering": "fejl", "begrundelse": "LLM svarede ikke med JSON", "rå_svar": answer}
    return json.loads(answer[start:end + 1])



def check_note(indices, note, dtype):
    treatment, hba1c = extract(note)
    hits = retrieve_for_note(indices, treatment, hba1c, dtype)

    if hits:
        result = call_llm(build_prompt(treatment, hba1c, hits))
    else:
        result = {"vurdering": "ikke_dækket", "begrundelse": "Ingen relevante uddrag fundet", "kilder": []}

    result["note"] = f'{note["note_id"]} ({note["date"]})'
    result["hba1c"] = hba1c
    result["retrieved"] = [chunk["id"] for chunk, score in hits]
    return result


TEST_CASES = [
    ("HbA1c behandlingsmål", "1", {"dm1-007"}),
    ]


# Retrieval evaluation

def hitrate_at_k(indices, k=3):
    found = 0
    for query, dtype, correct_ids in TEST_CASES:
        for chunk, score in retrieve(indices, query, dtype, k):
            if chunk["id"] in correct_ids:
                found += 1
                break  # one correct chunk is enough
    return found / len(TEST_CASES)



if __name__ == "__main__":
    indices = build_indices()
    patients = load_jsonl(PATIENTS_FILE)

    USE_LLM = False  # set to False to just retrieve relevant guideline chunks

    patient = patients[0]
    dtype = DTYPE[patient["diabetes_type"]]


  # find the latest annual review
    note = None
    for n in patient["notes"]:
        if n["is_annual_review"]:
            note = n
    if note is None:
        raise SystemExit("Patienten har ingen årskontrol")

    if USE_LLM:
        print(json.dumps(check_note(indices, note, dtype), ensure_ascii=False, indent=2))
    else:
        treatment, hba1c = extract(note)
        for label, query in build_queries(treatment, hba1c).items():
            print(f"\n=== {label}: {query.strip()[:80]} ===")
            for chunk, score in retrieve(indices, query, dtype, k=5):
                print(f"\n[{score:.2f}] {chunk['id']}  {chunk['metadata']['source']}")
                print(chunk["text"][:300])

    print(f"\nHit rate@3: {hitrate_at_k(indices):.2f}")

