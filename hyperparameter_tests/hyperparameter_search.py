import json
import math
from pathlib import Path
from collections import defaultdict

import pandas as pd
import Stemmer
import statistics
from retriever import BM25, Dense_embed, reciprocal_rank_fusion

def text_length_stats(texts, unit="words"):
    """Mean, min, max and median length of a list of texts."""
    if unit == "words":
        lengths = [len(t.split()) for t in texts]
    else:
        lengths = [len(t) for t in texts]
    return {
        "n": len(lengths),
        "mean": round(statistics.mean(lengths), 1),
        "min": min(lengths),
        "max": max(lengths),
        "median": statistics.median(lengths),
    }


import matplotlib.pyplot as plt

def load_texts(folder: Path):
    with open(folder / "chunks.jsonl", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f if line.strip()]


def plot_corpus_lengths(corpora: dict, unit="words", path=None, log=False):
    """corpora: {"label": folder_with_chunks_jsonl, ...}"""
    data = []
    for folder in corpora.values():
        texts = load_texts(folder)
        data.append([len(t.split()) if unit == "words" else len(t) for t in texts])

    labels = [f"{name}\n(n={len(d)})" for name, d in zip(corpora, data)]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot(data, tick_labels=labels, showmeans=True)
    ax.set_ylabel(f"Document length ({unit})")
    ax.set_title("Document lengths per corpus")
    ax.grid(axis="y", alpha=0.3)
    if log:
        ax.set_yscale("log")
    fig.tight_layout()

    if path:
        fig.savefig(path, dpi=300)
    plt.show()

def read_config(local_dir, config):
    """Read all parquet files for one config (corpus / queries / qrels)."""
    files = sorted((local_dir / config).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def export_corpus(corpus, out_dir):
    """Write chunks.jsonl in the format BM25/Dense_embed expect.
    Official IDs kept, title + " " + text, no deduplication."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "chunks.jsonl"
    if path.exists():
        print("chunks.jsonl already exists, skipping export")
        return
    with open(path, "w", encoding="utf-8") as f:
        for row in corpus.to_dict("records"):
            title = str(row.get("title") or "").strip()
            text = str(row.get("text") or "").strip()
            f.write(json.dumps({
                "id": str(row["_id"]),
                "text": f"{title} {text}".strip(),
                "metadata": {"source": str(row["_id"])},
            }, ensure_ascii=False) + "\n")
    print(f"Wrote {len(corpus)} chunks -> {path}")


# --- metrics -----------------------------------------------------------
def ndcg_at_k(ranked, rels, k=10):
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0

def recall_at_k(ranked, rels, k):
    relevant = {d for d, s in rels.items() if s > 0}
    return len(relevant & set(ranked[:k])) / len(relevant)

def mrr_at_k(ranked, rels, k=10):
    for i, d in enumerate(ranked[:k]):
        if rels.get(d, 0) > 0:
            return 1 / (i + 1)
    return 0.0
import numpy as np
import matplotlib.pyplot as plt

def plot_percentiles(pos, neg, thr=None, path=None):
    pct = np.arange(0, 101)
    pos_q = np.percentile(pos, pct)
    neg_q = np.percentile(neg, pct)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left: score at each percentile
    ax1.plot(pct, pos_q, label=f"Relevant (n={len(pos)})", color="tab:green")
    ax1.plot(pct, neg_q, label=f"Non-relevant (n={len(neg)})", color="tab:red")
    for p in (5, 25, 50, 75, 95):
        ax1.axvline(p, color="grey", lw=0.5, alpha=0.4)
    if thr is not None:
        ax1.axhline(thr, color="black", ls="--", lw=1, label=f"Threshold = {thr:.3f}")
    ax1.set_xlabel("Percentile")
    ax1.set_ylabel("Cosine similarity")
    ax1.set_title("Score per percentile")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Right: effect of each possible threshold
    t = np.linspace(min(pos.min(), neg.min()), max(pos.max(), neg.max()), 300)
    kept_pos = [(pos >= x).mean() for x in t]
    removed_neg = [(neg < x).mean() for x in t]
    ax2.plot(t, kept_pos, label="Relevant kept", color="tab:green")
    ax2.plot(t, removed_neg, label="Non-relevant removed", color="tab:red")
    if thr is not None:
        ax2.axvline(thr, color="black", ls="--", lw=1)
    ax2.set_xlabel("Threshold (cosine similarity)")
    ax2.set_ylabel("Share")
    ax2.set_title("Effect of threshold")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=300)
    plt.show()

def main():
    base_dir = Path(__file__).resolve().parent.parent
    local_dir = base_dir / "DanFeverRetrieval"   # where you ran `hf download --local-dir`
    data_dir = base_dir / "db" / "danfever"

    corpus = read_config(local_dir, "corpus")
    queries = read_config(local_dir, "queries")
    qrels = read_config(local_dir, "qrels")
    print(len(corpus), "docs |", len(queries), "queries |", len(qrels), "qrel rows")
    print(corpus.columns.tolist(), queries.columns.tolist(), qrels.columns.tolist())

    export_corpus(corpus, data_dir)

    bm = BM25(data_dir, Stemmer.Stemmer("danish"), "da")
    dense = Dense_embed(data_dir, "intfloat/multilingual-e5-base")

    judgments = defaultdict(dict) # look-up dict for all querys with the relevant texts
    for r in qrels.to_dict("records"):
        judgments[str(r["query-id"])][str(r["corpus-id"])] = int(r["score"])

    # Query id to text
    qtext = {str(r["_id"]): r["text"] for r in queries.to_dict("records")}
    print(len(qtext.keys())) # Many queries does not have an answer - tune the lower bound to this

    # Get the querys only with at least one relevant doc
    cohort = [q for q, rels in judgments.items() if any(s > 0 for s in rels.values())]
    print("Primary cohort:", len(cohort), "queries")

    print("Corpus (words):", text_length_stats([c.text for c in bm.chunks]))
    print("Corpus (chars):", text_length_stats([c.text for c in bm.chunks], unit="chars"))
    #print("Queries (words):", text_length_stats([qtext[q] for q in cohort]))

    """
    data_dir = base_dir / "db" / "td1"
    bm = BM25(data_dir, Stemmer.Stemmer("danish"), "da")
    print("Corpus (words):", text_length_stats([c.text for c in bm.chunks]))
    print("Corpus (chars):", text_length_stats([c.text for c in bm.chunks], unit="chars"))
    data_dir = base_dir / "db" / "td2"
    bm = BM25(data_dir, Stemmer.Stemmer("danish"), "da")
    print("Corpus (words):", text_length_stats([c.text for c in bm.chunks]))
    print("Corpus (chars):", text_length_stats([c.text for c in bm.chunks], unit="chars"))    
    
    base_dir = Path(__file__).resolve().parent
    plot_corpus_lengths({
        "DanFEVER": base_dir / "db" / "danfever",
        "TD1": base_dir / "db" / "td1",
        "TD2": base_dir / "db" / "td2",
    }, path="corpus_lengths.png")

    import numpy as np

    pos, neg = [], []
    for qid in cohort:
        rels = judgments[qid]
        for c, s in dense.search(qtext[qid], k=20):
            (pos if rels.get(c.id, 0) > 0 else neg).append(s)

    pos, neg = np.array(pos), np.array(neg)
    print("relevant:     ", np.percentile(pos, [0, 5, 25, 50, 75, 95, 100]).round(3))
    print("non-relevant: ", np.percentile(neg, [0, 5, 25, 50, 75, 95, 100]).round(3))

    # Threshold that keeps 95% of the relevant hits
    thr = np.percentile(pos, 5)
    print(f"threshold={thr:.3f} | keeps 95% of relevant | "
        f"removes {np.mean(neg < thr):.0%} of non-relevant")
    pos, neg = np.array(pos), np.array(neg)
    thr = np.percentile(pos, 5)
    plot_percentiles(pos, neg, thr=thr, path="dense_score_percentiles.png")
    """    
        
    

    depth = 50
    scores = {name: defaultdict(list) for name in ("bm25", "dense", "hybrid")}

    for n, qid in enumerate(cohort, 1):
        q = qtext[qid]
        bm_ids = [c.id for c, _ in bm.search(q, k=depth)]
        dn_ids = [c.id for c, _ in dense.search(q, k=depth)]
        _, hy_ids = reciprocal_rank_fusion(bm_ids, dn_ids)

        rels = judgments[qid]
        for name, ranked in (("bm25", bm_ids), ("dense", dn_ids), ("hybrid", hy_ids)):
            scores[name]["nDCG@10"].append(ndcg_at_k(ranked, rels, 10))
            scores[name]["Recall@10"].append(recall_at_k(ranked, rels, 10))
            scores[name]["Recall@100"].append(recall_at_k(ranked, rels, 100))
            scores[name]["MRR@10"].append(mrr_at_k(ranked, rels, 10))

        if n % 500 == 0:
            print(f"{n}/{len(cohort)}")

    for name, m in scores.items():
        print(name, {k: round(sum(v) / len(v), 4) for k, v in m.items()})


if __name__ == "__main__":
    main()



"""
Tune k and b: retriever = bm25s.BM25(method="robertson", k1=1.5, b=0.75)



"""