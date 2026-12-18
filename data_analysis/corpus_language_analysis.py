"""Compute Self-BLEU and sentence-wise fuzzy similarity on the synthetic patient corpus."""

import difflib
import heapq
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

OUT_DIR = Path(__file__).resolve().parent
DATA_PATH = OUT_DIR.parent / "data" / "complete_set.jsonl"

# Danish medical abbreviations whose trailing period should not split sentences
ABBREV_RE = re.compile(
    r"\b(pt|dgl|ca|sv\.t|mhp|pga|bl\.a|bilat|dxt|sin|inj|tbl|kl|evt|obs|"
    r"konf|f\.eks|ifm|inkl|mdr|hø|ve|iv|im|s\.c|p\.o|pct|mg|mmol|mol|pmol|"
    r"nmol|µmol|ie|ml|kg|cm|mmhg|jan|feb|mar|apr|jun|jul|aug|sep|okt|nov|dec)\.",
    re.IGNORECASE,
)

# Group annual-review headings into five canonical sections
SECTION_RULES = [
    ("1_anamnese", re.compile(r"^(siden sidst|anamnese|aktuelt og siden|forløb siden)", re.I)),
    ("2_behandling", re.compile(r"^(aktuel behandling|aktuel medicin|medicin|behandling)", re.I)),
    ("3_objektivt", re.compile(r"^(objektiv|komplikation|fodstatus|øjenstatus)", re.I)),
    ("4_biokemi", re.compile(r"^(glykæmisk|biokemi|paraklinik|laboratorie|årsprøver)", re.I)),
    ("5_vurdering_plan", re.compile(r"^(vurdering|konklusion|plan|sammenfatning)", re.I)),
]

SECTION_LABELS = {
    "1_anamnese": "1. Siden sidst (Anamnese)",
    "2_behandling": "2. Aktuel behandling",
    "3_objektivt": "3. Objektivt & komplikationer",
    "4_biokemi": "4. Biokemi & årsprøver",
    "5_vurdering_plan": "5. Vurdering og plan",
    "inter_annual": "Inter-annual contacts",
}


def mask_numbers(text: str) -> str:
    """Replace dates, lab values, doses, and numeric ranges with <NUM>."""
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "<NUM>", text)
    return re.sub(r"\b\d+(?:[.,:/\u2013-]\d+)*\b", "<NUM>", text)


def tokenize(text: str, mask_nums: bool = False) -> list[str]:
    if mask_nums:
        text = mask_numbers(text)
    return [w.lower() for w in re.findall(r"<num>|[a-zæøåA-ZÆØÅ0-9]+", text)]


def split_sentences(text: str) -> list[str]:
    """Split a Danish clinical note into sentences with at least four words."""
    out = []
    for line in text.split("\n"):
        line = re.sub(r"^(?:[-\u2022*]|\d+[.)])\s*", "", line.strip())
        if not line or (line.endswith(":") and len(line.split()) <= 6):
            continue
        if line.isupper() and len(line.split()) <= 6:
            continue
        safe = ABBREV_RE.sub(lambda m: m.group(1) + "<DOT>", line)
        safe = re.sub(r"\b(\d+)\.\s+(?=[a-zæøå])", r"\1<DOT> ", safe)
        for part in re.split(r"(?<=[.!?])\s+(?=[A-ZÆØÅ0-9])", safe):
            sent = part.replace("<DOT>", ".").strip()
            if len(sent.split()) >= 4:
                out.append(sent)
    return out


def parse_sections(text: str) -> dict[str, str]:
    """Assign lines of an annual review note to the five canonical sections."""
    sections = defaultdict(list)
    current = None
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        matched = None
        rest = ""
        if ":" in line:
            head, after = line.split(":", 1)
            if len(head.split()) <= 6:
                for key, pat in SECTION_RULES:
                    if pat.search(head.strip()):
                        matched = key
                        rest = after.strip()
                        break
        if matched:
            current = matched
            if rest:
                sections[current].append(rest)
        elif current:
            sections[current].append(line)
    return {k: "\n".join(v) for k, v in sections.items() if v}


def compute_self_bleu(texts: list[str], mask_nums: bool = False) -> dict[str, float]:
    """Compute corpus Self-BLEU-2, 3, and 4 on a 0-100 scale."""
    docs = [d for d in (tokenize(t, mask_nums) for t in texts) if len(d) >= 4]
    if len(docs) < 2:
        return {"sb2": 0.0, "sb3": 0.0, "sb4": 0.0}

    # Keep the two highest counts per n-gram so each document can exclude itself
    doc_ngrams = {}
    top2 = {}
    for n in range(1, 5):
        doc_ngrams[n] = [
            Counter(tuple(d[i : i + n]) for i in range(len(d) - n + 1))
            for d in docs
        ]
        best = defaultdict(lambda: [0, 0])
        for c in doc_ngrams[n]:
            for ng, cnt in c.items():
                if cnt > best[ng][0]:
                    best[ng] = [cnt, best[ng][0]]
                elif cnt > best[ng][1]:
                    best[ng][1] = cnt
        top2[n] = best

    scores = {2: [], 3: [], 4: []}
    for i in range(len(docs)):
        precisions = []
        for n in range(1, 5):
            hyp = doc_ngrams[n][i]
            total = sum(hyp.values())
            clipped = sum(
                min(cnt, top2[n][ng][1] if cnt == top2[n][ng][0] else top2[n][ng][0])
                for ng, cnt in hyp.items()
            )
            prec = (clipped + 1.0) / (total + 1.0) if clipped == 0 else clipped / total
            precisions.append(prec)
        for k in (2, 3, 4):
            geo_mean = math.exp(sum(math.log(p) for p in precisions[:k]) / k)
            scores[k].append(100.0 * geo_mean)

    return {f"sb{k}": round(statistics.mean(scores[k]), 1) for k in (2, 3, 4)}


def fuzzy_ratio(a: str, b: str) -> float:
    """Character-level similarity ratio on a 0-100 scale."""
    return 100.0 * difflib.SequenceMatcher(None, a, b).ratio()


def summarize_fuzzy(records: list[dict]) -> dict:
    raw = [r["raw"] for r in records]
    msk = [r["masked"] for r in records]
    return {
        "n": len(records),
        "raw_mean": round(statistics.mean(raw), 1),
        "raw_sd": round(statistics.stdev(raw), 1) if len(raw) > 1 else 0.0,
        "pct_raw_ge_85": round(100.0 * sum(v >= 85.0 for v in raw) / len(raw), 1),
        "masked_mean": round(statistics.mean(msk), 1),
        "pct_masked_ge_85": round(100.0 * sum(v >= 85.0 for v in msk) / len(msk), 1),
    }


def inter_patient_fuzzy(sents_by_sec: dict[str, list[dict]], sample_per_sec: int = 100) -> list[dict]:
    """Match sampled sentences against sentences from other patients in the same section."""
    rng = random.Random(42)
    results = []
    for sec, pool in sents_by_sec.items():
        sample = rng.sample(pool, min(sample_per_sec, len(pool)))
        for src in sample:
            sw = src["words"]
            pid = src["pid"]
            # Shortlist top 5 candidates by word Jaccard before running SequenceMatcher
            scored = []
            for cand in pool:
                if cand["pid"] == pid:
                    continue
                shared = len(sw & cand["words"])
                if shared:
                    jaccard = shared / (len(sw) + len(cand["words"]) - shared)
                    scored.append((jaccard, cand))
            top_cands = [c for _, c in heapq.nlargest(5, scored, key=lambda x: x[0])]

            best_msk = 0.0
            best_cand = None
            for cand in top_cands:
                score = fuzzy_ratio(src["masked"], cand["masked"])
                if score > best_msk:
                    best_msk = score
                    best_cand = cand

            best_raw = fuzzy_ratio(src["raw"], best_cand["raw"]) if best_cand else 0.0
            results.append({
                "section": sec,
                "raw": round(best_raw, 1),
                "masked": round(best_msk, 1),
            })
    return results


def intra_patient_fuzzy(patients: list[dict], sents_by_note_sec: dict) -> list[dict]:
    """Match each annual-review sentence against the same patient's previous annual review."""
    annual_secs = ["1_anamnese", "2_behandling", "3_objektivt", "4_biokemi", "5_vurdering_plan"]
    results = []
    for p in patients:
        annuals = [n["note_id"] for n in p["notes"] if n.get("is_annual_review")]
        for prev_id, curr_id in zip(annuals, annuals[1:]):
            for sec in annual_secs:
                prev_s = sents_by_note_sec.get((prev_id, sec), [])
                curr_s = sents_by_note_sec.get((curr_id, sec), [])
                if not prev_s or not curr_s:
                    continue
                for s_c in curr_s:
                    best_msk = 0.0
                    best_prev = None
                    for s_p in prev_s:
                        if not (s_c["words"] & s_p["words"]):
                            continue
                        score = fuzzy_ratio(s_c["masked"], s_p["masked"])
                        if score > best_msk:
                            best_msk = score
                            best_prev = s_p
                    best_raw = fuzzy_ratio(s_c["raw"], best_prev["raw"]) if best_prev else 0.0
                    results.append({
                        "section": sec,
                        "raw": round(best_raw, 1),
                        "masked": round(best_msk, 1),
                    })
    return results


def save_figures(sb_res: dict, inter_recs: list[dict], intra_recs: list[dict], sec_fuzzy: dict) -> None:
    keys = ["1_anamnese", "5_vurdering_plan", "inter_annual", "2_behandling", "3_objektivt", "4_biokemi"]
    short = [
        "1. Anamnese\n(Siden sidst)",
        "5. Vurdering\n& plan",
        "Inter-annual\ncontacts",
        "2. Aktuel\nbehandling",
        "3. Objektivt &\nkomplikationer",
        "4. Biokemi &\nårsprøver",
    ]
    x = np.arange(len(keys))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    b1 = ax.bar(
        x - w / 2,
        [sb_res[k]["raw"]["sb4"] for k in keys],
        w,
        label="Raw text Self-BLEU-4",
        color="#1f77b4",
        alpha=0.88,
    )
    b2 = ax.bar(
        x + w / 2,
        [sb_res[k]["masked"]["sb4"] for k in keys],
        w,
        label="<NUM>-masked Self-BLEU-4",
        color="#ff7f0e",
        alpha=0.88,
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.3,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.axvline(2.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(1.0, 106, "Free-text narratives (diverse)", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(4.0, 106, "Structured checklists (formulaic)", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Self-BLEU-4 score (lower = more diverse)")
    ax.set_title("Corpus Diversity by Note Section (Self-BLEU-4)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "corpus_self_bleu_by_section.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    inter_raw = [r["raw"] for r in inter_recs]
    inter_msk = [r["masked"] for r in inter_recs]
    intra_raw = [r["raw"] for r in intra_recs]
    bins = np.linspace(20, 100, 33)

    ax1.hist(
        inter_raw,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#1f77b4",
        label=f"Inter-patient Raw (mean {statistics.mean(inter_raw):.1f}%)",
    )
    ax1.hist(
        inter_msk,
        bins=bins,
        density=True,
        alpha=0.45,
        color="#ff7f0e",
        label=f"Inter-patient <NUM> (mean {statistics.mean(inter_msk):.1f}%)",
    )
    ax1.hist(
        intra_raw,
        bins=bins,
        density=True,
        histtype="step",
        lw=1.8,
        color="#2ca02c",
        label=f"Intra-patient $t\\to t{{+}}1$ (mean {statistics.mean(intra_raw):.1f}%)",
    )
    ax1.axvline(85.0, color="#d62728", linestyle="--", lw=1.2, label="Near-duplicate threshold (85%)")
    ax1.set_xlabel("Nearest-neighbor FuzzyWuzzy ratio (%)")
    ax1.set_ylabel("Probability density")
    ax1.set_title("A. Sentence-Wise FuzzyWuzzy Distributions")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, loc="upper left", fontsize=8)

    order = ["inter_annual", "5_vurdering_plan", "1_anamnese", "4_biokemi", "3_objektivt", "2_behandling"]
    y = np.arange(len(order))
    h = 0.36
    inter_means = [sec_fuzzy[k]["inter"]["raw_mean"] for k in order]
    intra_means = [
        sec_fuzzy[k]["intra"]["raw_mean"] if "intra" in sec_fuzzy[k] else 0.0
        for k in order
    ]

    bars_inter = ax2.barh(y - h / 2, inter_means, h, color="#1f77b4", alpha=0.85, label="Inter-patient (Raw)")
    bars_intra = ax2.barh(
        y + h / 2,
        intra_means,
        h,
        color="#2ca02c",
        alpha=0.80,
        label="Intra-patient $t\\to t{{+}}1$ (Raw)",
    )
    for bar in list(bars_inter) + list(bars_intra):
        val = bar.get_width()
        if val > 0:
            ax2.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=7.5)

    ax2.axvline(85.0, color="#d62728", linestyle="--", lw=1.1, alpha=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([SECTION_LABELS[k] for k in order], fontsize=8.5)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Mean sentence FuzzyWuzzy ratio (%)")
    ax2.set_title("B. Mean Sentence Similarity by Section")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "corpus_fuzzy_similarity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with open(DATA_PATH, encoding="utf-8") as f:
        patients = [json.loads(line) for line in f if line.strip()]

    all_notes = [n for p in patients for n in p["notes"]]
    annual_notes = [n for n in all_notes if n.get("is_annual_review")]
    inter_notes = [n for n in all_notes if not n.get("is_annual_review")]
    print(
        f"Loaded {len(patients)} patients | {len(all_notes)} notes "
        f"({len(annual_notes)} annual reviews, {len(inter_notes)} inter-annual notes)."
    )

    sec_texts = defaultdict(list)
    sents_by_sec = defaultdict(list)
    sents_by_note_sec = defaultdict(list)
    all_sents = []

    for p in patients:
        pid = p["patient_id"]
        for note in p["notes"]:
            nid = note["note_id"]
            if note.get("is_annual_review"):
                pairs = parse_sections(note["text"]).items()
            else:
                pairs = [("inter_annual", note["text"])]
            for sec, txt in pairs:
                sec_texts[sec].append(txt)
                for s in split_sentences(txt):
                    s_msk = mask_numbers(s).lower()
                    obj = {
                        "pid": pid,
                        "section": sec,
                        "raw": s.lower(),
                        "masked": s_msk,
                        "words": set(re.findall(r"<num>|[a-zæøå]{2,}", s_msk)),
                    }
                    all_sents.append(obj)
                    sents_by_sec[sec].append(obj)
                    sents_by_note_sec[(nid, sec)].append(obj)

    print(f"Extracted {len(all_sents):,} sentences (>= 4 words).\n")

    subsets = [
        ("all_notes", "All corpus notes", [n["text"] for n in all_notes]),
        ("annual_reviews", "Annual reviews (all)", [n["text"] for n in annual_notes]),
    ] + [(k, SECTION_LABELS[k], sec_texts[k]) for k in SECTION_LABELS]

    sb_res = {}
    print(f"{'Subset / Section':32} {'Docs':>5} | {'Raw SB-2':>8} {'Raw SB-3':>8} {'Raw SB-4':>8} | {'<NUM> SB-4':>10}")
    print("-" * 82)
    for k, label, texts in subsets:
        r_sb = compute_self_bleu(texts, False)
        m_sb = compute_self_bleu(texts, True)
        sb_res[k] = {"n_docs": len(texts), "raw": r_sb, "masked": m_sb}
        print(f"{label:32} {len(texts):5d} | {r_sb['sb2']:8.1f} {r_sb['sb3']:8.1f} {r_sb['sb4']:8.1f} | {m_sb['sb4']:10.1f}")

    inter_recs = inter_patient_fuzzy(sents_by_sec, sample_per_sec=100)
    intra_recs = intra_patient_fuzzy(patients, sents_by_note_sec)
    inter_all = summarize_fuzzy(inter_recs)
    intra_all = summarize_fuzzy(intra_recs)

    raw_pids = defaultdict(set)
    msk_pids = defaultdict(set)
    for s in all_sents:
        raw_pids[s["raw"]].add(s["pid"])
        msk_pids[s["masked"]].add(s["pid"])
    pct_dup_raw = round(100.0 * sum(len(raw_pids[s["raw"]]) > 1 for s in all_sents) / len(all_sents), 1)
    pct_dup_msk = round(100.0 * sum(len(msk_pids[s["masked"]]) > 1 for s in all_sents) / len(all_sents), 1)

    print(f"\nExact cross-patient duplicate sentences: {pct_dup_raw}% (raw) | {pct_dup_msk}% (<NUM>-masked)")
    print(
        f"Inter-patient FuzzyWuzzy (n={inter_all['n']}): Raw={inter_all['raw_mean']} +/- {inter_all['raw_sd']}% "
        f"(>=85%: {inter_all['pct_raw_ge_85']}%) | <NUM>={inter_all['masked_mean']}%"
    )
    print(
        f"Intra-patient t->t+1    (n={intra_all['n']}): Raw={intra_all['raw_mean']} +/- {intra_all['raw_sd']}% "
        f"(>=85%: {intra_all['pct_raw_ge_85']}%) | <NUM>={intra_all['masked_mean']}%\n"
    )

    sec_fuzzy = {}
    print(f"{'Section':32} | {'Inter Raw':>10} {'Inter >=85%':>12} {'Inter <NUM>':>12} | {'Intra Raw':>10} {'Intra >=85%':>12}")
    print("-" * 98)
    for k in SECTION_LABELS:
        sec_fuzzy[k] = {"inter": summarize_fuzzy([r for r in inter_recs if r["section"] == k])}
        sub_intra = [r for r in intra_recs if r["section"] == k]
        if sub_intra:
            sec_fuzzy[k]["intra"] = summarize_fuzzy(sub_intra)
            i_raw = f"{sec_fuzzy[k]['intra']['raw_mean']:.1f}%"
            i_85 = f"{sec_fuzzy[k]['intra']['pct_raw_ge_85']:.1f}%"
        else:
            i_raw = "N/A"
            i_85 = "N/A"
        si = sec_fuzzy[k]["inter"]
        print(
            f"{SECTION_LABELS[k]:32} | {si['raw_mean']:9.1f}% {si['pct_raw_ge_85']:11.1f}% "
            f"{si['masked_mean']:11.1f}% | {i_raw:>10} {i_85:>12}"
        )

    save_figures(sb_res, inter_recs, intra_recs, sec_fuzzy)
    metrics = {
        "self_bleu": sb_res,
        "fuzzy_matching": {
            "exact_dup_raw_pct": pct_dup_raw,
            "exact_dup_masked_pct": pct_dup_msk,
            "inter_overall": inter_all,
            "intra_overall": intra_all,
            "by_section": sec_fuzzy,
        },
    }
    with open(OUT_DIR / "corpus_language_metrics.json", "w", encoding="utf-8") as jf:
        json.dump(metrics, jf, ensure_ascii=False, indent=2)
    print("\nSaved: corpus_self_bleu_by_section.png, corpus_fuzzy_similarity.png, corpus_language_metrics.json")


if __name__ == "__main__":
    main()
