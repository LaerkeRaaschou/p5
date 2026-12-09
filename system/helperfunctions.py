import io
import re
import json
from datetime import date
from pathlib import Path
from hydra.utils import instantiate
from dataclasses import asdict
 
import matplotlib
matplotlib.use("Agg")  # no GUI backend – needed when plotting inside a web server
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from labs import LAB_HISTORY, REFERENCE, labs_as_of, build_history
from retriever import Dense_embed, BM25, reciprocal_rank_fusion

BASE_DIR = Path(__file__).resolve().parent
DARK_BLUE = "#1f3a5f"
MUTED = "#6b7280"
RED = "#d64545"
TARGET = 53  # mmol/mol, typical treatment target for type 1

def load_sample(cfg, linker=None, cache=None):
    path = BASE_DIR / cfg.data.root / cfg.patient.path
    doc = json.loads(path.read_text(encoding="utf-8"))

    if linker is not None:
        key = (doc["patient_id"], max(n["date"] for n in doc["notes"]))
        if cache is None or key not in cache:
            entities = [asdict(e) for e in linker.behandl_patient_journal(doc)]
            if cache is not None:
                cache[key] = entities
        doc["entities"] = cache[key] if cache is not None else entities
    return doc

def get_patient(cfg, doc):
    return {
        "name": "Alberte Kaspers",
        "cpr": "170399-XXXX",
    }

def get_summary(cfg):
    return "Type 1 diabetes, diagnosed 2012. Stable on insulin pump."

# Journal lab code (NPU) -> test name used in labs.REFERENCE
NPU_MAP = {
    "NPU27300": "HbA1c",
    "NPU01566": "Cholesterol",
    "NPU01568": "LDL",
    "NPU01567": "HDL",
    "NPU04094": "Triglycerides",
    "NPU18016": "Creatinine",
    "DNK35302": "eGFR",
    "NPU19661": "UACR",
    "NPU03230": "Potassium",
    "NPU03429": "Sodium",
    "NPU02319": "Hemoglobin",
    "NPU01700": "Vitamin_B12",
}
TSH_CODE = "ASS00039"   # thyroid screening: TSH only given in result_text


def labs_from_journal(doc):
    """Build {date: {test: {'value', 'unit'}}} from the lab results in the journal notes."""
    history = {}
    for note in doc["notes"]:
        for lab in note.get("labs") or []:
            if lab["code"] == TSH_CODE and lab.get("result_text"):
                m = re.search(r"TSH\s*([\d.,]+)", lab["result_text"])
                if m:
                    history.setdefault(note["date"], {})["TSH"] = {
                        "value": float(m.group(1).replace(",", ".")), "unit": "mIU/L"}
                continue
            key = NPU_MAP.get(lab["code"])
            if key and lab.get("value") is not None:
                history.setdefault(note["date"], {})[key] = {"value": lab["value"], "unit": lab["unit"]}
    return history


def get_labs(cfg, doc, as_of=None):
    """Lab overview as of a date (ISO 'YYYY-MM-DD'); None = newest.
    Returns {'rows', 'dates', 'selected', 'older', 'newer', 'history'}."""
    return labs_as_of(labs_from_journal(doc), REFERENCE, as_of)


def plot_lab(hist, selected=None):
    """Draw one test's history as PNG bytes. hist = labs['history'][test]."""
    pts = [p for p in hist["points"] if p["value"] is not None]
    if not pts:
        return None
    xs = [date.fromisoformat(p["date"]) for p in pts]
    ys = [p["value"] for p in pts]

    fig, ax = plt.subplots(figsize=(6, 3), dpi=120)

    # Reference band / limit
    lo, hi = hist["low"], hist["high"]
    if lo is not None and hi is not None:
        ax.axhspan(lo, hi, color="#22c55e", alpha=0.12, label="Reference")
    elif hi is not None:
        ax.axhline(hi, color=RED, ls="--", lw=1, label=f"< {hi:g}")
    elif lo is not None:
        ax.axhline(lo, color=RED, ls="--", lw=1, label=f"> {lo:g}")

    ax.plot(xs, ys, color=DARK_BLUE, marker="o", lw=1.5)
    for p, x, y in zip(pts, xs, ys):
        if p["status"] in ("high", "low"):      # outside reference -> red dot
            ax.plot(x, y, "o", color=RED)
        if p["date"] == selected:               # ring around the selected date
            ax.plot(x, y, "o", ms=12, mfc="none", mec=DARK_BLUE, mew=2)

    ax.set_ylabel(hist["unit"] or "", color=MUTED)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)   # free memory - important in a long-running server
    return buf.getvalue()

def get_journal(doc):
    journal = doc['notes']
    return sorted(journal, key=lambda e: e["date"], reverse=True)

def load_retrievers(cfg, diabetes_type, device):
    bm = BM25(Path(cfg.retriever.datapath) / diabetes_type, instantiate(cfg.retriever.bm25.normalizer), cfg.retriever.bm25.stopwords)
    dense = Dense_embed(Path(cfg.retriever.datapath) / diabetes_type, cfg.retriever.dense.embedder, device)
    return bm, dense

def retrieve(cfg, query, bm, dense):
    results = []

    # Get top candidate ids
    bm_ids    = [c.id for c, s in bm.search(query, k=cfg.retriever.bm25.top) if s > cfg.retriever.bm25.threshold] # drop 0 scored as they dont carry information
    dense_ids = [c.id for c, s in dense.search(query, k=cfg.retriever.dense.top) if s > cfg.retriever.dense.threshold]

    # Sort hits based on rank between the two retrieval methods
    scored, ids = reciprocal_rank_fusion(bm_ids, dense_ids)
    by_id = {c.id: c for c in bm.chunks}
    return [(by_id[i], s) for i, s in scored[:cfg.retriever.finalk]] 

def length_of_summary(summary):
    return len(summary.split())


if __name__ == "__main__":
    print("hallo")