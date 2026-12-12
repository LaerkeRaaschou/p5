import io
import json
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from hydra.utils import instantiate
from dataclasses import asdict
 
import matplotlib
matplotlib.use("Agg")  # no GUI backend – needed when plotting inside a web server
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from labs import PLAUSIBLE, labs_as_of, reference_for_sex, text_lab_entries, validate_visit_labs
from retriever import Dense_embed, BM25, reciprocal_rank_fusion

BASE_DIR = Path(__file__).resolve().parent
DARK_BLUE = "#1f3a5f"
MUTED = "#6b7280"
RED = "#d64545"
TARGET = 53  # mmol/mol, typical treatment target for type 1

def index_patients(cfg):
    """{file name without .json: path} for every journal in data/ and data/patient/.
    The URL uses the file name: data/patient/3.json -> /patient/3, data/sample.json -> /patient/sample.
    Only names found here can be opened - no file paths come from the browser."""
    root = BASE_DIR / cfg.data.root
    folders = [root, root / cfg.data.get("patients", "patient")]
    index = {}
    for folder in folders:
        for path in sorted(folder.glob("*.json")):
            index.setdefault(path.stem, path)       # same name in both folders: data/ wins
    return index


def load_sample(cfg, linker=None, cache=None):
    """The default patient from cfg.patient.path."""
    return load_patient(BASE_DIR / cfg.data.root / cfg.patient.path, linker, cache)


def add_runtime_fields(doc):
    """Add fields the code needs, in memory only - the JSON file is never changed.
    - note_id per note: <patient_id>_N01, _N02 ... in date order. Stable as long as the
      file is unchanged, so the model can cite notes and the citations can be checked.
    - diabetes_type and sex copied up from patient_profile, for code that reads doc["sex"]."""
    notes = sorted(doc.get("journal") or [], key=lambda n: n["date"])   # stable: same-day notes keep file order
    for i, note in enumerate(notes, start=1):
        note.setdefault("note_id", f'{doc["patient_id"]}_N{i:02d}')
    profile = doc.get("patient_profile") or {}
    doc.setdefault("diabetes_type", profile.get("diabetes_type"))
    doc.setdefault("sex", profile.get("sex"))
    return doc


def load_patient(path, linker=None, cache=None):
    """Load one patient journal; add ontology entities when a linker is given."""
    doc = add_runtime_fields(json.loads(Path(path).read_text(encoding="utf-8")))

    if linker is not None:
        key = (doc["patient_id"], max(n["date"] for n in doc["journal"]))
        if cache is None or key not in cache:
            entities = [asdict(e) for e in linker.behandl_patient_journal(doc)]
            if cache is not None:
                cache[key] = entities
        doc["entities"] = cache[key] if cache is not None else entities
    return doc

def get_patient(cfg, doc):
    """Header info. The synthetic journals have no name/CPR, so fall back to the patient id."""
    return {
        "name": doc.get("name") or doc["patient_id"],
        "cpr": doc.get("cpr") or "XXXXXX-XXXX",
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


def _lab_entries(note):
    """Yield (test, value, unit) for every mappable lab result in one note."""
    for code, lab in (note.get("labs") or {}).items():
        value = lab.get("value")
        if code == TSH_CODE:
            if isinstance(value, (int, float)):
                yield "TSH", value, lab.get("unit")
            elif isinstance(value, str):                       # e.g. "Normal" - look for a TSH number in the text
                yield from (entry for entry in text_lab_entries(value) if entry[0] == "TSH")
        elif code in NPU_MAP and isinstance(value, (int, float)):
            yield NPU_MAP[code], value, lab.get("unit")


def journal_lab_visits(doc):
    """Return each note's text and structured measurements in date order."""
    return [(note["date"], note.get("journal_text") or "", list(_lab_entries(note)))
            for note in sorted(doc["journal"], key=lambda n: n["date"])]


def labs_from_journal(doc, visits=None):
    """Keep the last result per date and test along with its source measurement."""
    if visits is None:
        visits = journal_lab_visits(doc)
    history = {}
    for date, _, entries in visits:
        for index, (test, value, unit) in enumerate(entries):
            history.setdefault(date, {})[test] = {
                "value": value, "unit": unit, "measurement": (date, index),
            }
    return history


def get_labs(cfg, doc, as_of=None):
    """Lab overview as of a date (ISO 'YYYY-MM-DD'); None = newest.
    Returns {'rows', 'dates', 'selected', 'older', 'newer', 'history'}."""
    visits = journal_lab_visits(doc)
    reference = reference_for_sex(doc.get("sex"))
    history = labs_from_journal(doc, visits)
    overview = labs_as_of(history, reference, as_of)
    warnings = {}
    for flag in validate_visit_labs(visits, reference):
        status = flag["status"]
        detail = flag["detail"]
        if status == "conflict_detected":
            value = f'{flag["value"]} {flag["unit"]}'
            compared = flag["compared_values"]
            if flag["source"] == "free text":
                detail = f"Free text: {value} · Lab result: {compared}"
            else:
                detail = f"Lab result: {value} · Other result on the same date: {compared}"
        elif status == "review_required":
            lo, hi = PLAUSIBLE[flag["test"]]
            unit = reference[flag["test"]]["unit"]
            detail = f"{detail} · Plausible range: {lo:g}–{hi:g} {unit}"
        for measurement in flag.get("measurements", []):
            details = warnings.setdefault(measurement, {}).setdefault(status, [])
            if detail not in details:
                details.append(detail)

    for row in overview["rows"]:
        entry = history.get(row["date"], {}).get(row["test"], {})
        row["warnings"] = warnings.get(entry.get("measurement"), {})
    return overview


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
    journal = doc['journal']
    return sorted(journal, key=lambda e: e["date"], reverse=True)

def load_retrievers(cfg, diabetes_type, device):
    bm = BM25(Path(cfg.retriever.datapath) / diabetes_type, instantiate(cfg.retriever.bm25.normalizer), cfg.retriever.bm25.stopwords)
    dense = Dense_embed(Path(cfg.retriever.datapath) / diabetes_type, cfg.retriever.dense.embedder, device)
    return bm, dense

@contextmanager
def timed(timings, name):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = timings.get(name, 0) + (time.perf_counter() - start) * 1000


def retrieve(cfg, query, bm, dense, timings=None):
    if timings is None:
        timings = {}

    # Get top candidate ids
    with timed(timings, "bm25"):
        bm_ids = [c.id for c, s in bm.search(query, k=cfg.retriever.bm25.top) if s > cfg.retriever.bm25.threshold]
    with timed(timings, "dense"):
        dense_ids = [c.id for c, s in dense.search(query, k=cfg.retriever.dense.top) if s > cfg.retriever.dense.threshold]

    # Sort hits based on rank between the two retrieval methods
    with timed(timings, "rank_fusion"):
        scored, _ = reciprocal_rank_fusion(bm_ids, dense_ids)
        by_id = {c.id: c for c in bm.chunks}
        results = [(by_id[i], s) for i, s in scored[:cfg.retriever.finalk]]
    return results

def length_of_summary(summary):
    return len(summary.split())


if __name__ == "__main__":
    print("hallo")
