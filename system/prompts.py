"""Prompt building for the CDSS.

The prompt texts live as Jinja2 templates in prompt/:
    system.j2       system prompt (rules 1-6)
    summary.j2      step 3.b - longitudinal summary
    extract_problems.j2  step 3.c - problem list (JSON) used as retrieval queries
    retrieval_query.j2   step 3.c - query built in code from one item (strategy B, no LLM)
    check_item.j2   step 4  - guideline check of one extracted item
    _patient.j2, _flags.j2, _guidelines.j2   shared blocks, included by the two above

This file only does what is real logic: rendering the templates, computing the
deterministic lab flags, and validating the LLM's JSON answer.
"""
import json
import re
from datetime import date
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from labs import REFERENCE, check_test
from helperfunctions import NPU_MAP, TSH_CODE

PROMPT_DIR = Path(__file__).resolve().parent / "prompt"

env = Environment(
    loader=FileSystemLoader(PROMPT_DIR),
    undefined=StrictUndefined,   # a missing/misspelled variable raises an error instead of rendering empty
    trim_blocks=True,            # no blank lines left behind by {% %} tags
    lstrip_blocks=True,
    autoescape=False,            # text for an LLM, not HTML
    keep_trailing_newline=True,    # keeps the blank line after each {% include %}
)


def render(name, **ctx):
    return env.get_template(name).render(**ctx).strip()


# =====================================================================
# PROMPT BUILDERS -> (system, user)
# =====================================================================

def _sorted_notes(doc, max_notes=None):
    notes = sorted(doc["notes"], key=lambda n: n["date"])
    return notes[-max_notes:] if max_notes else notes


def build_summary_prompt(doc, flags, template="summary.j2", max_words=250, max_notes=None):
    """Step 3.b. Returns (system, user)."""
    user = render(template, doc=doc, notes=_sorted_notes(doc, max_notes),
                  flags=flags, max_words=max_words)
    return render("system.j2"), user


def build_check_prompt(item, doc, flags, chunks, template="check_item.j2", max_notes=None,
                       only_refs=True):
    """Step 4. item = {'kind', 'name', 'start', 'stop', 'reason_stop', 'note_refs'};
    chunks = output of retrieve(): [(Chunk, score), ...]. Returns (system, user).
    only_refs=True: only the notes in item['note_refs'] go into the prompt (much shorter
    prompt -> faster and less MPS memory). False: the whole journal, as before."""
    notes = notes_for_item(doc, item) if only_refs else _sorted_notes(doc, max_notes)
    user = render(template, item=item, doc=doc, notes=notes, flags=flags, chunks=chunks)
    return render("system.j2"), user


def build_extract_prompt(doc, flags, template="extract_problems.j2", with_query=True, max_notes=None):
    """Step 3.c. Separate LLM call that returns the problem list as JSON.
    with_query=True: strategy A, the model writes a retrieval query per item.
    with_query=False: strategy B, the query is built in code (build_retrieval_query).
    Returns (system, user)."""
    user = render(template, doc=doc, notes=_sorted_notes(doc, max_notes),
                  flags=flags, with_query=with_query)
    return render("system.j2"), user


def build_retrieval_query(item, doc, template="retrieval_query.j2"):
    """Strategy B: deterministic query from one item, e.g.
    'behandling af mikroalbuminuri ved type 1-diabetes'."""
    return render(template, item=item, diabetes_type=doc.get("diabetes_type", ""))


def notes_for_item(doc, item):
    """The notes an item refers to (oldest first). Falls back to the whole journal if
    none of its note_refs exist - parse_extract_response normally prevents that."""
    refs = set(item.get("note_refs") or [])
    notes = [n for n in _sorted_notes(doc) if n["note_id"] in refs]
    return notes or _sorted_notes(doc)


# =====================================================================
# DETERMINISTIC LAB FLAGS (no LLM)
# =====================================================================

# Values outside these limits are physically impossible / almost certainly a unit error
PLAUSIBLE = {
    "HbA1c": (15, 200), "Cholesterol": (0.5, 30), "LDL": (0.1, 25), "HDL": (0.1, 6),
    "Triglycerides": (0.1, 60), "Creatinine": (10, 2000), "eGFR": (1, 200),
    "UACR": (0, 1000), "Potassium": (1.5, 9), "Sodium": (100, 180),
    "Hemoglobin": (2, 15), "Vitamin_B12": (20, 3000), "TSH": (0.001, 200),
}


def _lab_entries(doc):
    """Yield (note_id, date, test, value, unit) for every mappable lab result in the journal."""
    for n in doc["notes"]:
        for lab in n.get("labs") or []:
            if lab["code"] == TSH_CODE and lab.get("result_text"):
                m = re.search(r"TSH\s*([\d.,]+)", lab["result_text"])
                if m:
                    yield n["note_id"], n["date"], "TSH", float(m.group(1).replace(",", ".")), "mIU/L"
            elif NPU_MAP.get(lab["code"]) and lab.get("value") is not None:
                yield n["note_id"], n["date"], NPU_MAP[lab["code"]], lab["value"], lab["unit"]


def build_lab_flags(doc):
    """Rule 4, done in code: out_of_range, data_error and conflict_detected.
    Returns a list of dicts (also usable in the UI)."""
    flags = []
    seen = {}   # (date, test) -> first value, to detect same-day conflicts

    for note_id, d, test, value, unit in sorted(_lab_entries(doc), key=lambda e: e[1]):
        ref = REFERENCE.get(test)
        if ref is None:
            continue
        res = check_test(test, {"value": value, "unit": unit}, ref)
        base = {"note_id": note_id, "date": d, "test": test, "value": value, "unit": unit,
                "reference": f'{ref["value"]} {ref["unit"]}'}

        lo, hi = PLAUSIBLE.get(test, (None, None))
        num = res.get("value")
        if res.get("unit_status") == "mismatch" or (
                num is not None and lo is not None and not lo <= num <= hi):
            flags.append({**base, "status": "data_error",
                          "detail": res.get("note") or "urealistisk værdi"})
            continue

        if (d, test) in seen and seen[(d, test)] != value:
            flags.append({**base, "status": "conflict_detected",
                          "detail": f"anden værdi {seen[(d, test)]} samme dato"})
        seen.setdefault((d, test), value)

        if res["status"] in ("high", "low"):
            flags.append({**base, "status": "out_of_range",
                          "detail": "over reference" if res["status"] == "high" else "under reference"})
    return flags


# =====================================================================
# VALIDATION OF THE STEP-4 JSON ANSWER
# =====================================================================

VURDERINGER = {"i_overensstemmelse", "afvigelse", "ikke_dækket"}


def parse_check_response(text, chunks):
    """Never trust the model's JSON blindly:
    - unparseable or wrong 'vurdering'      -> ikke_dækket + flag insufficient_data
    - cited chunk ids not given to the model -> removed + flag unknown_sources
    - a verdict without any valid source     -> flag insufficient_data (rule 3)"""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        out = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        out = None
    if not isinstance(out, dict) or out.get("vurdering") not in VURDERINGER:
        return {"vurdering": "ikke_dækket", "begrundelse": "Ugyldigt modelsvar.",
                "kilder": [], "flag": "insufficient_data", "raw": text}

    given = {c.id for c, _ in chunks}
    cited = [k for k in out.get("kilder", []) if isinstance(k, str)]
    unknown = [k for k in cited if k not in given]
    out["kilder"] = [k for k in cited if k in given]
    if unknown:
        out["flag"] = "unknown_sources"
        out["unknown_sources"] = unknown
    if out["vurdering"] != "ikke_dækket" and not out["kilder"]:
        out["flag"] = "insufficient_data"
    return out


# =====================================================================
# VALIDATION OF THE STEP-3.c JSON ANSWER (problem list)
# =====================================================================

KINDS = {"problem", "komplikation", "komorbiditet", "behandling"}


def _iso_or_none(value):
    """'YYYY-MM-DD' -> same string; anything else (incl. 'ukendt') -> None."""
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip()).isoformat()
        except ValueError:
            pass
    return None


def _query_is_patient_specific(query, doc, note_ids):
    """Rule for queries: no note ids, patient id or dates (they only add noise to retrieval)."""
    q = query.lower()
    if any(nid.lower() in q for nid in note_ids):
        return True
    if str(doc.get("patient_id", "")).lower() and str(doc["patient_id"]).lower() in q:
        return True
    return re.search(r"\d{4}-\d{2}-\d{2}", q) is not None


def parse_extract_response(text, doc, with_query=True):
    """Never trust the model's JSON blindly. Returns
    {'items': [...], 'dropped': [(item, reason), ...], 'flag': None | 'insufficient_data', 'raw': text | None}

    Per item:
    - unknown 'kind' or empty 'name'          -> dropped
    - note_refs not in the journal            -> removed (listed in 'unknown_refs')
    - no valid note_refs left                 -> dropped (rule 3: every claim needs a source)
    - start/stop not a valid date             -> None
    - duplicates (same kind + name)           -> dropped
    - every kept item gets a 'query' and a 'query_source':
        'llm'      = the model's query (strategy A)
        'template' = built in code (strategy B, or fallback when the model's query is
                     missing or patient-specific)"""
    m = re.search(r"\[.*\]", text, re.S)
    try:
        raw_items = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        raw_items = None
    if not isinstance(raw_items, list):
        return {"items": [], "dropped": [], "flag": "insufficient_data", "raw": text}

    note_ids = {n["note_id"] for n in doc["notes"]}
    items, dropped, seen = [], [], set()

    for raw in raw_items:
        if not isinstance(raw, dict):
            dropped.append((raw, "ikke et objekt"))
            continue
        kind = str(raw.get("kind", "")).strip().lower()
        name = str(raw.get("name") or "").strip()
        if kind not in KINDS:
            dropped.append((raw, f"ukendt kind: {kind!r}"))
            continue
        if not name:
            dropped.append((raw, "mangler name"))
            continue

        refs = [r for r in (raw.get("note_refs") or []) if isinstance(r, str)]
        valid = [r for r in refs if r in note_ids]
        if not valid:
            dropped.append((raw, "ingen gyldige note_refs"))
            continue

        key = (kind, name.lower())
        if key in seen:
            dropped.append((raw, "dublet"))
            continue
        seen.add(key)

        reason = raw.get("reason_stop")
        item = {
            "kind": kind,
            "name": name,
            "start": _iso_or_none(raw.get("start")),
            "stop": _iso_or_none(raw.get("stop")),
            "reason_stop": reason.strip() if isinstance(reason, str) and reason.strip() else None,
            "note_refs": valid,
        }
        unknown = [r for r in refs if r not in note_ids]
        if unknown:
            item["unknown_refs"] = unknown

        query = raw.get("query")
        if (with_query and isinstance(query, str) and query.strip()
                and not _query_is_patient_specific(query, doc, note_ids)):
            item["query"], item["query_source"] = query.strip(), "llm"
        else:
            item["query"], item["query_source"] = build_retrieval_query(item, doc), "template"
        items.append(item)

    return {"items": items, "dropped": dropped,
            "flag": None if items or not raw_items else "insufficient_data", "raw": None}
