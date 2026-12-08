"""Prompt building for the CDSS.

The prompt texts live as Jinja2 templates in prompt/:
    system.j2       system prompt (rules 1-6)
    summary.j2      step 3.b - longitudinal summary
    check_item.j2   step 4  - guideline check of one extracted item
    _patient.j2, _flags.j2, _guidelines.j2   shared blocks, included by the two above

This file only does what is real logic: rendering the templates, computing the
deterministic lab flags, and validating the LLM's JSON answer.
"""
import json
import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from code.system.labs import REFERENCE, check_test
from code.system.helperfunctions import NPU_MAP, TSH_CODE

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


def build_check_prompt(item, doc, flags, chunks, template="check_item.j2", max_notes=None):
    """Step 4. item = {'kind', 'name', 'start', 'stop', 'reason_stop', 'note_refs'};
    chunks = output of retrieve(): [(Chunk, score), ...]. Returns (system, user)."""
    user = render(template, item=item, doc=doc, notes=_sorted_notes(doc, max_notes),
                  flags=flags, chunks=chunks)
    return render("system.j2"), user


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