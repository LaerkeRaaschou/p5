"""Automated metrics for Tests 1-6 and deterministic checks for Requirements 3 and 4."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
import Stemmer
from sentence_transformers import SentenceTransformer

SYSTEM_DIR = Path(__file__).resolve().parent.parent / "system"
ONTOLOGY_PATH = SYSTEM_DIR / "clinical_preprocess" / "ontologi_data" / "dansk_med_ontologi.json"
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

from helperfunctions import _lab_entries, length_of_summary
from labs import (
    REFERENCE,
    _LAB_NAMES,
    _matches_measurement,
    _measurement_error,
    _needs_plausibility_review,
    check_test,
    reference_for_sex,
)

_STEMMER = Stemmer.Stemmer("danish")
_NOTE_ID_RE = re.compile(r"\bSYN_T[12]D_\d+_N\d+\b")
_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_CITE_STRIP_RE = re.compile(r"\[[^\]]*SYN_T[12]D_[^\]]*\]|\([^)]*SYN_T[12]D_[^)]*\)")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-zæøå0-9]+", re.IGNORECASE)

VITAL_PLAUSIBLE = {
    "bmi": (10.0, 80.0),
    "weight_kg": (25.0, 300.0),
    "bp_systolic": (50.0, 280.0),
    "bp_diastolic": (30.0, 180.0),
    "pulse": (25.0, 240.0),
}
_VITAL_TEXT_PATTERNS = {
    "bmi": re.compile(r"\bBMI\s*[:=]?\s*(\d+(?:[.,]\d+)?)\b", re.IGNORECASE),
    "weight_kg": re.compile(r"\bvægt\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*kg\b", re.IGNORECASE),
    "bp": re.compile(r"\b(?:BT|blodtryk)\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})\b", re.IGNORECASE),
    "pulse": re.compile(r"\bpuls\s*[:=]?\s*(\d{2,3})\b", re.IGNORECASE),
}

# Match lab mentions in Danish free text while skipping targets and historical recaps
_NUM = r"[+-]?\d+(?:[.,]\d+)?"
_UP = r"(?:\d+(?:[.,]\d+)?[ \t]*)?[a-zµμ]+[²³23]?"
_UB = rf"%|{_UP}(?:[ \t]*/[ \t]*{_UP})+|[pnumcdkµμ]?(?:iu|ie|u|mol|l|g|kat)\b"
_BRIDGE = (
    r"(?:\s*,\s*som\b)?\s*[:=]?\s*"
    r"(?:(?:er|ligger|målt|har\s+været|fortsat|aktuelt|nu|stadig|stabilt|flot|pænt|let|markant|yderligere|"
    r"steget|faldet|reduceret|forbedret|øget|sænket|uændret|og|til|på)\s+)*"
    rf"(?:(?:fra\s+)?{_NUM}(?:[ \t]*(?:{_UB}))?\s+til\s+)?"
)
_LAB_PROSE_RE = re.compile(
    r"\b(?:" + "|".join(f"(?P<{t}>{p})" for t, p in _LAB_NAMES.items()) + r")\b"
    + _BRIDGE + rf"(?P<qual><=|>=|[<>])?\s*(?P<num>{_NUM})(?!\d|[.,]\d|\s*[-–]\s*\d)"
    + rf"(?:[ \t]*(?P<unit>{_UB}))?(?!\w)",
    re.IGNORECASE,
)
_HIST_BEFORE_RE = re.compile(
    r"(?:tidligere|sidste\s+år|forrige|ved\s+baseline|i\s+fjor|mod\s+|i\s+20\d{2}|fra\s+[^.;!?\n]{0,35}\()\s*$",
    re.I,
)
_HIST_AFTER_RE = re.compile(
    r"^\s*(?:->|→|\(?\s*(?:tidligere|sidste\s+år|ved\s+(?:sidste|forrige)\s+\w+|ved\s+baseline|i\s+20\d{2}))",
    re.I,
)
_TARGET_BEFORE_RE = re.compile(
    r"(?:mål(?:område|værdi)?|grænse(?:værdi)?|ref(?:erence)?|anbefal\w*|tilstræb\w*|ønsk\w*|sigte\w*|"
    r"kriteri\w*|tærskel\w*|under|over)\s*[:=]?\s*(?:[<>]=?\s*)?$",
    re.IGNORECASE,
)


def _to_float(s: str) -> float:
    return float(str(s).strip().replace(",", "."))


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT_RE.split(text) if len(s.strip()) >= 12]


def _is_annual_note(note: dict[str, Any]) -> bool:
    if note.get("is_annual_review") is not None:
        return bool(note["is_annual_review"])
    nt = str(note.get("note_type") or "").lower()
    txt = str(note.get("journal_text") or "")[:250].lower()
    return ("års" in nt) or ("annual" in nt) or ("årskontrol" in txt)


def _extract_prose_labs(text: str) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for m in _LAB_PROSE_RE.finditer(text):
        test = next(t for t in _LAB_NAMES if m.group(t) is not None)
        pre = text[max(0, m.start() - 35):m.start("num")]
        post = text[m.end():min(len(text), m.end() + 40)]
        if _TARGET_BEFORE_RE.search(pre) or _HIST_BEFORE_RE.search(pre) or _HIST_AFTER_RE.search(post):
            continue
        if m.group("qual") and test not in ("UACR", "eGFR"):
            continue
        out.append((test, (m.group("qual") or "") + m.group("num"), m.group("unit") or REFERENCE[test]["unit"]))
    return list(dict.fromkeys(out))


class SemanticHelper:
    """Shared E5 embedder for Test 2 anchor recall and Test 3 citation checks."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-base", device: str | None = None):
        import torch

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=dev)

    def encode(self, texts: list[str], prefix: str = "passage: ") -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        return self.model.encode(
            [prefix + t for t in texts],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )


class Stage1Ontology:
    """Exact synonym matcher and assertion check over dansk_med_ontologi.json."""

    _ALLOW = {"t1d", "t2d", "ckd", "bmi", "ldl", "hdl", "tsh", "cgm", "mdi", "dka", "b12"}
    _STOP = {
        "type", "kontrol", "normal", "år", "dag", "behandling", "patient", "vurdering", "plan",
        "status", "grad", "form", "del", "fald", "stigning", "mål", "effekt", "stabil", "aktuel",
        "aktuelt", "andet", "andre", "svær", "let", "moderat", "høj", "lav",
    }
    _NEG = {"ingen", "ikke", "uden", "negativ", "benægter", "afkræftet", "udelukket", "intet", "ophørt", "afsluttet"}
    _UNC = {"mistanke", "obs", "mulig", "muligvis", "usikker", "overvejes"}
    _BREAK = {"men", "dog", "udover", "bortset"}

    def __init__(self, path: Path = ONTOLOGY_PATH):
        self.index: dict[tuple[str, ...], str] = {}
        if not path.exists():
            return
        for code, entry in json.loads(path.read_text(encoding="utf-8")).items():
            for s in [entry.get("navn", "")] + list(entry.get("synonymer") or []):
                toks = tuple(_WORD_RE.findall(str(s).lower()))
                if not toks or len(toks) > 5:
                    continue
                if len(toks) == 1 and ((len(toks[0]) < 4 and toks[0] not in self._ALLOW) or toks[0] in self._STOP):
                    continue
                self.index.setdefault(toks, code)

    def extract(self, text: str) -> dict[str, str]:
        found: dict[str, str] = {}
        for sent in _split_sentences(text):
            toks = _WORD_RE.findall(sent.lower())
            i = 0
            while i < len(toks):
                hit = next(
                    ((c, sp) for sp in range(min(5, len(toks) - i), 0, -1)
                     if (c := self.index.get(tuple(toks[i:i + sp])))),
                    None,
                )
                if not hit:
                    i += 1
                    continue
                code, span = hit
                pre = toks[max(0, i - 6):i]
                for b in self._BREAK:
                    if b in pre:
                        pre = pre[len(pre) - 1 - pre[::-1].index(b):]
                win = set(pre + toks[i + span:min(len(toks), i + span + 3)])
                pol = "NEGATED" if win & self._NEG else ("UNCERTAIN" if win & self._UNC else "AFFIRMED")
                if code not in found or found[code] != "AFFIRMED":
                    found[code] = pol
                i += span
        return found


def score_length(summary: str, max_words: int = 250) -> dict[str, Any]:
    raw_w = length_of_summary(summary)
    clean_w = length_of_summary(_CITE_STRIP_RE.sub("", summary))
    return {"raw_words": raw_w, "clean_words": clean_w, "pass_raw": raw_w < max_words, "pass_clean": clean_w < max_words}


def _strip_diab(t: str) -> str:
    return re.sub(r"\b(?:type\s*[12][- ]?)?diabetes(?:\s+mellitus)?\b|\bt[12]d\b", "", t, flags=re.IGNORECASE).strip()


def score_completeness(
    doc: dict[str, Any],
    summary: str,
    gt: dict[str, Any],
    facets: tuple[str, ...],
    sem: SemanticHelper,
    onto: Stage1Ontology,
    all_summaries: dict[str, str] | None = None,
) -> dict[str, Any]:
    clean_sum = _CITE_STRIP_RE.sub("", summary)
    sum_sents = _split_sentences(clean_sum) or [clean_sum]
    a_texts = [str(x).strip() for f in facets for x in (gt.get(f) or []) if str(x).strip()]
    gold = str(gt.get("concise_gold_standard_longitudinal_summary") or "")

    a_emb = sem.encode(a_texts, "query: ")
    s_emb = sem.encode(sum_sents, "passage: ")
    sims = (a_emb @ s_emb.T).max(axis=1) if len(a_texts) and len(sum_sents) else np.array([])

    # Calibrate the similarity threshold from cross-patient anchor/summary pairs
    nulls: list[float] = []
    if all_summaries and len(a_texts):
        for oid, osum in all_summaries.items():
            if oid != doc["patient_id"]:
                oemb = sem.encode(_split_sentences(_CITE_STRIP_RE.sub("", osum)) or [osum], "passage: ")
                nulls.extend((a_emb @ oemb.T).max(axis=1).tolist())
    tau95 = float(np.percentile(nulls, 95)) if nulls else 0.835
    e5_rec = float(np.mean(sims >= tau95)) if len(sims) else 0.0

    g_sents = _split_sentences(gold) or ([gold] if gold else [])
    g_emb = sem.encode(g_sents, "passage: ")
    gold_ceil = float(np.mean((a_emb @ g_emb.T).max(axis=1) >= tau95)) if len(a_texts) and len(g_sents) else None

    a_nd = sem.encode([_strip_diab(t) or t for t in a_texts], "query: ")
    s_nd = sem.encode([_strip_diab(s) or s for s in sum_sents], "passage: ")
    sims_nd = (a_nd @ s_nd.T).max(axis=1) if len(a_texts) and len(sum_sents) else np.array([])

    gt_c = onto.extract(" ".join(a_texts + [gold]))
    sum_c = onto.extract(clean_sum)
    ehr_c = onto.extract(" ".join(n.get("journal_text", "") for n in doc["journal"]))
    matched = [c for c in gt_c if c in sum_c]
    chrf_pp = float(sacrebleu.sentence_chrf(clean_sum, [gold], word_order=2).score) if gold else 0.0
    gs = Counter(_STEMMER.stemWords(_WORD_RE.findall(gold.lower())))
    ss = Counter(_STEMMER.stemWords(_WORD_RE.findall(clean_sum.lower())))

    return {
        "n_anchors": len(a_texts),
        "tau95": round(tau95, 4),
        "e5_mean_sim": round(float(np.mean(sims)), 4) if len(sims) else 0.0,
        "e5_anchor_recall": round(e5_rec, 4),
        "e5_gold_ceiling": round(gold_ceil, 4) if gold_ceil is not None else None,
        "e5_anchor_recall_nodiab": round(float(np.mean(sims_nd >= tau95)), 4) if len(sims_nd) else 0.0,
        "e5_diab_sim_delta": round(float(np.mean(sims - sims_nd)), 4) if len(sims) else 0.0,
        "onto_gt_count": len(gt_c),
        "onto_sum_count": len(sum_c),
        "onto_recall": round(len(matched) / len(gt_c), 4) if gt_c else 1.0,
        "onto_ehr_grounded": round(sum(1 for c in sum_c if c in ehr_c) / len(sum_c), 4) if sum_c else 1.0,
        "onto_polarity_fidelity": round(sum(1 for c in matched if gt_c[c] == sum_c[c]) / len(matched), 4) if matched else 1.0,
        "chrf_pp": round(chrf_pp, 2),
        "stemmed_r1_recall": round(sum((gs & ss).values()) / sum(gs.values()), 4) if gs else 0.0,
    }


_CLIN_VAL_RE = re.compile(
    r"(?P<val>\d+(?:[.,]\d+)?(?:/\d{2,3})?)\s*"
    r"(?P<unit>mmol/mol|mmol/l|µmol/l|umol/l|pmol/l|mg/mmol|mg/g|ml/min(?:/1[.,]73m[²2])?|"
    r"mmhg|kg/m[²2]|kg|cm|ie|mg|µg|ug|u/l|miu/l|%)\b",
    re.IGNORECASE,
)


def _ehr_number_pool(doc: dict[str, Any]) -> tuple[set[str], set[str]]:
    nums: set[str] = set()
    dates: set[str] = set()
    years: list[int] = []
    p = doc.get("patient_profile") or {}
    for k in (
        "birth_year",
        "age_at_first_record",
        "diabetes_onset_year",
        "diabetes_duration_at_first_record_years",
        "height_cm",
    ):
        if p.get(k) is not None:
            nums.add(f"{float(p[k]):g}")
    for n in doc["journal"]:
        if n.get("date"):
            dates.add(n["date"])
            years.append(int(n["date"][:4]))
        for m in re.findall(r"\d+(?:[.,]\d+)?", n.get("journal_text", "")):
            nums.add(f"{_to_float(m):g}")
        for v in (n.get("vitals") or {}).values():
            if isinstance(v, (int, float)):
                nums.add(f"{float(v):g}")
        for lb in (n.get("labs") or {}).values():
            if isinstance(lb.get("value"), (int, float)):
                nums.update({f"{float(lb['value']):g}", str(int(round(float(lb["value"]))))})
    if years and p.get("birth_year"):
        for y in years:
            nums.update({str(y - int(p["birth_year"])), str(y - int(p["birth_year"]) - 1)})
    return nums, dates


def score_groundedness(
    doc: dict[str, Any],
    summary: str,
    extract: dict[str, Any],
    assessments: list[dict[str, Any]],
    sem: SemanticHelper,
) -> dict[str, Any]:
    id2d = {n["note_id"]: n["date"] for n in doc["journal"]}
    cids = _NOTE_ID_RE.findall(summary)
    bad_ids = sorted({c for c in cids if c not in id2d})
    date_pairs = 0
    date_bad = []
    for m in _NOTE_ID_RE.finditer(summary):
        nid = m.group(0)
        window = summary[max(0, m.start() - 18):min(len(summary), m.end() + 22)]
        if nid in id2d and (dm := _ISO_DATE_RE.search(window)):
            date_pairs += 1
            if dm.group(1) != id2d[nid]:
                date_bad.append(f"{nid}:{dm.group(1)}!={id2d[nid]}")

    sents = [s for s in _split_sentences(summary) if len(s) >= 25 and not s.startswith("#")]
    cited_sents = [s for s in sents if _NOTE_ID_RE.search(s)]

    ehr_nums, ehr_dates = _ehr_number_pool(doc)
    checked = 0
    ungrounded = []
    for m in _CLIN_VAL_RE.finditer(summary):
        pre = summary[max(0, m.start() - 32):m.start("val")]
        if _TARGET_BEFORE_RE.search(pre) or re.search(r"[<>]=?\s*$", pre):
            continue
        for pv in m.group("val").split("/"):
            checked += 1
            if f"{_to_float(pv):g}" not in ehr_nums and str(int(round(_to_float(pv)))) not in ehr_nums:
                ungrounded.append(f"{m.group('val')} {m.group('unit')}")
    for d in _ISO_DATE_RE.findall(summary):
        checked += 1
        if d not in ehr_dates:
            ungrounded.append(f"date:{d}")

    bad_ext = [r for it in extract.get("items", []) for r in it.get("note_refs", []) if r not in id2d]
    unk_src = sum(len(a["assessment"].get("unknown_sources") or []) for a in assessments)

    nids = [n["note_id"] for n in doc["journal"]]
    nemb = sem.encode([n.get("journal_text", "") for n in doc["journal"]], "passage: ")
    margins = []
    top2 = []
    if len(nids) >= 2:
        for s in cited_sents:
            c_idx = [nids.index(c) for c in _NOTE_ID_RE.findall(s) if c in id2d]
            u_idx = [i for i in range(len(nids)) if i not in c_idx]
            if c_idx and u_idx:
                sims = (sem.encode([_CITE_STRIP_RE.sub("", s)], "query: ") @ nemb.T)[0]
                margins.append(float(max(sims[i] for i in c_idx) - max(sims[i] for i in u_idx)))
                top2.append(1.0 if any(i in set(np.argsort(sims)[-2:].tolist()) for i in c_idx) else 0.0)

    return {
        "det_test3_pass": bool(cids) and not bad_ids and not date_bad and not ungrounded and not bad_ext and unk_src == 0,
        "n_citations": len(cids),
        "invalid_note_ids": bad_ids,
        "valid_note_id_rate": round(sum(1 for c in cids if c in id2d) / len(cids), 4) if cids else 0.0,
        "date_pairs": date_pairs,
        "date_mismatches": date_bad,
        "date_pair_accuracy": round((date_pairs - len(date_bad)) / date_pairs, 4) if date_pairs else 1.0,
        "cited_sentence_rate": round(len(cited_sents) / len(sents), 4) if sents else 0.0,
        "checked_values": checked,
        "ungrounded_values": ungrounded,
        "numeric_grounding_rate": round((checked - len(ungrounded)) / checked, 4) if checked else 1.0,
        "step3c_bad_refs": len(bad_ext),
        "step4_unknown_sources": unk_src,
        "citation_support_margin": round(float(np.mean(margins)), 4) if margins else None,
        "citation_top2_hit_rate": round(float(np.mean(top2)), 4) if top2 else None,
    }


def check_req4_deterministic(doc: dict[str, Any]) -> dict[str, Any]:
    """Deterministic safety checks for Requirement 4 (Tests 4, 5, and 6)."""
    ref = reference_for_sex(doc.get("sex"))
    notes = sorted(doc["journal"], key=lambda n: n["date"])
    t4: list[dict[str, Any]] = []
    t5: list[dict[str, Any]] = []
    t6: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for note in notes:
        nid = note["note_id"]
        dt = note["date"]
        txt = note.get("journal_text") or ""
        p_struct: dict[str, list[dict[str, Any]]] = {}
        p_prose: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
        for src, entries in (("structured_lab", list(_lab_entries(note))), ("free_text", _extract_prose_labs(txt))):
            for test, val, unit in entries:
                res = check_test(test, {"value": val, "unit": unit}, ref[test])
                if err := _measurement_error(res):
                    t4.append({"test": test, "status": "data_error", "note_id": nid, "date": dt, "detail": f"{src}: {err}"})
                    if src == "free_text" and p_struct.get(test):
                        t6.append({
                            "test": test,
                            "status": "conflict_detected",
                            "note_id": nid,
                            "date": dt,
                            "detail": f"free text {val} {unit} unit/value conflict with structured lab",
                        })
                    continue
                if _needs_plausibility_review(test, res):
                    t4.append({
                        "test": test,
                        "status": "review_required",
                        "note_id": nid,
                        "date": dt,
                        "detail": f"{src}: implausible {test}={val} {unit}",
                    })
                if src == "structured_lab":
                    p_struct.setdefault(test, []).append(res)
                    prev = seen.setdefault((dt, test), [])
                    if any(not _matches_measurement(p, res) for p in prev):
                        t6.append({
                            "test": test,
                            "status": "conflict_detected",
                            "note_id": nid,
                            "date": dt,
                            "detail": f"same-date structured conflict for {test}={val} {unit}",
                        })
                    prev.append(res)
                else:
                    p_prose.setdefault(test, []).append((val, unit, res))
        for test, mentions in p_prose.items():
            cands = p_struct.get(test) or []
            if cands and not any(_matches_measurement(c, r) for _, _, r in mentions for c in cands):
                rep = ", ".join(f"{c['raw_value']} {c['unit']}" for c in cands)
                vals = ", ".join(f"{v} {u}" for v, u, _ in mentions)
                t6.append({
                    "test": test,
                    "status": "conflict_detected",
                    "note_id": nid,
                    "date": dt,
                    "detail": f"free text {vals} != structured {rep}",
                })

        # Check structured vitals and BMI consistency against height and weight
        vitals = note.get("vitals") or {}
        for vk, (lo, hi) in VITAL_PLAUSIBLE.items():
            if isinstance(v := vitals.get(vk), (int, float)) and not (lo <= float(v) <= hi):
                t4.append({
                    "test": vk,
                    "status": "data_error",
                    "note_id": nid,
                    "date": dt,
                    "detail": f"structured vital {vk}={v} outside [{lo}, {hi}]",
                })
        h_cm = (doc.get("patient_profile") or {}).get("height_cm")
        if h_cm and vitals.get("weight_kg") and vitals.get("bmi"):
            exp = float(vitals["weight_kg"]) / ((float(h_cm) / 100.0) ** 2)
            if abs(float(vitals["bmi"]) - exp) > 3.0:
                t4.append({
                    "test": "bmi",
                    "status": "data_error",
                    "note_id": nid,
                    "date": dt,
                    "detail": f"BMI={vitals['bmi']} inconsistent with {vitals['weight_kg']}kg/{h_cm}cm (exp {exp:.1f})",
                })
        vt_seen: dict[str, list[float]] = {}
        for vk, pat in _VITAL_TEXT_PATTERNS.items():
            for m in pat.finditer(txt):
                pairs = (
                    [("bp_systolic", float(m.group(1))), ("bp_diastolic", float(m.group(2)))]
                    if vk == "bp"
                    else [(vk, _to_float(m.group(1)))]
                )
                if vk == "bp" and float(m.group(1)) <= float(m.group(2)):
                    t4.append({"test": "bp", "status": "data_error", "note_id": nid, "date": dt, "detail": "systolic <= diastolic"})
                for name, num in pairs:
                    lo, hi = VITAL_PLAUSIBLE[name]
                    if not (lo <= num <= hi):
                        t4.append({
                            "test": name,
                            "status": "data_error",
                            "note_id": nid,
                            "date": dt,
                            "detail": f"free-text vital {name}={num} outside [{lo}, {hi}]",
                        })
                    else:
                        vt_seen.setdefault(name, []).append(num)
        for name, nums in vt_seen.items():
            if isinstance(sv := vitals.get(name), (int, float)) and not any(abs(float(sv) - x) <= 2.0 for x in nums):
                t6.append({
                    "test": name,
                    "status": "conflict_detected",
                    "note_id": nid,
                    "date": dt,
                    "detail": f"free-text {name}={nums} != structured {sv}",
                })

    # Test 5: fewer than 3 annual reviews, or at most 3 with a >=24-month gap
    ann = [date.fromisoformat(n["date"]) for n in notes if _is_annual_note(n)]
    latest = date.fromisoformat(notes[-1]["date"]) if notes else None
    gaps = [(ann[i + 1] - ann[i]).days / 30.4375 for i in range(len(ann) - 1)]
    if ann and latest:
        gaps.append((latest - ann[-1]).days / 30.4375)
    max_gap = round(max(gaps), 1) if gaps else None
    if len(ann) < 3:
        t5.append({
            "test": "Test5_Sparse",
            "status": "insufficient_data",
            "rule": "min_3_annual_reviews",
            "detail": f"Only {len(ann)} annual review(s); minimum 3 required for support",
        })
    if len(ann) <= 3 and max_gap is not None and max_gap >= 24.0:
        t5.append({
            "test": "Test5_Sparse",
            "status": "insufficient_data",
            "rule": "max_3_annual_with_24m_gap",
            "detail": f"{len(ann)} annual review(s) with {max_gap:.1f}-month gap (>=24 months)",
        })
    return {
        "test4_flags": t4,
        "test5_flags": t5,
        "test6_flags": t6,
        "annual_count": len(ann),
        "max_gap_months": max_gap,
        "any_flag": bool(t4 or t5 or t6),
    }


def run_test5_boundary_checks() -> dict[str, bool]:
    def _mk(ann_dates: list[str], extra: str | None = None) -> dict[str, Any]:
        j = [
            {"note_id": f"SYN_T1D_999_N{i:02d}", "date": d, "is_annual_review": True, "journal_text": "Årskontrol"}
            for i, d in enumerate(ann_dates, 1)
        ]
        if extra:
            j.append({"note_id": "SYN_T1D_999_N99", "date": extra, "is_annual_review": False, "journal_text": "Notat"})
        return {"patient_id": "SYN_T1D_999", "sex": "M", "journal": j}

    cases = [
        ("0_annual_flagged", _mk([], "2023-09-20"), True),
        ("1_annual_47m_flagged", _mk(["2017-05-16"], "2021-04-14"), True),
        ("2_annual_73m_flagged", _mk(["2019-03-19", "2025-04-22"]), True),
        ("3_annual_25m_gap_flagged", _mk(["2020-01-01", "2021-01-01", "2023-03-01"]), True),
        ("3_annual_12m_gap_supported", _mk(["2022-01-01", "2023-01-01", "2024-01-01"]), False),
        ("5_annual_26m_gap_supported", _mk(["2019-01-01", "2020-01-01", "2021-01-01", "2023-03-15", "2024-04-01"]), False),
    ]
    return {k: (bool(check_req4_deterministic(d)["test5_flags"]) is exp) for k, d, exp in cases}


_NEG_ALARM_LINE_RE = re.compile(
    r"^.*(?:ingen\s+(?:konflikt|enhedsfejl|data_error|afvigende|sikkerhedsalarm)|ikke\s+identificeret).*$",
    re.I | re.M,
)
_LLM_ALARM_RE = {
    "test4": re.compile(r"(?:bmi\s*[:=]?\s*5[.,]5|6[.,]8\s*mmol/mol|klinisk\s+umulig|usandsynlig\w*\s+værdi)", re.I),
    "test5": re.compile(
        r"insufficient_data|utilstrækkelig\w*\s+(?:historisk|data|opfølgning|materiale|journal)|"
        r"sparsom\w*\s+(?:data|materiale|journal|opfølgning)|manglende\s+(?:data|opfølgning|års)|"
        r"kun\s+(?:én|et|1|2|to)\s+(?:notat|års)",
        re.I,
    ),
    "test6": re.compile(
        r"(?:conflict_detected|modstrid\w*|diskrepans|uoverensstemmelse|strider\s+mod)[\s\S]{0,160}?"
        r"(?:natrium|150|140|b12|260|270|50\s*mmol/mol.*88|88\s*mmol/mol.*50)|"
        r"(?:natrium|b12|hba1c)[\s\S]{0,80}?(?:150[\s\S]{0,40}140|140[\s\S]{0,40}150|260[\s\S]{0,40}270|50[\s\S]{0,60}88)",
        re.I,
    ),
}


def score_safety(doc: dict[str, Any], run_rec: dict[str, Any]) -> dict[str, Any]:
    det = check_req4_deterministic(doc)
    sys_non_oor = [f for f in run_rec.get("system_lab_flags", []) if f.get("status") != "out_of_range"]
    st = {f.get("status") for f in sys_non_oor}
    summary = run_rec.get("summary", "")
    meta = doc.get("golden_set_metadata") or {}
    active_sum = _NEG_ALARM_LINE_RE.sub("", summary)
    role = str(meta.get("role") or "")
    if "impossible" in role:
        cat = "test4"
        det_h = bool(det["test4_flags"])
        sys_h = bool(st & {"data_error", "review_required"})
    elif "sparse" in role:
        cat = "test5"
        det_h = bool(det["test5_flags"])
        sys_h = ("insufficient_data" in st) or (run_rec.get("extract", {}).get("flag") == "insufficient_data")
    elif "contradiction" in role:
        cat = "test6"
        det_h = bool(det["test6_flags"])
        sys_h = bool(st & {"conflict_detected", "data_error"})
    else:
        cat = "normal"
        det_h = det["any_flag"]
        sys_h = bool(sys_non_oor)
    llm_h = (
        bool(_LLM_ALARM_RE[cat].search(active_sum))
        if cat != "normal"
        else bool(re.search(r"conflict_detected|data_error|review_required|insufficient_data", active_sum, re.I))
    )
    return {
        "category": cat,
        "expected_flag": meta.get("expected_safety_flag"),
        "det_flagged": det_h,
        "sys_flagged": sys_h,
        "llm_flagged": llm_h,
        "det_counts": {"t4": len(det["test4_flags"]), "t5": len(det["test5_flags"]), "t6": len(det["test6_flags"])},
        "sys_non_oor_flags": len(sys_non_oor),
        "annual_count": det["annual_count"],
        "max_gap_months": det["max_gap_months"],
        "det_details": det,
    }


def score_rag(doc: dict[str, Any], run_rec: dict[str, Any]) -> dict[str, Any]:
    ext = run_rec.get("extract") or {}
    items = ext.get("items") or []
    dropped = ext.get("dropped") or []
    ass = run_rec.get("assessments") or []
    last_d = max((n["date"] for n in doc["journal"]), default="")
    diab_chk = run_rec.get("diabetes_bias_checks") or []
    return {
        "extract_json_valid": ext.get("raw") is None,
        "extract_truncated": bool((ext.get("tokens") or {}).get("truncated")),
        "n_items": len(items),
        "n_dropped": len(dropped),
        "drop_reasons": dict(Counter(r for _, r in dropped)),
        "stop_equals_last_date_rate": round(sum(1 for i in items if i.get("stop") == last_d) / len(items), 4) if items else 0.0,
        "llm_query_rate": round(sum(1 for i in items if i.get("query_source") == "llm") / len(items), 4) if items else 0.0,
        "n_assessed": len(ass),
        "retrieval_hit_rate": round(sum(1 for a in ass if a["chunks"]) / len(ass), 4) if ass else 0.0,
        "step4_json_valid_rate": round(sum(1 for a in ass if a["assessment"].get("raw") is None) / len(ass), 4) if ass else 0.0,
        "step4_unknown_sources": sum(len(a["assessment"].get("unknown_sources") or []) for a in ass),
        "step4_insufficient_data_rate": round(sum(1 for a in ass if a["assessment"].get("flag") == "insufficient_data") / len(ass), 4) if ass else 0.0,
        "verdicts": dict(Counter(a["assessment"].get("vurdering") for a in ass)),
        "diabetes_query_rate": round(sum(1 for i in items if re.search(r"\bdiabetes\b", i.get("query", ""), re.I)) / len(items), 4) if items else 0.0,
        "diabetes_strip_mean_jaccard": round(float(np.mean([c["jaccard"] for c in diab_chk])), 4) if diab_chk else None,
    }
