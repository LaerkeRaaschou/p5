"""Lab evaluation: compare lab results with reference intervals, check units,
and build the lab overview for a given date (with fallback to older results)."""

import math
import re
from decimal import Decimal

# Adult reference intervals and clinical decision limits.
REFERENCE = {
    # DES type 1 diabetes treatment target.
    # https://endocrinology.dk/nbv/diabetes-melitus/type-1-diabetes-mellitus/
    "HbA1c":           {"value": "<53",      "unit": "mmol/mol"},
    # https://www.sundhed.dk/sundhedsfaglig/laegehaandbogen/undersoegelser-og-proever/klinisk-biokemi/blodproever/glukose/
    "Glucose_fasting": {"value": "4.2-6.3",  "unit": "mmol/L"},
    # General adult signal threshold.
    # https://www.sundhed.dk/sundhedsfaglig/laegehaandbogen/undersoegelser-og-proever/klinisk-biokemi/blodproever/kolesterol-total/
    "Cholesterol":     {"value": "<5.0",     "unit": "mmol/L"},
    # DES type 1 diabetes treatment target for medium cardiovascular risk.
    # https://endocrinology.dk/nbv/diabetes-melitus/type-1-diabetes-mellitus/
    "LDL":             {"value": "<2.6",     "unit": "mmol/L"},
    # HDL signal thresholds. See also SEX_SPECIFIC_REFERENCE.
    # https://www.sundhed.dk/sundhedsfaglig/laegehaandbogen/undersoegelser-og-proever/klinisk-biokemi/blodproever/hdl-kolesterol/
    "HDL":             {"value": ">1.0",     "unit": "mmol/L"},
    # General signal threshold for plasma triglycerides.
    # https://www.sundhed.dk/sundhedsfaglig/laegehaandbogen/undersoegelser-og-proever/klinisk-biokemi/blodproever/triglycerid/
    "Triglycerides":   {"value": "<2.0",     "unit": "mmol/L"},
    # https://www.sundhed.dk/sundhedsfaglig/laegehaandbogen/undersoegelser-og-proever/klinisk-biokemi/blodproever/kreatinin/
    "Creatinine":      {"value": "45-105",   "unit": "µmol/L"},
    # KDIGO 2024. The eGFR limit is the G2/G3a boundary and the UACR limit is the A1/A2 boundary.
    # https://kdigo.org/wp-content/uploads/2024/03/KDIGO-2024-CKD-Guideline.pdf#page=11
    "eGFR":            {"value": ">=60",     "unit": "mL/min/1.73m²"},
    "UACR":            {"value": "<3",       "unit": "mg/mmol"},
    # https://www.sundhed.dk/sundhedsfaglig/laegehaandbogen/undersoegelser-og-proever/klinisk-biokemi/blodproever/kalium/
    "Potassium":       {"value": "3.5-4.4",  "unit": "mmol/L"},
    # https://www.sundhed.dk/sundhedsfaglig/laegehaandbogen/undersoegelser-og-proever/klinisk-biokemi/blodproever/natrium/
    "Sodium":          {"value": "137-145",  "unit": "mmol/L"},
    # https://www.sundhed.dk/sundhedsfaglig/laegehaandbogen/undersoegelser-og-proever/klinisk-biokemi/blodproever/alat/
    "ALAT":            {"value": "10-70",    "unit": "U/L"},
    # https://www.sundhed.dk/sundhedsfaglig/laegehaandbogen/undersoegelser-og-proever/klinisk-biokemi/blodproever/haemoglobin/
    "Hemoglobin":      {"value": "7.3-10.5", "unit": "mmol/L"},
    # https://www.sundhed.dk/sundhedsfaglig/laegehaandbogen/undersoegelser-og-proever/klinisk-biokemi/blodproever/vitamin-b12-cobalamin/
    "Vitamin_B12":     {"value": "200-600",  "unit": "pmol/L"},
    # https://www.sundhed.dk/sundhedsfaglig/laegehaandbogen/undersoegelser-og-proever/klinisk-biokemi/blodproever/thyrotropin-tsh/
    "TSH":             {"value": "0.3-4.5",  "unit": "mIU/L"},
}

# The default values above cover both published adult ranges when sex is unavailable.
# The corresponding sources are listed in REFERENCE.
SEX_SPECIFIC_REFERENCE = {
    "female": {"HDL": ">1.2", "Creatinine": "45-90", "ALAT": "10-45", "Hemoglobin": "7.3-9.5"},
    "male":   {"HDL": ">1.0", "Creatinine": "60-105", "ALAT": "10-70", "Hemoglobin": "8.3-10.5"},
}


def reference_for_sex(sex):
    """Return adult reference values for the recorded sex."""
    sex = str(sex or "").strip().lower()
    sex = {"f": "female", "m": "male"}.get(sex, sex)
    values = SEX_SPECIFIC_REFERENCE.get(sex, {})
    return {test: {**ref, "value": values.get(test, ref["value"])}
            for test, ref in REFERENCE.items()}


# Project review thresholds in reference units. Values outside these limits need verification.
# CLSI AUTO15 describes validation of review rules: https://clsi.org/shop/standards/auto15/
# An example of using plausibility checks in a clinical lab: https://pmc.ncbi.nlm.nih.gov/articles/PMC4023033/
PLAUSIBLE = {
    "HbA1c": (15, 200), "Cholesterol": (0.5, 30), "LDL": (0.1, 25), "HDL": (0.1, 6),
    "Triglycerides": (0.1, 60), "Creatinine": (10, 2000), "eGFR": (1, 200),
    "UACR": (0, 1000), "Potassium": (1.5, 9), "Sodium": (100, 180),
    "Hemoglobin": (2, 15), "Vitamin_B12": (20, 3000), "TSH": (0.001, 200),
}

_LAB_NAMES = {
    "HbA1c": r"HbA1c",
    "Cholesterol": r"(?:total[- ]?)?kolesterol(?!\s+(?:HDL|LDL)\b)",
    "LDL": r"(?:(?:kolesterol\s+)?LDL(?:[- ]kolesterol)?)",
    "HDL": r"(?:(?:kolesterol\s+)?HDL(?:[- ]kolesterol)?)",
    "Triglycerides": r"triglycerid(?:er)?",
    "Creatinine": r"kreatinin",
    "eGFR": r"eGFR",
    "UACR": r"UACR|albumin\s*/\s*kreatinin[- ]ratio",
    "Potassium": r"kalium|K",
    "Sodium": r"natrium|Na",
    "Hemoglobin": r"hæmoglobin|Hb",
    "Vitamin_B12": r"(?:vitamin\s+)?B12",
    "TSH": r"TSH",
}
_NUMBER = r"[+-]?\d+(?:[.,]\d+)?"
# Keep compound units whole. Restrict standalone units so prose is not mistaken for a unit.
_UNIT_PART = r"(?:\d+(?:[.,]\d+)?[ \t]*)?[a-zµμ]+[²³23]?"
_UNIT_SEPARATOR = r"(?:[ \t]*/[ \t]*|[ \t]+per[ \t]+)"
_BARE_UNIT = rf"%|{_UNIT_PART}(?:{_UNIT_SEPARATOR}{_UNIT_PART})+|[pnumcdkµμ]?(?:iu|ie|u|mol|l|g|kat)\b"
_UNIT = rf"\[[ \t]*(?:{_BARE_UNIT}|{_UNIT_PART})[ \t]*\]|{_BARE_UNIT}"
_HISTORICAL = (
    r"(?:tidligere|i fjor|(?:sidste|forrige) (?:årskontrol|kontrol|besøg|år|måned|uge)"
    rf"|for (?:et|en|to|tre|fire|fem|{_NUMBER})(?: halvt?| par)? (?:dag(?:e)?|uge(?:r)?|måned(?:er)?|år) siden)\b"
)
_HISTORICAL_BEFORE = re.compile(rf"(?:^|[.!?;\n])\s*(?:ved\s+)?{_HISTORICAL}(?:\s+var)?\s*[:,]?\s*$",
                                re.IGNORECASE)
_HISTORICAL_AFTER = re.compile(rf"[ \t]*(?:(?:ved\s+)?{_HISTORICAL}|\(\s*(?:ved\s+)?{_HISTORICAL}\s*\))",
                               re.IGNORECASE)
_LAB_MENTION = re.compile(
    r"\b(?:" + "|".join(f"(?P<{test}>{names})" for test, names in _LAB_NAMES.items()) + r")\b"
    r"(?:\s*,\s*som\b)?\s*[:=]?\s*(?:er\s+)?"
    r"(?:(?:steget|faldet|forbedret)(?:\s+(?:yderligere|aktuelt))*\s+)?"
    r"(?:(?:til|på|aktuelt|nu|yderligere|er)\s+)*"
    rf"(?:(?:fra\s+)?{_NUMBER}(?:[ \t]*(?:{_UNIT}))?\s+til\s+)?"
    rf"(?P<qualifier><=|>=|[<>])?\s*(?P<number>{_NUMBER})"
    r"(?!\d|[.,]\d|\s*[-–]\s*\d)"
    rf"(?:[ \t]*(?P<unit>{_UNIT}))?"
    r"(?!\w)",
    re.IGNORECASE,
)

# Only for the test run of this file. In the system is the labs from the patient journals used.
LAB_HISTORY = {
    "2026-03-10": {
        "HbA1c":           {"value": 58,   "unit": "mmol/mol"},
        "Glucose_fasting": {"value": 8.4,  "unit": "mmol/L"},
        "LDL":             {"value": 2.9,  "unit": "mmol/L"},
        "HDL":             {"value": 0.9,  "unit": "mmol/L"},
        "Triglycerides":   {"value": 2.4,  "unit": "mmol/L"},
        "Creatinine":      {"value": 112,  "unit": "µmol/L"},
        "eGFR":            {"value": 56,   "unit": "mL/min/1.73m²"},
        "UACR":            {"value": 48,   "unit": "mg/g"},
        "Potassium":       {"value": 4.6,  "unit": "mmol/L"},
        "Vitamin_B12":     {"value": 185,  "unit": "pmol/L"},
    },
    "2024-02-27": {
        "HbA1c":           {"value": 57,   "unit": "mmol/mol"},
        "Glucose_fasting": {"value": 8.1,  "unit": "mmol/L"},
        "Cholesterol":     {"value": 5.4,  "unit": "mmol/L"},
        "LDL":             {"value": 3.2,  "unit": "mmol/L"},
        "HDL":             {"value": 1.0,  "unit": "mmol/L"},
        "Triglycerides":   {"value": 2.1,  "unit": "mmol/L"},
        "Creatinine":      {"value": 98,   "unit": "µmol/L"},
        "eGFR":            {"value": 68,   "unit": "mL/min/1.73m²"},
        "UACR":            {"value": 22,   "unit": "mg/g"},
        "Potassium":       {"value": 4.2,  "unit": "mmol/L"},
        "Sodium":          {"value": 140,  "unit": "mmol/L"},
        "ALAT":            {"value": 52,   "unit": "U/L"},
    },
    "2025-10-02": {
        "HbA1c":           {"value": 61,   "unit": "mmol/mol"},
        "Glucose_fasting": {"value": 9.0,  "unit": "mmol/L"},
        "Creatinine":      {"value": 108,  "unit": "µmol/L"},
        "eGFR":            {"value": 59,   "unit": "mL/min/1.73m²"},
        "UACR":            {"value": 39,   "unit": "mg/g"},
        "Hemoglobin":      {"value": 8.6,  "unit": "mmol/L"},
        "Vitamin_B12":     {"value": 210,  "unit": "pmol/L"},
    },
    "2023-01-18": {
        "HbA1c":           {"value": 49,   "unit": "mmol/mol"},
        "Glucose_fasting": {"value": 6.8,  "unit": "mmol/L"},
        "Cholesterol":     {"value": 4.9,  "unit": "mmol/L"},
        "LDL":             {"value": 2.5,  "unit": "mmol/L"},
        "HDL":             {"value": 1.2,  "unit": "mmol/L"},
        "Triglycerides":   {"value": 1.7,  "unit": "mmol/L"},
        "Creatinine":      {"value": 88,   "unit": "µmol/L"},
        "eGFR":            {"value": 79,   "unit": "mL/min/1.73m²"},
        "UACR":            {"value": "<5", "unit": "mg/g"},   # below detection limit
        "Potassium":       {"value": 4.0,  "unit": "mmol/L"},
        "Sodium":          {"value": 141,  "unit": "mmol/L"},
        "ALAT":            {"value": 38,   "unit": "U/L"},
        "Hemoglobin":      {"value": 9.4,  "unit": "mmol/L"},
        "Vitamin_B12":     {"value": 410,  "unit": "pmol/L"},
        "TSH":             {"value": 2.1,  "unit": "mIU/L"},
    },
    "2025-03-14": {
        "HbA1c":           {"value": 54,   "unit": "mmol/mol"},
        "Cholesterol":     {"value": 4.6,  "unit": "mmol/L"},
        "LDL":             {"value": 2.3,  "unit": "mmol/L"},   # e.g. after statin
        "HDL":             {"value": 1.1,  "unit": "mmol/L"},
        "Triglycerides":   {"value": 1.9,  "unit": "mmol/L"},
        "eGFR":            {"value": 63,   "unit": "mL/min/1.73m²"},
        "UACR":            {"value": 31,   "unit": "mg/g"},
        "ALAT":            {"value": 74,   "unit": "U/L"},
    },
    "2023-08-22": {
        "HbA1c":           {"value": 52,   "unit": "mmol/mol"},
        "Glucose_fasting": {"value": 7.2,  "unit": "mmol/L"},
        "eGFR":            {"value": 74,   "unit": "mL/min/1.73m²"},
        "UACR":            {"value": 12,   "unit": "mg/g"},
        "TSH":             {"value": 4.6,  "unit": "mIU/L"},
    },
    "2024-09-05": {
        "HbA1c":           {"value": 55,   "unit": "mmol/mol"},
        "Glucose_fasting": {"value": 7.9,  "unit": "mmol/L"},
        "Creatinine":      {"value": 103,  "unit": "µmol/L"},
        "eGFR":            {"value": 65,   "unit": "mL/min/1.73m²"},
        "Potassium":       {"value": 3.4,  "unit": "mmol/L"},
        "Sodium":          {"value": 136,  "unit": "mmol/L"},
        "TSH":             {"value": 3.2,  "unit": "mIU/L"},
    },
}


# ---------------------------------------------------------------- parsing

def sort_labs(labs):
    """Newest date first (ISO dates sort correctly as strings)."""
    return dict(sorted(labs.items(), reverse=True))


def to_float(x):
    if isinstance(x, (int, float)):
        return float(x)
    return float(str(x).strip().replace(",", "."))


def parse_value(x):
    """Parse a lab value that may carry a qualifier, e.g. '<5' (below detection limit).
    Returns (number, qualifier) where qualifier is '', '<', '<=', '>' or '>='."""
    if isinstance(x, (int, float)):
        return float(x), ""
    s = str(x).strip()
    for q in ("<=", ">=", "<", ">"):
        if s.startswith(q):
            return to_float(s[len(q):]), q
    return to_float(s), ""


# ---------------------------------------------------------------- units

def normalize_unit(unit):
    if unit is None:
        return None
    u = str(unit).strip().lower().replace(" ", "")
    u = u.replace("μ", "u").replace("µ", "u").replace("²", "2").replace(",", ".")
    return u


# (test, from_unit, to_unit) -> conversion. Keyed by test, since e.g.
# mg/dL -> mmol/L depends on the substance.
UNIT_CONVERSIONS = {
    ("HbA1c", "%", "mmol/mol"):              lambda v: (v - 2.15) * 10.929,
    ("Glucose_fasting", "mg/dl", "mmol/l"):  lambda v: v / 18.016,
    ("Creatinine", "mg/dl", "umol/l"):       lambda v: v * 88.42,
    ("Cholesterol", "mg/dl", "mmol/l"):      lambda v: v / 38.67,
    ("LDL", "mg/dl", "mmol/l"):              lambda v: v / 38.67,
    ("HDL", "mg/dl", "mmol/l"):              lambda v: v / 38.67,
    ("Triglycerides", "mg/dl", "mmol/l"):    lambda v: v / 88.57,
    ("UACR", "mg/g", "mg/mmol"):             lambda v: v / 8.84,
}


def check_units(test_name, lab_unit, ref_unit):
    """Return 'match', 'convertible', 'mismatch' or 'missing'."""
    lu, ru = normalize_unit(lab_unit), normalize_unit(ref_unit)
    if lu is None or ru is None:
        return "missing"
    if lu == ru:
        return "match"
    if (test_name, lu, ru) in UNIT_CONVERSIONS:
        return "convertible"
    return "mismatch"


def convert_to_reference_unit(test_name, value, lab_unit, ref_unit):
    lu, ru = normalize_unit(lab_unit), normalize_unit(ref_unit)
    if lu == ru:
        return value
    return UNIT_CONVERSIONS[(test_name, lu, ru)](value)


# ---------------------------------------------------------------- reference check

def evaluate(value, ref, qualifier=""):
    """Compare a measurement or its possible interval with a reference string."""
    ref = ref.strip()
    low, high = parse_ref(ref)
    if low is None and high is None:
        return "unknown", None

    minimum = -math.inf if qualifier.startswith("<") else value
    maximum = math.inf if qualifier.startswith(">") else value
    includes_minimum = qualifier != ">"
    includes_maximum = qualifier != "<"
    includes_low = not ref.startswith(">") or ref.startswith(">=")
    includes_high = not ref.startswith("<") or ref.startswith("<=")

    if low is not None:
        if maximum < low or (maximum == low and not (includes_maximum and includes_low)):
            return "low", maximum - low
    if high is not None:
        if minimum > high or (minimum == high and not (includes_minimum and includes_high)):
            return "high", minimum - high
    if low is not None and (minimum < low or (minimum == low and includes_minimum and not includes_low)):
        return "indeterminate", None
    if high is not None and (maximum > high or (maximum == high and includes_maximum and not includes_high)):
        return "indeterminate", None
    return "normal", 0.0


def check_test(name, entry, ref):
    """Check one lab entry ({'value', 'unit'}) against its reference ({'value', 'unit'})."""
    result = {
        "test": name,
        "raw_value": entry.get("value"),
        "unit": entry.get("unit"),
        "reference": ref["value"],
        "ref_unit": ref.get("unit"),
        "note": "",
    }

    try:
        value, qualifier = parse_value(entry.get("value"))
    except (TypeError, ValueError):
        result.update(status="unknown", note="value could not be parsed")
        return result

    unit_status = check_units(name, entry.get("unit"), ref.get("unit"))
    result["unit_status"] = unit_status
    if unit_status == "mismatch":
        result.update(status="unknown",
                      note=f"unit {entry.get('unit')} does not match reference {ref.get('unit')}")
        return result
    if unit_status == "convertible":
        value = convert_to_reference_unit(name, value, entry.get("unit"), ref.get("unit"))
        result["note"] = f"converted from {entry.get('unit')}"

    if not math.isfinite(value):
        result.update(status="unknown", note="non-finite value")
        return result

    status, diff = evaluate(value, ref["value"], qualifier)
    if status == "indeterminate":
        note = "qualified result crosses the reference boundary"
        result["note"] = " · ".join(filter(None, (result["note"], note)))
    result.update(status=status, value=value, qualifier=qualifier, difference=diff)
    return result


def check_difference(lab, reference):
    """Check all tests for a single lab date: lab = {test: {'value', 'unit'}}."""
    return {name: check_test(name, lab[name], ref)
            for name, ref in reference.items() if name in lab}


# ---------------------------------------------------------------- visit validation

def text_lab_entries(text):
    """Yield current measurements from free text, using reference units for omitted units."""
    for match in _LAB_MENTION.finditer(text):
        if _HISTORICAL_BEFORE.search(text, 0, match.start()) or _HISTORICAL_AFTER.match(text, match.end()):
            continue
        test = next(test for test in _LAB_NAMES if match[test] is not None)
        value = (match["qualifier"] or "") + match["number"]
        unit = match["unit"]
        if unit and unit.startswith("["):
            unit = unit[1:-1].strip()
        yield test, value, unit or REFERENCE[test]["unit"]


def _measurement_error(result):
    if result.get("unit_status") == "missing":
        return "missing unit"
    if result["status"] == "unknown":
        return result["note"]
    return ""


def _needs_plausibility_review(test, result):
    """Return whether the measurement lies entirely outside the review limits."""
    value, qualifier = result["value"], result["qualifier"]
    lo, hi = PLAUSIBLE.get(test, (-math.inf, math.inf))
    return ((value < lo and not qualifier.startswith(">"))
            or (value > hi and not qualifier.startswith("<"))
            or (value == lo and qualifier == "<")
            or (value == hi and qualifier == ">"))


def _matches_measurement(first, second):
    a, b = first["value"], second["value"]
    qa, qb = first["qualifier"], second["qualifier"]
    if not qa and not qb:
        if math.isclose(a, b, rel_tol=1e-12):
            return True
        if normalize_unit(first["unit"]) == normalize_unit(second["unit"]):
            return False
        # A conversion may differ by the rounding of either reported value.
        rounding = 0.0
        for result in (first, second):
            raw = Decimal(str(result["raw_value"]).replace(",", "."))
            half_step = float(Decimal("0.5").scaleb(raw.as_tuple().exponent))
            args = result["unit"], result["ref_unit"]
            rounding += (convert_to_reference_unit(result["test"], half_step, *args)
                         - convert_to_reference_unit(result["test"], 0, *args))
        return abs(a - b) <= rounding
    if qa.startswith(">") or qb.startswith("<"):
        a, b, qa, qb = b, a, qb, qa
    if (qa.startswith("<") and qb.startswith("<")) or (qa.startswith(">") and qb.startswith(">")):
        return True
    return a > b or (a == b and qa != "<" and qb != ">")


def validate_visit_labs(visits, reference=REFERENCE):
    """Build summary flags from (note_id, date, free text, structured lab entries)."""
    flags = []
    seen = {}  # Valid structured measurements per date and test.
    for note_id, date, text, entries in visits:
        structured = {}
        text_entries = dict.fromkeys(text_lab_entries(text))
        for source, measurements in (("lab result", entries), ("free text", text_entries)):
            for index, (test, value, unit) in enumerate(measurements):
                ref = reference[test]
                result = check_test(test, {"value": value, "unit": unit}, ref)
                base = {
                    "note_id": note_id, "date": date, "test": test, "value": value, "unit": unit or "",
                    "reference": f'{ref["value"]} {ref["unit"]}',
                }
                error = _measurement_error(result)
                if error:
                    flags.append({**base, "status": "data_error", "detail": f"{source}: {error}"})
                    continue
                if _needs_plausibility_review(test, result):
                    flags.append({**base, "status": "review_required",
                                  "detail": "implausible value, verify result",
                                  "measurements": [(note_id, date, index)] if source == "lab result" else []})
                if source == "free text":
                    candidates = structured.get(test, [])
                    if candidates and not any(_matches_measurement(lab, result) for lab in candidates):
                        reported = ", ".join(f'{lab["raw_value"]} {lab["unit"]}' for lab in candidates)
                        flags.append({**base, "status": "conflict_detected",
                                      "detail": f"free text differs from lab result in the same note: {reported}",
                                      "source": source, "compared_values": reported,
                                      "measurements": [lab["measurement"] for lab in candidates]})
                    continue

                result["measurement"] = (note_id, date, index)
                structured.setdefault(test, []).append(result)
                previous = seen.setdefault((date, test), [])
                conflicts = [lab for lab in previous if not _matches_measurement(lab, result)]
                if conflicts:
                    others = ", ".join(dict.fromkeys(f'{lab["raw_value"]} {lab["unit"]}' for lab in conflicts))
                    flags.append({**base, "status": "conflict_detected",
                                  "detail": f"different result on the same date: {others}",
                                  "source": source, "compared_values": others,
                                  "measurements": [result["measurement"]] + [lab["measurement"] for lab in conflicts]})
                previous.append(result)
                if result["status"] in ("high", "low"):
                    flags.append({**base, "status": "out_of_range",
                                  "detail": "over reference" if result["status"] == "high" else "under reference"})
                elif result["status"] == "indeterminate":
                    flags.append({**base, "status": "indeterminate", "detail": result["note"]})
    return flags


# ---------------------------------------------------------------- history

def parse_ref(ref):
    """Return (low, high) numeric bounds of a reference string; None where open."""
    ref = ref.strip()
    try:
        if ref.startswith("<"):
            return None, to_float(ref.lstrip("<="))
        if ref.startswith(">"):
            return to_float(ref.lstrip(">=")), None
        if "-" in ref:
            lo, hi = ref.rsplit("-", 1)
            return to_float(lo), to_float(hi)
    except ValueError:
        pass
    return None, None


def build_history(labs, reference):
    """All measurements per test, oldest first, for the history chart."""
    history = {}
    for name, ref in reference.items():
        low, high = parse_ref(ref["value"])
        points = []
        for d in sorted(labs):
            if name not in labs[d]:
                continue
            res = check_test(name, labs[d][name], ref)
            points.append({
                "date": d,
                "value": res.get("value"),          # numeric (converted to ref unit), None if unparseable
                "raw": str(res["raw_value"]),
                "qualifier": res.get("qualifier", ""),
                "status": res["status"],
            })
        history[name] = {
            "unit": ref.get("unit"),
            "reference": ref["value"],
            "low": low,
            "high": high,
            "points": points,
        }
    return history


# ---------------------------------------------------------------- time travel

def get_lab_dates(labs):
    """All lab dates, newest first."""
    return sorted(labs.keys(), reverse=True)


def resolve_date(labs, as_of=None):
    """Pick the lab date to show: the newest date on or before `as_of`
    (or the newest date overall if as_of is None or earlier than all labs)."""
    dates = get_lab_dates(labs)
    if not dates:
        return None
    if as_of is None:
        return dates[0]
    for d in dates:
        if d <= as_of:
            return d
    return dates[-1]


def labs_as_of(labs, reference, as_of=None):
    """Build the lab overview as it looked on `as_of` (ISO date string).

    Colour per test:
      'in-range'  (green) – measured on the selected date and within reference
      'out-range' (red)   – measured on the selected date and outside reference
      'indeterminate' (gray) – a qualified result crosses the reference boundary
      'missing'   (purple) – not measured on the selected date; shows the most
                            recent older result (with its date) if there is one
    """
    dates = get_lab_dates(labs)
    selected = resolve_date(labs, as_of)

    rows = []
    for name, ref in reference.items():
        # most recent date <= selected that contains this test
        found = next((d for d in dates if selected and d <= selected and name in labs[d]), None)

        if found is None:
            rows.append({
                "test": name, "display_value": None, "unit": ref.get("unit"),
                "reference": ref["value"], "ref_unit": ref.get("unit"),
                "status": "missing", "color": "missing", "date": None,
                "from_older": False, "flag": "", "note": "",
            })
            continue

        res = check_test(name, labs[found][name], ref)
        from_older = found != selected

        if from_older:
            color = "missing"
        elif res["status"] == "normal":
            color = "in-range"
        elif res["status"] == "indeterminate":
            color = "indeterminate"
        else:  # high, low, or unknown (e.g. unit mismatch) -> needs attention
            color = "out-range"

        flag = {"high": "↑", "low": "↓"}.get(res["status"], "")

        rows.append({
            "test": name,
            "display_value": res["raw_value"],
            "unit": res["unit"],
            "reference": ref["value"],
            "ref_unit": ref.get("unit"),
            "status": res["status"],
            "color": color,
            "date": found,
            "from_older": from_older,
            "flag": flag,
            "note": res.get("note", ""),
        })

    # navigation: dates are newest first
    idx = dates.index(selected) if selected in dates else None
    older = dates[idx + 1] if idx is not None and idx + 1 < len(dates) else None
    newer = dates[idx - 1] if idx is not None and idx > 0 else None

    return {"rows": rows, "dates": dates, "selected": selected,
            "older": older, "newer": newer,
            "history": build_history(labs, reference)}


def main():
    for as_of in (None, "2025-03-14", "2023-01-18"):
        overview = labs_as_of(LAB_HISTORY, REFERENCE, as_of)
        print(f"\n=== {overview['selected']}  (older: {overview['older']}, newer: {overview['newer']})")
        for r in overview["rows"]:
            extra = f" [from {r['date']}]" if r["from_older"] else ""
            print(f"{r['color']:10} {r['test']:16} {r['display_value']} {r['unit'] or ''} "
                  f"{r['flag']} (ref {r['reference']}){extra} {r['note']}")


if __name__ == "__main__":
    main()
