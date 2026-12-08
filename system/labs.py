"""Lab evaluation: compare lab results with reference intervals, check units,
and build the lab overview for a given date (with fallback to older results)."""

# Hardcoded reference levels
REFERENCE = {
    "HbA1c":           {"value": "<53",      "unit": "mmol/mol"},
    "Glucose_fasting": {"value": "4.2-6.0",  "unit": "mmol/L"},
    "Cholesterol":     {"value": "<5.0",     "unit": "mmol/L"},
    "LDL":             {"value": "<2.6",     "unit": "mmol/L"},
    "HDL":             {"value": ">1.0",     "unit": "mmol/L"},
    "Triglycerides":   {"value": "<2.0",     "unit": "mmol/L"},
    "Creatinine":      {"value": "60-105",   "unit": "µmol/L"},
    "eGFR":            {"value": ">60",      "unit": "mL/min/1.73m²"},
    "UACR":            {"value": "<3",       "unit": "mg/mmol"},
    "Potassium":       {"value": "3.5-4.4",  "unit": "mmol/L"},
    "Sodium":          {"value": "137-145",  "unit": "mmol/L"},
    "ALAT":            {"value": "10-70",    "unit": "U/L"},
    "Hemoglobin":      {"value": "8.3-10.5", "unit": "mmol/L"},
    "Vitamin_B12":     {"value": "200-600",  "unit": "pmol/L"},
    "TSH":             {"value": "0.3-4.0",  "unit": "mIU/L"},
}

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

def evaluate(value, ref):
    """Compare one numeric value with a reference string.
    Returns (status, difference) with status 'normal', 'high', 'low' or 'unknown'."""
    ref = ref.strip()

    if ref.startswith("<"):
        inclusive = ref.startswith("<=")
        limit = to_float(ref.lstrip("<="))
        ok = value <= limit if inclusive else value < limit
        return ("normal", 0.0) if ok else ("high", value - limit)

    if ref.startswith(">"):
        inclusive = ref.startswith(">=")
        limit = to_float(ref.lstrip(">="))
        ok = value >= limit if inclusive else value > limit
        return ("normal", 0.0) if ok else ("low", value - limit)

    if "-" in ref:
        low_str, high_str = ref.rsplit("-", 1)
        low, high = to_float(low_str), to_float(high_str)
        if value < low:
            return "low", value - low
        if value > high:
            return "high", value - high
        return "normal", 0.0

    return "unknown", None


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

    status, diff = evaluate(value, ref["value"])
    result.update(status=status, value=value, qualifier=qualifier, difference=diff)
    return result


def check_difference(lab, reference):
    """Check all tests for a single lab date: lab = {test: {'value', 'unit'}}."""
    return {name: check_test(name, lab[name], ref)
            for name, ref in reference.items() if name in lab}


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