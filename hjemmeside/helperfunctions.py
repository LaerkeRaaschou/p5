import io
import json
from datetime import date
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")  # no GUI backend – needed when plotting inside a web server
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from labs import LAB_HISTORY, REFERENCE, labs_as_of, build_history

BASE_DIR = Path(__file__).resolve().parent
DARK_BLUE = "#1f3a5f"
MUTED = "#6b7280"
RED = "#d64545"
TARGET = 53  # mmol/mol, typical treatment target for type 1
 

def get_patient():
    return {
        "name": "Nicky Vetterstein",
        "cpr": "110195-XXXX",
    }

def get_summary():
    return "Type 1 diabetes, diagnosed 2012. Stable on insulin pump."

def get_labs(as_of=None):
    """Lab overview as of a date (ISO 'YYYY-MM-DD'); None = newest.
    Returns {'rows', 'dates', 'selected', 'older', 'newer'}."""
    return labs_as_of(LAB_HISTORY, REFERENCE, as_of)

def get_hba1c(json_path=BASE_DIR / "data" /"hba1c.json",
               out_path=BASE_DIR / "static" / "img" / "hba1c.png"):
    if out_path.exists():
        return "static/img/hba1c.png"
    
    with open(json_path, 'r') as f:
        monitoring = json.load(f)

    print(monitoring)
    dates = []
    values = []
    for entry in monitoring:
        dates.append(entry["dato"])
        values.append(entry["hba1c"])
    print(dates)
    print(values)
    fig, ax = plt.subplots(figsize=(8, 10), dpi=150)
 
    ax.plot(dates, values, color=DARK_BLUE, linewidth=2)
    ax.axhline(TARGET, color=MUTED, linewidth=1, linestyle="--")
    ax.text(dates[0], TARGET - 0.4, f"Target {TARGET}", color=MUTED, fontsize=9)
 
    # Latest value as a marker + label
    ax.scatter(dates[-1], values[-1], color=DARK_BLUE, s=30, zorder=3)
    ax.annotate(f"{values[-1]:.0f}", (dates[-1], values[-1]),
                xytext=(6, 6), textcoords="offset points",
                fontsize=10, color="#111827")
 
    ax.set_ylabel("HbA1c (mmol/mol)", color="#374151")
    ax.set_ylim(48, 68)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
 
    # Quiet axes and grid
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d1d5db")
    ax.tick_params(colors="#374151", labelsize=9)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
 
    fig.patch.set_alpha(0)       # transparent so it sits on your box background
    ax.set_facecolor("none")
    fig.tight_layout()
 
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, transparent=True)
    plt.close(fig)
    return out_path

def plot_lab_history(test, selected=None):
    """PNG (bytes) of all measurements for one lab test, same style as the hba1c plot."""
    h = build_history(LAB_HISTORY, REFERENCE)[test]
    points = [p for p in h["points"] if p["value"] is not None]

    fig, ax = plt.subplots(figsize=(7, 3), dpi=150)

    if points:
        dates = [date.fromisoformat(p["date"]) for p in points]
        values = [p["value"] for p in points]
        colors = [DARK_BLUE if p["status"] == "normal" else RED for p in points]

        ax.plot(dates, values, color=DARK_BLUE, linewidth=1.5)
        ax.scatter(dates, values, color=colors, s=20, zorder=3)

        # Reference limit(s) as dashed lines, like the "Target" line
        for limit in (h["low"], h["high"]):
            if limit is not None:
                ax.axhline(limit, color=MUTED, linewidth=1, linestyle="--")
                ax.text(dates[0], limit, f"Ref {limit:g}", color=MUTED, fontsize=8, va="bottom")

        # Label the latest value and the selected date
        for p, d, v in zip(points, dates, values):
            if p["date"] == selected:
                ax.axvline(d, color=DARK_BLUE, linewidth=1, linestyle=":", alpha=0.4)
                ax.scatter(d, v, s=90, facecolors="none", edgecolors=DARK_BLUE, zorder=4)
            if p["date"] == selected or p is points[-1]:
                ax.annotate(p["raw"], (d, v), xytext=(6, 6), textcoords="offset points",
                            fontsize=9, color="#111827")
    else:
        ax.text(0.5, 0.5, "No measurements", transform=ax.transAxes,
                ha="center", color=MUTED)

    ax.set_ylabel(h["unit"] or "", color="#374151")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    # Quiet axes and grid (same as get_hba1c)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d1d5db")
    ax.tick_params(colors="#374151", labelsize=8)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    plt.close(fig)
    return buf.getvalue()

def get_prediction():
    return "Next control visit recommended in 3 months."

def get_journal():
    with open('data/nicky_vetterstein.json', 'r') as f:
        journal = json.load(f)
    return journal

def get_timeline():
    return ""


if __name__ == "__main__":
    get_hba1c()