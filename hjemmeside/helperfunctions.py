import json
from datetime import date
from pathlib import Path
 
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BASE_DIR = Path(__file__).resolve().parent
DARK_BLUE = "#1f3a5f"
MUTED = "#6b7280"
TARGET = 53  # mmol/mol, typical treatment target for type 1
 

def get_patient():
    return {
        "name": "Nicky Vetterstein",
        "cpr": "110195-XXXX",
    }

def get_summary():
    return "Type 1 diabetes, diagnosed 2012. Stable on insulin pump."

def get_labs():
    return [
        {"test": "HbA1c", "value": 58, "unit": "mmol/mol", "reference": [48,58]},
        {"test": "Blood pressure", "value": "120/80", "unit": "mmHg", "reference": "130/80"},
        {"test": "Total cholesterol", "value": 4.4, "unit": "mmol/L", "reference": 4.5},
        {"test": "LDL cholesterol", "value": 2.4, "unit": "mmol/L", "reference": 2.5},
    ]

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