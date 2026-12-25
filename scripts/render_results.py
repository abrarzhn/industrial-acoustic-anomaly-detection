"""Regenerate the benchmark figure from the archived aggregate metrics CSV."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root / "results/aggregate_metrics.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
chosen = [next(r for r in rows if r["system"].startswith(name) and r["cohort"] == "official")
          for name in ("Augmentation", "Primary frozen")]
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "svg.fonttype":"none"})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), facecolor="white")
for ax, field, title in zip(axes, ("flat_id_auc_pct", "flat_id_pauc_pct"), ("ROC-AUC (%)", "Standardized partial AUC (%)")):
    values = [float(r[field]) for r in chosen]
    ax.barh([0,1], values, color=["#92a7bd","#007d80"], height=.54)
    for i, val in enumerate(values):
        ax.text(val-1.5, i, f"{val:.2f}%", color="white" if i else "#20384c", ha="right", va="center", fontweight="bold")
    ax.set_yticks([0,1], ["Earlier model","Frozen router"])
    ax.set_xlim(0,100)
    ax.set_xticks([0,25,50,75,100])
    ax.set_title(title, fontweight="bold", loc="left", fontsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dfe5eb", linewidth=.8)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.tick_params(length=0, colors="#344d61")
fig.suptitle("Historical official evaluation  |  7,103 recordings · 18 machine IDs", fontsize=14, fontweight="bold", x=.06, ha="left", color="#172c40")
fig.text(.06,.04,"Retrospective benchmark; identical historical cohort. See aggregate_metrics.csv for full-precision values.", fontsize=9, color="#456171")
fig.subplots_adjust(left=.18,right=.97,top=.73,wspace=.56,bottom=.20)
fig.savefig(root/"assets/benchmark.svg",facecolor="white",metadata={"Date":None})
