"""Draws the writeup's two charts from competition/results: python competition/writeup/charts.py competition/writeup"""
import csv, json, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
BLUE, GRAY, INK, MUTED = "#257de0", "#b8b8b8", "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

rows = list(csv.DictReader(open("competition/results/held_out.csv")))
per_pass = defaultdict(lambda: defaultdict(int)); count = defaultdict(int)
for r in rows:
    if r["protocol"] == "A":
        per_pass[r["model"]][r["pass"]] += int(r["success"]); count[r["model"]] += 1
models = [("base", "Base\nQwen4"), ("grpo-from-base-60", "RL from\nbase"), ("sft1", "SFT\nround 1"),
          ("sft2", "SFT\nround 2"), ("sft3", "SFT\nround 3"), ("step20", "SFT 3 +\nRL (submitted)")]
fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
for i, (key, label) in enumerate(models):
    passes = [100 * v / 146 for v in per_pass[key].values()]
    mean = 100 * sum(per_pass[key].values()) / count[key]
    color = BLUE if key in ("sft1", "sft2", "sft3", "step20") else GRAY
    ax.bar(i, mean, width=0.6, color=color, zorder=2)
    ax.scatter([i] * len(passes), passes, s=14, color=INK, zorder=3, linewidths=0)
    ax.text(i, max(passes + [mean]) + 1.2, f"{mean:.1f}%", ha="center", color=INK, fontsize=10)
ax.set_xticks(range(len(models)), [m[1] for m in models], fontsize=9.5)
ax.set_ylim(0, 45); ax.set_ylabel("held-out tasks solved (%)")
ax.yaxis.grid(True, color="#e6e6e6", zorder=0); ax.tick_params(axis="x", length=0)
ax.set_title("Held-out pass rate, 146 WebArena tasks", loc="left", color=INK, fontsize=12)
fig.text(0.01, 0.01, "Bars: mean of 3 greedy passes. Dots: each pass.", color=MUTED, fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{OUT}/held-out.png"); plt.close(fig)

h = json.load(open("competition/results/grpo-opd-trainer_state.json"))["log_history"]
train = [(e["step"], 100 * e["outcome/solve_rate"]) for e in h if "outcome/solve_rate" in e]
evals = [(e["step"], 100 * e["eval_outcome/solve_rate"]) for e in h if "eval_outcome/solve_rate" in e]
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
xs, ys = zip(*train)
smooth = [sum(ys[max(0, i - 4):i + 1]) / len(ys[max(0, i - 4):i + 1]) for i in range(len(ys))]
ax.plot(xs, ys, color=BLUE, alpha=0.25, lw=1.2)
ax.plot(xs, smooth, color=BLUE, lw=2, label="training tasks (5-step mean)")
ex, ey = zip(*evals)
ax.plot(ex, ey, color=INK, lw=2, marker="o", ms=5, label="held-out read-only tasks (in-run eval)")
ax.axvline(20, color=MUTED, lw=1, ls=":"); ax.text(20.5, 5, "step 20, submitted", color=MUTED, fontsize=9)
ax.set_xlabel("RL step"); ax.set_ylabel("episodes solved (%)"); ax.set_ylim(0, 60)
ax.yaxis.grid(True, color="#e6e6e6"); ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Solve rate during RL from SFT round 3", loc="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(f"{OUT}/rl-curve.png"); plt.close(fig)
print(train[:3], evals)
