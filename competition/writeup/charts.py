"""Draws the writeup's three charts from competition/results: python competition/writeup/charts.py competition/writeup"""
import csv, json, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
BLUE, SLATE, GRAY, INK, MUTED = "#257de0", "#9aa4b2", "#b8b8b8", "#191919", "#666666"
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

ro_ids = {json.loads(line)["task_id"] for line in open("bro_webarena/data/read_only/test.jsonl") if line.strip()}
pb_pass = defaultdict(lambda: defaultdict(int)); pb_count = defaultdict(int)
pa_ro = defaultdict(lambda: defaultdict(int)); pa_mut = defaultdict(lambda: defaultdict(int))
for r in rows:
    if r["protocol"] == "B":
        pb_pass[r["model"]][r["pass"]] += int(r["success"]); pb_count[r["model"]] += 1
    elif r["protocol"] == "A":
        bucket = pa_ro if int(r["task_id"]) in ro_ids else pa_mut
        bucket[r["model"]][r["pass"]] += int(r["success"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.0), dpi=200, sharey=True,
                               gridspec_kw={"width_ratios": [1.05, 1.0]})
pb_models = [("base", "Base\nQwen4"), ("sft3", "SFT\nround 3"),
             ("step20", "Step 20\n(submitted)"), ("step50", "Step 50")]
for i, (key, label) in enumerate(pb_models):
    passes = [100 * v / len(ro_ids) for v in pb_pass[key].values()]
    mean = 100 * sum(pb_pass[key].values()) / pb_count[key]
    ax1.bar(i, mean, width=0.58, color=GRAY if key == "base" else BLUE, zorder=2)
    ax1.scatter([i] * len(passes), passes, s=14, color=INK, zorder=3, linewidths=0)
    ax1.text(i, max(passes + [mean]) + 1.3, f"{mean:.1f}%", ha="center", color=INK, fontsize=9.5)
ax1.set_xticks(range(len(pb_models)), [m[1] for m in pb_models], fontsize=9)
ax1.set_ylim(0, 52); ax1.set_ylabel("held-out tasks solved (%)")
ax1.yaxis.grid(True, color="#e6e6e6", zorder=0); ax1.tick_params(axis="x", length=0)
ax1.set_title("Protocol B: 75 read-only (sampled)", loc="left", color=INK, fontsize=11)

pa_models = [("base", "Base\nQwen4"), ("sft3", "SFT\nround 3"), ("step20", "Step 20\n(submitted)")]
w, n_ro, n_mut = 0.34, len(ro_ids), 146 - len(ro_ids)
for i, (key, label) in enumerate(pa_models):
    for j, (bucket, n_tasks, color, lbl) in enumerate(
        [(pa_ro, n_ro, BLUE, "Read-only (75)"), (pa_mut, n_mut, SLATE, "Mutating (71)")]
    ):
        x = i + (j - 0.5) * w
        passes = [100 * v / n_tasks for v in bucket[key].values()]
        mean = sum(passes) / len(passes)
        ax2.bar(x, mean, width=w * 0.92, color=color, label=lbl if i == 0 else None, zorder=2)
        ax2.scatter([x] * len(passes), passes, s=12, color=INK, zorder=3, linewidths=0)
        ax2.text(x, max(passes + [mean]) + 1.3, f"{mean:.1f}%", ha="center", color=INK, fontsize=8.8)
ax2.set_xticks(range(len(pa_models)), [m[1] for m in pa_models], fontsize=9)
ax2.yaxis.grid(True, color="#e6e6e6", zorder=0); ax2.tick_params(axis="x", length=0)
ax2.legend(frameon=False, fontsize=8.8, loc="upper left")
ax2.set_title("Protocol A: read-only vs. mutating (greedy)", loc="left", color=INK, fontsize=11)

fig.text(0.01, 0.01, "Bars: mean of 3 passes. Dots: each pass. RL trained on read-only tasks only.", color=MUTED, fontsize=8.5)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/read-only-split.png"); plt.close(fig)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.0), dpi=200,
                               gridspec_kw={"width_ratios": [1.35, 1.0]})
bench = [
    ("WebVoyager\n(full 535)", 45.2, 69.9),
    ("WebVoyager\n(150 slice)", 46.7, 78.0),
    ("WebVoyager\n(held-out 385)", 44.7, 66.8),
    ("Online-Mind2Web\n(300)", 22.7, 33.3),
]
w = 0.36
for i, (label, old_v, new_v) in enumerate(bench):
    ax1.bar(i - w / 2, old_v, width=w * 0.92, color=GRAY, label="Qwen3.6-35B-A3B (2-bit)" if i == 0 else None, zorder=2)
    ax1.bar(i + w / 2, new_v, width=w * 0.92, color=BLUE, label="Qwen4-35B-A3B step 20 (2-bit)" if i == 0 else None, zorder=2)
    ax1.text(i - w / 2, old_v + 1.5, f"{old_v:.1f}%", ha="center", color=MUTED, fontsize=8.5)
    ax1.text(i + w / 2, new_v + 1.5, f"{new_v:.1f}%", ha="center", color=INK, fontsize=8.8, fontweight="bold")
ax1.set_xticks(range(len(bench)), [b[0] for b in bench], fontsize=8.8)
ax1.set_ylim(0, 104); ax1.set_ylabel("tasks solved (%)")
ax1.yaxis.grid(True, color="#e6e6e6", zorder=0); ax1.tick_params(axis="x", length=0)
ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
ax1.set_title("Live-web pass rate (out-of-distribution)", loc="left", color=INK, fontsize=11)

speed = [
    ("WebVoyager\n(full 535)", 45.6, 24.1),
    ("WebVoyager\n(150 slice)", 43.7, 20.7),
    ("Online-Mind2Web\n(300)", 54.3, 45.4),
]
for i, (label, old_t, new_t) in enumerate(speed):
    ax2.bar(i - w / 2, old_t, width=w * 0.92, color=GRAY, zorder=2)
    ax2.bar(i + w / 2, new_t, width=w * 0.92, color=BLUE, zorder=2)
    ax2.text(i - w / 2, old_t + 1.2, f"{old_t:.1f}s", ha="center", color=MUTED, fontsize=8.5)
    ax2.text(i + w / 2, new_t + 1.2, f"{new_t:.1f}s", ha="center", color=INK, fontsize=8.8, fontweight="bold")
ax2.set_xticks(range(len(speed)), [s[0] for s in speed], fontsize=8.8)
ax2.set_ylim(0, 68); ax2.set_ylabel("median time per task (s)")
ax2.yaxis.grid(True, color="#e6e6e6", zorder=0); ax2.tick_params(axis="x", length=0)
ax2.set_title("Median time per task (lower is faster)", loc="left", color=INK, fontsize=11)

fig.text(0.01, 0.01, "Apple M4 Max (36 GB), Splash 12 GB cap, text-only, 25-step / 240 s cap. Zero domain overlap with WebArena.", color=MUTED, fontsize=8.2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/live-web.png"); plt.close(fig)
print(train[:3], evals)
