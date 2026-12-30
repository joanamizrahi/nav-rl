#!/usr/bin/env python
"""The pilot gate (2026-12-28): K=8 (ours_fn) vs K=4 (ours_fn_k4) after 30k steps, next to the OLD runs over their
first 30k steps (ours 56658230 = 3 frames / 8 moves with the stale-stack bug; paper_recipe 56658231 = the published
recipe: 1 frame / 1 move). The decision rule agreed on 27 Dec: K=8 continues unless it is clearly unhealthy and K=4
is not (World Model/rebuttal/DECISION_SHEET_1226.md, D8).

Gate items (each printed per run at the end of the window, old runs at the same step):
  passes per update >= 3       (logs: n_updates per rollout; target_kl is off so this should be 10)
  explained variance >= 0.2 and rising
  CNN size flat                 (train/cnn_norm_pi, train/cnn_norm_vf: pre-LayerNorm feature size; new runs only)
  no collapse                   (clip_fraction < 0.3, approx_kl not exploding)
  curriculum distance           (curriculum/goal_dist, vs old ours at the same step; old ours had the bug)
  plan length                   (diag/step_m x K = metres per decision; the bug rewarded creeping)
  off-frame scoring             (diag/off_frame_frac, diag/collision_off_frame, diag/box_memory_miss: last move of a chunk)

Expanse login node:
    for j in 56754885 56754886 56658230 56658231; do bash scripts/expanse/s3pull.sh logs $j 1 >/dev/null; done
    python scripts/expanse/pilot_gate.py      -> ~/wn/outputs/pics/pilot_gate.png + table (pilot_gate.txt)
"""
import argparse
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

PROJECT = "worldnav-1124"
MAXSTEP = 31000
ALT = {"56658230": "ours", "56658231": "paper_recipe"}   # names given on wandb by wandb_compare.py --rename
RUNS = [  # job, label, colour, K (moves per decision)
    ("56754885", "PILOT K=8 ours_fn (fixed code)", "#1f8a70", 8),
    ("56754886", "PILOT K=4 ours_fn_k4 (fixed code)", "#2b6cb0", 4),
    ("56658230", "old ours K=8 (stale-stack bug), first 30k", "#9aa5a0", 8),
    ("56658231", "paper recipe (1 frame, 1 move), first 30k", "#7a4fb5", 1),
]
PANELS = [
    ("train/explained_variance", "explained variance (value net; >=0.2 and rising)"),
    ("train/clip_fraction", "clip fraction (< 0.3; brake is off)"),
    ("train/approx_kl", "approx KL per update"),
    ("train/value_loss", "value loss"),
    ("train/cnn_norm_pi", "policy CNN raw feature size (flat = good)"),
    ("train/cnn_norm_vf", "value CNN raw feature size (flat = good)"),
    ("curriculum/goal_dist", "curriculum goal distance (m)"),
    ("rollout/ep_rew_mean", "mean episode reward"),
    ("PLAN_M", "metres per decision = metres per move x K"),
    ("diag/step_m", "metres per move (max 0.25)"),
    ("reward/collision", "collision penalty per step (closer to 0 = better)"),
    ("reward/semantic", "bad-terrain penalty per step (closer to 0 = better)"),
    ("diag/off_frame_frac", "footprint off the image (last move of a plan)"),
    ("diag/collision_off_frame", "crash box off the image (last move of a plan)"),
    ("train/std", "action noise std"),
]


def log_passes(job):
    p = Path(os.path.expanduser(f"~/wn/s3logs/job_{job}/slurm.out"))
    if not p.exists():
        return None, None
    rows, last_n, ts, stops = [], None, None, 0
    for line in p.read_text(errors="replace").splitlines():
        if "Early stopping at step" in line:
            stops += 1
        m = re.search(r"total_timesteps\s*\|\s*(\d+)", line)
        if m:
            ts = int(m.group(1))
        m = re.search(r"n_updates\s*\|\s*(\d+)", line)
        if m:
            n = int(m.group(1))
            if last_n is not None and ts is not None and ts <= MAXSTEP:
                rows.append((ts, n - last_n))
            last_n = n
    return rows, stops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/wn/outputs/pics/pilot_gate.png"))
    ap.add_argument("--maxstep", type=int, default=31000,
                    help="2026-12-30: read each run up to this step (31000 = the pilots; 152000 = phase 1 of the final runs)")
    ap.add_argument("--runs", default="", help='2026-12-28: "job:label:K,job:label:K,..." replaces the built-in list '
                                                '(e.g. pilot 2 next to pilot 1 K=4)')
    a = ap.parse_args()
    global RUNS, MAXSTEP
    MAXSTEP = a.maxstep
    if a.runs:
        cols = ["#1f8a70", "#2b6cb0", "#c8553d", "#9aa5a0", "#7a4fb5", "#e0a030"]
        RUNS = [(j, lab, cols[i % len(cols)], int(k))
                for i, (j, lab, k) in enumerate(x.split(":") for x in a.runs.split(","))]
    api = wandb.Api()
    found = {}
    for r in api.runs(f"{api.default_entity}/{PROJECT}"):
        for j, *_ in RUNS:
            if r.name.endswith(f"-j{j}") or r.name.endswith(f"_j{j}") or r.name == ALT.get(j) \
                    or str(r.config.get("run_label", "")).endswith(f"j{j}"):
                found[j] = r
    fig, axes = plt.subplots(4, 4, figsize=(24, 18)); axes = axes.ravel()
    lines = []
    for j, label, col, K in RUNS:
        if j not in found:
            lines.append(f"{label}: NOT FOUND on wandb ({PROJECT})"); continue
        h = found[j].history(keys=None, samples=6000, pandas=True)
        sk = next((k for k in ("global_step", "time/total_timesteps", "_step") if k in h), None)
        h = h[h[sk] <= MAXSTEP]
        if "diag/step_m" in h:
            h["PLAN_M"] = h["diag/step_m"] * K
        row = {}
        for i, (k, title) in enumerate(PANELS):
            if k not in h or h[k].notna().sum() == 0:
                continue
            m = h[k].notna()
            axes[i].plot(h[sk][m], h[k][m].rolling(5, center=True, min_periods=1).mean(), color=col, lw=1.6,
                         label=label)
            axes[i].set_title(title, fontsize=10, loc="left"); axes[i].grid(alpha=0.3)
            v = h[k][m].to_numpy()
            q = max(1, len(v) // 4)
            row[k] = (float(np.median(v[:q])), float(np.median(v[-q:])))      # first quarter, last quarter
        pr, stops = log_passes(j)
        if pr:
            x = np.array([e[0] for e in pr]); y = np.array([e[1] for e in pr])
            axes[15].plot(x, y, ".-", color=col, ms=3, lw=0.8, label=label)
        axes[15].set_title("passes per update (of 10), from the logs", fontsize=10, loc="left")
        axes[15].grid(alpha=0.3)
        g = lambda k: row.get(k, (float("nan"), float("nan")))
        ev0, ev1 = g("train/explained_variance"); cf = g("train/clip_fraction")[1]; kl = g("train/approx_kl")[1]
        n0, n1 = g("train/cnn_norm_pi"); v0, v1 = g("train/cnn_norm_vf")
        gd = g("curriculum/goal_dist")[1]; st = g("diag/step_m")[1]; of = g("diag/off_frame_frac")[1]
        cof = g("diag/collision_off_frame")[1]
        passes = float(np.mean([e[1] for e in pr])) if pr else float("nan")
        lines.append(
            f"{label}\n"
            f"   passes/update {passes:5.2f} (early stops {stops})   explained variance {ev0:+.3f} -> {ev1:+.3f}   "
            f"clip fraction {cf:.3f}   approx KL {kl:.4f}\n"
            f"   CNN size policy {n0:.1f} -> {n1:.1f}   value {v0:.1f} -> {v1:.1f}   curriculum {gd:.2f} m   "
            f"m/move {st:.3f} = {st * K:.2f} m/decision   off-frame {of:.3f}  crash-box off-frame {cof:.3f}")
    axes[0].axhline(0.2, color="red", lw=0.8, ls=":"); axes[1].axhline(0.3, color="red", lw=0.8, ls=":")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=4, fontsize=11)
    for ax in axes:
        ax.set_xlabel("training steps (decisions)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=85)
    txt = "\n".join(lines) + f"\n(values: median of the first -> last quarter of each run's first {MAXSTEP} steps)\n"
    print(txt); Path(a.out).with_suffix(".txt").write_text(txt)
    print("picture ->", a.out)


if __name__ == "__main__":
    main()
