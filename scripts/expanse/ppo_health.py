#!/usr/bin/env python
"""PPO's own health, for every rebuttal run, before the last GPU hours are spent (2026-12-26).

Two sources:
  wandb   train/approx_kl, clip_fraction, explained_variance, value_loss, std, entropy_loss, policy_gradient_loss,
          plus curriculum/goal_dist, rollout/ep_rew_mean, diag/step_m
  logs    ~/wn/s3logs/job_<id>/slurm.out (pull with s3pull.sh logs <id> first): SB3 prints `n_updates` in its console
          table (it is NOT sent to wandb) and "Early stopping at step <epoch>" whenever target_kl cuts an update short.
          -> passes (epochs) actually completed per rollout, out of n_epochs=10.
Why: on 26 Dec 44/45 and 45/46 rollouts of ours/nocov corner2 were cut short by target_kl=0.02 (16 action numbers at
std 0.5 -> a mean shift of ~0.03 per number already trips it). This shows when it started and how bad it is per run.

Expanse login node:
    for j in 56658231 56658230 56663081 56663082 56709079 56709080 56709121 56709122 56729615 56729616; do \
        bash scripts/expanse/s3pull.sh logs $j 1 >/dev/null; done
    python scripts/expanse/ppo_health.py [--paper]      -> ~/wn/outputs/pics/ppo_health.png + table
--paper also searches every wandb project of the account for the published paper policy's runs (Marlowe jobs
499460, 501638, 502751, 503294) and draws them in black.
"""
import argparse
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

sys.path.insert(0, os.path.dirname(__file__))
from wandb_compare import PROJECT, RUNS, COLORS   # noqa: E402

PAPER_JOBS = ["499460", "501638", "502751", "503294"]
PANELS = [
    ("train/approx_kl", "approx KL per update (target_kl 0.02 stops at > 0.03)"),
    ("train/clip_fraction", "clip fraction (share of samples hitting PPO's 0.2 clip)"),
    ("train/explained_variance", "explained variance (value net quality; >0.5 healthy)"),
    ("train/value_loss", "value loss"),
    ("train/std", "action noise std (learned)"),
    ("train/entropy_loss", "entropy loss (more negative = more noise)"),
    ("train/policy_gradient_loss", "policy gradient loss"),
    ("curriculum/goal_dist", "curriculum goal distance (m)"),
    ("rollout/ep_rew_mean", "mean episode reward"),
    ("diag/step_m", "metres per move"),
]


def log_epochs(job):
    """(steps, passes completed in that rollout, early-stop epoch or None) per rollout, from the console tables."""
    p = Path(os.path.expanduser(f"~/wn/s3logs/job_{job}/slurm.out"))
    if not p.exists():
        return None
    rows, last_n, pending_stop = [], None, None
    ts = None
    for line in p.read_text(errors="replace").splitlines():
        m = re.search(r"Early stopping at step (\d+)", line)
        if m:
            pending_stop = int(m.group(1))
        m = re.search(r"total_timesteps\s*\|\s*(\d+)", line)
        if m:
            ts = int(m.group(1))
        m = re.search(r"n_updates\s*\|\s*(\d+)", line)
        if m:
            n = int(m.group(1))
            if last_n is not None and ts is not None:
                rows.append((ts, n - last_n, pending_stop))
            last_n, pending_stop = n, None
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", action="store_true")
    ap.add_argument("--out", default=os.path.expanduser("~/wn/outputs/pics/ppo_health.png"))
    a = ap.parse_args()
    api = wandb.Api()
    runs = {}
    for r in api.runs(f"{api.default_entity}/{PROJECT}"):
        for j, (nice, keep, fam, par) in RUNS.items():
            if keep and (r.name.endswith(f"-j{j}") or r.name == nice):
                runs[j] = (r, nice, COLORS[fam], "--" if par else "-")
    if a.paper:
        for proj in api.projects(api.default_entity):
            try:
                for r in api.runs(f"{api.default_entity}/{proj.name}"):
                    for j in PAPER_JOBS:
                        if r.name.endswith(f"-j{j}") or r.name.endswith(f"_j{j}") or f"j{j}" in r.name:
                            runs[j] = (r, f"PAPER policy seg j{j} ({proj.name})", "#000000", "-")
            except Exception as e:
                print(f"  project {proj.name}: {e}")
        missing = [j for j in PAPER_JOBS if j not in runs]
        if missing:
            print("paper segments not found on wandb:", missing)

    fig, axes = plt.subplots(4, 3, figsize=(20, 18)); axes = axes.ravel()
    table = []
    for j, (r, nice, col, ls) in runs.items():
        h = r.history(keys=None, samples=5000, pandas=True)
        if h is None or len(h) == 0:
            continue
        sk = next((k for k in ("global_step", "time/total_timesteps", "_step") if k in h), None)
        row = {"run": nice[:44], "job": j}
        for i, (k, title) in enumerate(PANELS):
            if k not in h:
                continue
            m = h[k].notna()
            if m.sum() == 0:
                continue
            axes[i].plot(h[sk][m], h[k][m].rolling(5, center=True, min_periods=1).mean(), color=col, ls=ls, lw=1.4,
                         label=nice)
            axes[i].set_title(title, fontsize=10, loc="left"); axes[i].grid(alpha=0.3)
            v = h[k][m].to_numpy(); row[k.split("/")[-1]] = float(np.median(v[len(v) // 2:]))
        ep = log_epochs(j)
        if ep:
            x = np.array([e[0] for e in ep]); y = np.array([e[1] for e in ep])
            axes[10].plot(x, y, ".", color=col, ms=3, alpha=0.6)
            if len(y) > 5:
                axes[10].plot(x, np.convolve(y, np.ones(5) / 5, mode="valid").tolist() + [np.nan] * 4, color=col, ls=ls)
            stops = [e[2] for e in ep if e[2] is not None]
            row["passes/rollout"] = float(np.mean(y)); row["cut short %"] = 100.0 * len(stops) / len(ep)
            row["stop pass (median)"] = float(np.median(stops)) if stops else float("nan")
        table.append(row)
    axes[10].set_title("passes completed per rollout (of 10), from the logs", fontsize=10, loc="left")
    axes[10].axhline(10, color="grey", lw=0.8, ls=":"); axes[10].grid(alpha=0.3)
    axes[0].axhline(0.03, color="red", lw=0.8, ls=":")
    axes[11].axis("off")
    h_, l_ = axes[0].get_legend_handles_labels()
    axes[11].legend(h_, l_, loc="center", fontsize=9)
    for ax in axes[:11]:
        ax.set_xlabel("training steps", fontsize=8)
    fig.tight_layout(); Path(a.out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.out, dpi=90)
    cols = ["run", "job", "approx_kl", "clip_fraction", "explained_variance", "value_loss", "std",
            "passes/rollout", "cut short %", "stop pass (median)"]
    print("  ".join(f"{c[:18]:>18s}" for c in cols) + "    (wandb: median of each run's 2nd half)")
    for row in table:
        print("  ".join(f"{row[c]:>18.4g}" if isinstance(row.get(c), float) else f"{str(row.get(c, '-'))[:18]:>18s}"
                        for c in cols))
    print("picture ->", a.out)


if __name__ == "__main__":
    main()
