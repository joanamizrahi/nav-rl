#!/usr/bin/env python
"""Did the coherence term shape ours? (2026-12-25)

ours and ours_nocov differ ONLY in COH=10/COHTERM=0.1 vs 0/0 (configs/arms/ours_corner.env vs ours_nocov_corner.env).
On the pedestrian scenes ours walks into the person and nocov goes around. This pulls, from wandb, how much the
coherence term actually cost ours during training next to the other reward terms, how often episodes ended by
"left the world model", and how fast each policy moves -- so we can tell "coherence pushed ours onto a straight line"
from "coherence barely fired, the difference is something else (seed, speed, value net)".

Expanse LOGIN node (wandb key is there):
    python scripts/expanse/coherence_check.py        -> table + ~/wn/outputs/pics/coherence_check.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

sys.path.insert(0, os.path.dirname(__file__))
from wandb_compare import PROJECT, RUNS, COLORS   # noqa: E402

JOBS = ["56658230", "56709079", "56663081", "56709080"]   # ours, ours +corner, nocov, nocov +corner
WANT = ["reward/coherence", "reward/coherence_crash", "reward/goal", "reward/collision", "reward/semantic",
        "reward/total", "diag/step_m"]


def main():
    api = wandb.Api()
    runs = {}
    for r in api.runs(f"{api.default_entity}/{PROJECT}"):
        for j in JOBS:
            if r.name.endswith(f"-j{j}") or r.name == RUNS[j][0]:
                runs[j] = r
    extra = set()
    fig, axes = plt.subplots(2, 4, figsize=(20, 8)); axes = axes.ravel()
    print(f"{'run':42s} " + " ".join(f"{k.split('/')[-1]:>14s}" for k in WANT) + "   (mean over the run's 2nd half)")
    for j in JOBS:
        if j not in runs:
            print(f"{RUNS[j][0]}: not on wandb"); continue
        nice, _, fam, parent = RUNS[j]
        h = runs[j].history(keys=None, samples=5000, pandas=True)
        extra |= {c for c in h.columns if ("coher" in c or "cover" in c) and c not in WANT}
        sk = next(k for k in ("global_step", "time/total_timesteps", "_step") if k in h)
        vals = []
        for i, k in enumerate(WANT):
            if k not in h:
                vals.append(float("nan")); continue
            m = h[k].notna()
            x, y = h[sk][m].to_numpy(), h[k][m].to_numpy()
            vals.append(float(np.mean(y[len(y) // 2:])) if len(y) else float("nan"))
            # centred rolling mean that shrinks at the ends (np.convolve 'same' padded with zeros -> fake dips at run ends)
            ys = h[k][m].rolling(5, center=True, min_periods=1).mean().to_numpy()
            axes[i].plot(x, ys,
                         color=COLORS[fam], ls="--" if parent else "-", label=nice)
            axes[i].set_title(k); axes[i].grid(alpha=.3)
        print(f"{nice:42s} " + " ".join(f"{v:14.4f}" for v in vals))
    axes[0].legend(fontsize=8)
    axes[-1].axis("off")
    axes[-1].text(0, 0.5, "reward/* = mean per step (env units)\ncoherence: cost when coverage < 0.4 (ours only)\n"
                  "coherence_crash: episode ended 'left the world model'\ndiag/step_m: metres per move (max 0.25)",
                  fontsize=11)
    if extra:
        print("other coherence/coverage keys on wandb:", sorted(extra))
    out = os.path.expanduser("~/wn/outputs/pics/coherence_check.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.tight_layout(); plt.savefig(out, dpi=80)
    print("picture ->", out)


if __name__ == "__main__":
    main()
