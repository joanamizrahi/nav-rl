#!/usr/bin/env python
"""Rename the rebuttal runs on wandb to plain names and plot them side by side (2026-12-24).

Run on the Expanse LOGIN node (wandb + the key are there):
    python scripts/expanse/wandb_compare.py            # plot + table only
    python scripts/expanse/wandb_compare.py --rename   # also give the runs short display names

Writes ~/wn/outputs/compare/rebuttal_runs.png and prints a table of the last values.
The display name is only a label: the run id, its files and its data do not change.
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wandb

PROJECT = "worldnav-1124"   # the rebuttal arms set WANDB_PROJECT=worldnav-1124 (configs/arms/ours*.env)
# job id -> (display name, keep in the plot?, colour family, parent job or None)
# A continuation is drawn in its parent's colour, dashed, its hours shifted to start where the parent ended
# (its step count already continues: SB3 keeps num_timesteps on a warm start).
RUNS = {
    "56658231": ("paper_recipe", True, "paper_recipe", None),
    "56658230": ("ours", True, "ours", None),
    "56663081": ("ours_nocov", True, "ours_nocov", None),
    "56663082": ("ours_maplabels", True, "ours_maplabels", None),
    # 2026-12-24 continuations: + corner goals (the paper policy had them); ours* also noise std 0.5
    "56709122": ("paper_recipe +corner (from 280k)", True, "paper_recipe", "56658231"),
    "56709079": ("ours +corner std0.5 (from 250k)", True, "ours", "56658230"),
    "56709080": ("ours_nocov +corner std0.5 (from 250k)", True, "ours_nocov", "56663081"),
    "56709121": ("ours_maplabels +corner std0.5 (from 240k)", True, "ours_maplabels", "56663082"),
    # 2026-12-25 second continuations (ours/nocov +100k; maplabels +40k test with a fresh value net)
    "56729615": ("ours +corner2 (from 310k)", True, "ours", "56709079"),
    "56729616": ("ours_nocov +corner2 freshVF (from 310k)", True, "ours_nocov", "56709080"),
    "56729617": ("ours_maplabels +corner2 freshVF TEST (from 300k)", True, "ours_maplabels", "56709121"),
    # offline CQL with the actor anchored to the recorded actions (not PPO: no panels, renamed only)
    "56729721": ("CQL alpha1 bc-anchor1", False, None, None),
    "56729722": ("CQL alpha1 bc-anchor5", False, None, None),
    "56726647": ("DEAD CQL alpha1 (diverged)", False, None, None),
    "56726649": ("DEAD CQL alpha0.3 (diverged)", False, None, None),
    "56709652": ("DEAD CQL alpha5 (diverged)", False, None, None),
    "56657869": ("TEST expanse-localout", False, None, None),
    "56644266": ("DEAD ours (home quota)", False, None, None),
    "56644267": ("DEAD paper (home quota)", False, None, None),
    "56643956": ("TEST expanse-2048steps", False, None, None),
}
COLORS = {"paper_recipe": "#7a4fb5", "ours": "#1f8a70", "ours_nocov": "#e0a030", "ours_maplabels": "#c8553d"}
PANELS = [
    ("curriculum/goal_dist", "goal distance reached by the curriculum (m)\nrises 0.5 m each time >=50% of the last 100 episodes reach the goal"),
    ("rollout/ep_rew_mean", "mean episode reward\nflattening = converged, ONLY once goal_dist is at 10 m (before that the task keeps getting harder)"),
    ("reward/end_goal_dist_frac", "distance left at episode end / start distance\n(0 = reached the goal; lower is better)"),
    ("diag/step_m", "metres per move (max 0.25)\n~0 would mean the policy learned to stand still"),
    ("reward/collision", "collision penalty per step\n(closer to 0 is better)"),
    ("reward/semantic", "bad-terrain penalty per step\n(closer to 0 is better)"),
    ("train/explained_variance", "explained variance\n(>0.5 healthy; ~0 = value function learns nothing)"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rename", action="store_true")
    ap.add_argument("--out", default=os.path.expanduser("~/wn/outputs/compare/rebuttal_runs.png"))
    a = ap.parse_args()
    api = wandb.Api()
    path = f"{api.default_entity}/{PROJECT}"
    found = {}
    for r in api.runs(path):
        for j, (nice, keep, _fam, _par) in RUNS.items():
            if r.name.endswith(f"-j{j}") or r.name.endswith(f"_j{j}") or r.name == nice:   # offline runs use _j
                found[j] = r
                if a.rename and r.name != nice:
                    print(f"rename  {r.name}  ->  {nice}")
                    r.name = nice
                    r.update()
    missing = [j for j in RUNS if j not in found]
    if missing:
        print("not found on wandb:", missing)

    keys = [k for k, _ in PANELS] + ["_runtime", "global_step", "time/total_timesteps"]
    fig, axes = plt.subplots(len(PANELS), 2, figsize=(13, 3.2 * len(PANELS)), squeeze=False)
    rows = []
    end_hours = {}
    for j, (nice, keep, fam, parent) in RUNS.items():
        if not keep or j not in found:
            continue
        r = found[j]
        h = r.history(keys=None, samples=5000, pandas=True)
        if h is None or len(h) == 0 or "_runtime" not in h:
            # a run that has just started (world model still loading) has no history yet
            print(f"  {nice}: no history on wandb yet, skipped")
            continue
        # global_step = SB3's num_timesteps (tensorboard sync); _step counts wandb rows, not training steps
        _sk = next((k for k in ("global_step", "time/total_timesteps", "_step") if k in h), None)
        if _sk is None:
            print(f"  {nice}: no step column yet, skipped"); continue
        step = h[_sk]
        hours = h["_runtime"] / 3600.0 + end_hours.get(parent, 0.0)
        end_hours[j] = float(hours.dropna().max()) if hours.notna().any() else 0.0
        row = {"run": nice, "job": j, "state": r.state, "steps": int(step.dropna().max())}
        for i, (k, title) in enumerate(PANELS):
            if k not in h:
                continue
            m = h[k].notna()
            for c, x in ((0, step), (1, hours)):
                axes[i, c].plot(x[m], h[k][m].rolling(5, min_periods=1).mean(), label=nice,
                                color=COLORS[fam], lw=1.6, ls="--" if parent else "-")
            row[k.split("/")[-1]] = float(h[k][m].iloc[-1]) if m.any() else float("nan")
        rows.append(row)
    for i, (k, title) in enumerate(PANELS):
        axes[i, 0].set_title(title, fontsize=9, loc="left")
        axes[i, 1].set_title("same, against wall-clock hours (equal compute)", fontsize=9, loc="left")
        for c in (0, 1):
            axes[i, c].grid(alpha=0.3)
        axes[i, 0].set_xlabel("training steps (ours: 1 step = 8 moves; paper: 1 step = 1 move)", fontsize=8)
        axes[i, 1].set_xlabel("hours", fontsize=8)
    axes[0, 0].legend(fontsize=9)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print(f"\nplot -> {a.out}\n")
    cols = ["run", "job", "state", "steps", "goal_dist", "end_goal_dist_frac", "step_m", "collision", "semantic"]
    print("  ".join(f"{c:>18s}" for c in cols))
    for row in rows:
        print("  ".join(f"{row.get(c, float('nan')):>18.3f}" if isinstance(row.get(c), float)
                        else f"{str(row.get(c, '-')):>18s}" for c in cols))


if __name__ == "__main__":
    main()
