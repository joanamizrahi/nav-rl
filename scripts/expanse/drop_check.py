#!/usr/bin/env python
"""Is a late drop in a training curve a SCENE effect, a CURRICULUM effect, or a policy that got worse? (2026-12-29)

The 29 Dec health plot showed ours (from ~75k) and nocov (from ~45k) getting worse: episode reward falling, distance
left at the end rising, collision penalty worsening. Two things change under the policy's feet (Joana's point):
  1. WHICH SCENES are resident. Each of the 4 GPU workers holds ONE scene and swaps it every --scene_rotate (3000)
     of ITS OWN steps = 4 x 3000 = 12k total steps. So any 12k stretch is just 4 scenes, and a full tour of the 11
     scenes takes 132k steps: phase 1 (150k) sees each scene about once per worker. wandb's diag/scene_idx is the
     MEAN over the 4 workers, so it cannot say which scenes; the slurm log can ("worker starts on", "scene rotate ->").
  2. THE CURRICULUM. curriculum/goal_dist (far end), goal_dist_lo (near end of the sliding window) and
     curriculum/goal_turn_mix (share of corner goals, ramped with the distance) all make the task harder.
This prints one row per stretch where the 4 resident scenes stay the same, with the task difficulty and the metrics
in that stretch, then each scene's average over the stretches it was resident in (one scene of four, so diluted).

Expanse login node (fetch the logs first):
    for j in 56778245 56778246 56778247; do bash scripts/expanse/s3pull.sh logs $j 1 >/dev/null; done
    python scripts/expanse/drop_check.py 56778245 56778246 56778247   -> table + ~/wn/outputs/pics/drop_check.png
"""
import argparse
import ast
import os
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

PROJECT = "worldnav-1124"
MET = [("reward/end_goal_dist_frac", "end dist", "{:.3f}"), ("reward/collision", "collis", "{:.3f}"),
       ("reward/semantic", "terrain", "{:.2f}"), ("curriculum/success_at_dist", "success", "{:.2f}")]
CUR = [("curriculum/goal_dist", "far"), ("curriculum/goal_dist_lo", "near"), ("curriculum/goal_turn_mix", "corner")]


def timeline(job):
    """[(start_step, (scene_w0, scene_w1, ...))] from the slurm log, in log order."""
    p = Path(os.path.expanduser(f"~/wn/s3logs/job_{job}/slurm.out"))
    if not p.exists():
        raise SystemExit(f"{p} missing: run  bash scripts/expanse/s3pull.sh logs {job} 1  first")
    scenes, cur, out, ts = None, [], [], 0
    for line in p.read_text(errors="replace").splitlines():
        m = re.search(r"total_timesteps\s*\|\s*(\d+)", line)
        if m:
            ts = int(m.group(1))
        m = re.search(r"scenes=(\[.*?\])\s+rotate_every", line)
        if m and scenes is None:
            scenes = ast.literal_eval(m.group(1))
        m = re.search(r"worker starts on (\S+) \(index", line)
        if m:
            cur.append(m.group(1))
            out.append((ts, tuple(cur)))
        m = re.search(r"scene rotate -> (\S+)", line)
        if m and scenes and cur:
            new = m.group(1)
            prev = scenes[(scenes.index(new) - 1) % len(scenes)] if new in scenes else None
            if prev in cur:
                cur[cur.index(prev)] = new
                out.append((ts, tuple(cur)))
    # keep the last state per step (several workers can rotate within one logged rollout)
    seg = []
    for s, c in out:
        if seg and seg[-1][0] == s:
            seg[-1] = (s, c)
        else:
            seg.append((s, c))
    return seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--out", default=os.path.expanduser("~/wn/outputs/pics/drop_check.png"))
    a = ap.parse_args()
    api = wandb.Api()
    found = {}
    for r in api.runs(f"{api.default_entity}/{PROJECT}"):
        for j in a.jobs:
            if r.name.endswith(f"_j{j}") or r.name.endswith(f"-j{j}"):
                found[j] = r
    fig, axes = plt.subplots(len(a.jobs), 1, figsize=(18, 4.2 * len(a.jobs)), squeeze=False)
    for row, j in enumerate(a.jobs):
        if j not in found:
            print(f"{j}: NOT FOUND on wandb"); continue
        r = found[j]
        seg = timeline(j)
        h = r.history(keys=None, samples=6000, pandas=True)
        sk = next(k for k in ("global_step", "time/total_timesteps", "_step") if k in h)
        h = h.sort_values(sk)
        steps = h[sk].to_numpy()
        print(f"\n=== {r.name}   ({len(seg)} scene stretches from the log)")
        hdr = f"{'steps':>15s} | {'resident scenes (one per GPU)':58s} | " + " ".join(f"{n:>6s}" for _, n in CUR) \
              + " | " + " ".join(f"{n:>8s}" for _, n, _ in MET)
        print(hdr); print("-" * len(hdr))
        per_scene = defaultdict(list)
        ax = axes[row, 0]
        k0 = MET[0][0]
        if k0 in h:
            m = h[k0].notna()
            ax.plot(steps[m], h[k0][m].rolling(3, min_periods=1).mean(), color="#1f8a70", lw=1.5)
        ax2 = ax.twinx()
        if "curriculum/goal_dist" in h:
            m = h["curriculum/goal_dist"].notna()
            ax2.plot(steps[m], h["curriculum/goal_dist"][m], color="#c8553d", lw=1, ls="--")
            ax2.set_ylabel("curriculum far end (m), dashed", color="#c8553d")
        for i, (s0, sc) in enumerate(seg):
            s1 = seg[i + 1][0] if i + 1 < len(seg) else steps.max() + 1
            d = h[(h[sk] >= s0) & (h[sk] < s1)]
            if len(d) == 0:
                continue
            f = lambda k, fmt="{:6.2f}": (fmt.format(float(d[k].mean())) if k in d and d[k].notna().any() else "   nan")
            vals = {k: (float(d[k].mean()) if k in d and d[k].notna().any() else np.nan) for k, _, _ in MET}
            for s in sc:
                per_scene[s].append(vals)
            names = ",".join(x.replace("_", "") for x in sc)
            print(f"{s0:>7d}-{s1 - 1:<7d} | {names:58.58s} | " + " ".join(f(k) for k, _ in CUR) + " | "
                  + " ".join(f"{(fmt.format(vals[k]) if not np.isnan(vals[k]) else 'nan'):>8s}" for k, _, fmt in MET))
            ax.axvline(s0, color="0.7", lw=0.6)
            ax.text(s0, ax.get_ylim()[1] if ax.lines else 0, "\n".join(x[:9] for x in sc), fontsize=5.5,
                    va="top", ha="left", color="0.35")
        ax.set_title(f"{r.name}: distance left at episode end / start distance (solid; lower = better); "
                     f"grey lines = a GPU swapped its scene (labels: the 4 resident scenes)", fontsize=9, loc="left")
        ax.set_xlabel("training steps"); ax.grid(alpha=0.3)
        print(f"\n   per scene, mean over the stretches it was resident in (diluted: it is 1 of 4 scenes):")
        for s in sorted(per_scene, key=lambda s: -np.nanmean([v[k0] for v in per_scene[s]])):
            v = per_scene[s]
            print(f"   {s:>14s}  stretches {len(v):>2d}   " +
                  "   ".join(f"{n} {np.nanmean([x[k] for x in v]):7.3f}" for k, n, _ in MET))
    fig.tight_layout(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=85)
    print("\npicture ->", a.out)


if __name__ == "__main__":
    main()
