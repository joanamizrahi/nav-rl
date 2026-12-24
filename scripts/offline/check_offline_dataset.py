#!/usr/bin/env python3
"""Check an offline dataset made by make_offline_dataset.py: numbers + one picture sheet.

    PY=/home/jmizrahi/miniforge3/envs/neoverse/bin/python
    PYTHONNOUSERSITE=1 $PY scripts/offline/check_offline_dataset.py ~/wn/outputs/offline/cql_dataset_v1.npz
        [--episodes 4] [--png <path>]   (default PNG: next to the npz, <name>_check.png)

Prints N, samples per scene, reward stats and per-component means, terminated / truncated
fractions, frame_dist_m percentiles, saturated-yaw fractions. The PNG has one row per episode:
  left   top-down: recorded walk (grey line, frame dots), resampled 0.25 m points (small dots),
         start (green triangle), goal (red star + goal-radius circle), the path the env drove
         (blue), the recorded frame each render used (orange x, joined to the pose that asked
         for it), and each decision's 8-step plan integrated from its pose (dashed, colour per
         decision, numbered);
  right  for up to 3 decisions of that episode: the 3 stacked frames the policy saw
         (oldest -> newest), titled with goal vector, reward and frame distance.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_offline_dataset import resample_polyline, advance  # noqa: E402


def pct(x, qs=(50, 90, 99, 100)):
    x = np.asarray(x, float)
    return "  ".join(f"p{q} {np.percentile(x, q):.3f}" for q in qs) if len(x) else "(empty)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--png", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    D = np.load(a.npz, allow_pickle=False)
    meta = json.loads(str(D["meta"]))
    scenes = meta["scenes"]
    N = len(D["rew"])
    rew, term, trunc = D["rew"], D["terminated"], D["truncated"]
    sc, ep, fd, act = D["scene"], D["episode"], D["frame_dist_m"], D["act"]
    print(f"== {a.npz}")
    print(f"N = {N} samples, {len(np.unique(ep))} episodes, {len(D['frames'])} frames "
          f"{tuple(D['frames'].shape[1:])}, stack {meta['stack']} stride {meta['stride']} chunk {meta['chunk']}, "
          f"reward_source {meta['reward_source']}, git {meta.get('git_commit')}{' (dirty)' if meta.get('git_dirty') else ''}")
    print(f"disabled terms: {meta.get('disabled_terms')}")
    print("\nper scene:")
    for k, s in enumerate(scenes):
        m = sc == k
        lg = next((l for l in meta.get("per_scene", []) if l["scene"] == s), {})
        print(f"  {s:12s} samples {int(m.sum()):6d}  episodes {len(np.unique(ep[m])):5d}  "
              f"walk {lg.get('walk_m', float('nan')):5.1f} m  yaw saturated (open-loop walk) "
              f"{lg.get('yaw_saturated', 0)}/{lg.get('yaw_actions', 0)}  look-ahead {lg.get('look_ahead_m', float('nan')):.2f} m  "
              f"ends {lg.get('ends')}")
    print(f"\nreward (scaled, per sample): mean {rew.mean():.3f}  std {rew.std():.3f}  min {rew.min():.3f}  max {rew.max():.3f}")
    last = np.r_[ep[1:] != ep[:-1], True]
    ret = np.array([rew[ep == e].sum() for e in np.unique(ep)])
    print(f"episode return: mean {ret.mean():.3f}  min {ret.min():.3f}  max {ret.max():.3f}")
    print("per-component means (env units, unscaled; rew = reward_scale * sum):")
    comps = [k for k in D.files if k.startswith("rc_")]
    tot = sum(D[k] for k in comps) * float(meta["reward_scale"])
    for k in comps:
        v = D[k]
        if np.any(v != 0):
            print(f"  {k:22s} mean {v.mean():10.3f}   nonzero {100 * np.mean(v != 0):5.1f}%   min {v.min():9.2f}  max {v.max():9.2f}")
    print(f"  (all-zero: {[k for k in comps if not np.any(D[k] != 0)]})")
    print(f"  max |rew - scale*sum(rc)| = {np.abs(tot - rew).max():.2e}")
    print(f"\nterminated (goal reached) {100 * term.mean():.1f}% of samples, {100 * term[last].mean():.1f}% of episodes")
    print(f"truncated {100 * trunc.mean():.1f}% of samples, {100 * trunc[last].mean():.1f}% of episodes "
          f"(walk ran out {100 * D['dbg_walk_ran_out'][last].mean():.1f}%, crash: {int(np.sum(D['rc_crash'] != 0))} samples)")
    print(f"episodes ending neither (should be 0): {int(np.sum(~(term | trunc)[last]))}")
    print(f"frame_dist_m: {pct(fd)}  mean {fd.mean():.3f}")
    yaw = act[:, 1::2]
    thr = act[:, 0::2]
    print(f"yaw actions saturated |a|>=0.999: {100 * np.mean(np.abs(yaw) >= 0.999):.1f}% of sub-actions, "
          f"{100 * np.mean(np.any(np.abs(yaw) >= 0.999, axis=1)):.1f}% of samples")
    print(f"throttle: mean {thr.mean():.3f}, stand (<=0) {100 * np.mean(thr <= 0):.1f}% of sub-actions")
    gd = np.linalg.norm(D["goal"][:, :2], axis=1)
    print(f"goal distance at decisions: {pct(gd, (0, 50, 100))}")
    sizes = {k: D[k].nbytes / 1e6 for k in ("frames",)}
    print(f"frames array {sizes['frames']:.0f} MB uncompressed; file {Path(a.npz).stat().st_size / 1e6:.0f} MB")

    # ------------------------------------------------------------------ picture
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    rng = np.random.default_rng(a.seed)
    eps = np.unique(ep)
    ep_len = {e: int(np.sum(ep == e)) for e in eps}
    # prefer long episodes from different scenes, plus one that did not reach the goal if any
    pick = []
    fails = [e for e in eps if not term[np.flatnonzero(ep == e)[-1]]]
    if fails:
        pick.append(int(rng.choice(fails)))
    for k in rng.permutation(len(scenes)):
        cand = [e for e in eps if sc[np.flatnonzero(ep == e)[0]] == k and ep_len[e] >= 3 and e not in pick]
        if cand:
            pick.append(int(rng.choice(cand)))
        if len(pick) >= a.episodes:
            break
    for e in rng.permutation(eps):                       # top up from any scene
        if len(pick) >= a.episodes:
            break
        if int(e) not in pick and ep_len[e] >= 2:
            pick.append(int(e))
    pick = pick[: a.episodes]
    step, ystep, chunk, kst = meta["step_size_m"], meta["yaw_step_rad"], meta["chunk"], meta["stack"]
    walks = {l["scene"]: np.asarray(l["walk_xy"]) for l in meta.get("per_scene", [])}
    fig = plt.figure(figsize=(24, 7.5 * len(pick)))
    gs = fig.add_gridspec(len(pick), 1 + kst, width_ratios=[1.3] + [1] * kst, hspace=0.3, wspace=0.05)
    cols = plt.cm.tab10(np.arange(10))
    for r, e in enumerate(pick):
        idx = np.flatnonzero(ep == e)
        s_name = scenes[int(sc[idx[0]])]
        ax = fig.add_subplot(gs[r, 0])
        w = walks.get(s_name)
        if w is not None:
            ax.plot(w[:, 0], w[:, 1], "-", color="0.6", lw=1.5, zorder=1, label="recorded walk")
            ax.plot(w[:, 0], w[:, 1], ".", color="0.45", ms=4, zorder=1)
            pts, _, _ = resample_polyline(w, step)
            ax.plot(pts[:, 0], pts[:, 1], ".", color="0.75", ms=2, zorder=1, label="resampled 0.25 m")
        p0 = D["dbg_pose"][idx[0]]
        g = D["dbg_goal_xy"][idx[0]]
        ax.plot(*p0[:2], marker=(3, 0, math.degrees(p0[2]) - 90), color="green", ms=14, zorder=5, label="start")
        ax.plot(*g, "*", color="red", ms=18, zorder=5, label="goal")
        ax.add_patch(Circle(g, meta["goal_radius_m"], fill=False, ls=":", color="red"))
        drove = [p0[:2]]
        for n, i in enumerate(idx):
            c = cols[n % 10]
            # the 8-step plan, integrated from the decision pose with the env kinematics
            x, y, yw = (float(v) for v in D["dbg_pose"][i])
            plan = [(x, y)]
            for m in range(chunk):
                t = max(0.0, float(act[i, 2 * m])) if not meta["throttle01"] else 0.5 * (float(act[i, 2 * m]) + 1)
                x, y, yw = advance(x, y, yw, t * step, float(act[i, 2 * m + 1]) * ystep)
                plan.append((x, y))
            plan = np.array(plan)
            ax.plot(plan[:, 0], plan[:, 1], "--", color=c, lw=1.2, zorder=3)
            ax.text(*D["dbg_pose"][i][:2], f" {n}", color=c, fontsize=10, zorder=6)
            sub = D["dbg_sub_xy"][i]; fr = D["dbg_frame_xy"][i]
            ok = ~np.isnan(sub[:, 0])
            drove += list(sub[ok])
            for q, f in zip(sub[ok], fr[ok]):
                ax.plot([q[0], f[0]], [q[1], f[1]], "-", color="orange", lw=0.6, zorder=2)
            ax.plot(fr[ok, 0], fr[ok, 1], "x", color="darkorange", ms=6, zorder=4)
        drove = np.array(drove)
        ax.plot(drove[:, 0], drove[:, 1], "-", color="tab:blue", lw=2, zorder=3, alpha=0.7, label="env pose (driven)")
        ax.plot([], [], "x", color="darkorange", label="frame used"); ax.plot([], [], "--", color="k", label="8-step plan")
        endt = "GOAL" if term[idx[-1]] else ("WALK RAN OUT" if D["dbg_walk_ran_out"][idx[-1]] else "TRUNCATED (crash/timeout)")
        ax.set_title(f"{s_name}  episode {e}  ({len(idx)} decisions, {endt})\nreturn {rew[idx].sum():.2f}, "
                     f"max frame dist {fd[idx].max():.2f} m", fontsize=11)
        pad = 2.5
        allx = np.r_[drove[:, 0], g[0]]; ally = np.r_[drove[:, 1], g[1]]
        ax.set_xlim(allx.min() - pad, allx.max() + pad); ax.set_ylim(ally.min() - pad, ally.max() + pad)
        ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_xlabel("x (m, nav frame)"); ax.set_ylabel("y (m)")
        if r == 0:
            ax.legend(loc="best", fontsize=8)
        # frames: up to 3 decisions, oldest..newest across the columns
        show = idx[np.linspace(0, len(idx) - 1, min(3, len(idx))).round().astype(int)]
        sub_gs = [gs[r, 1 + c].subgridspec(3, 1, hspace=0.25) for c in range(kst)]
        for row, i in enumerate(show):
            n = int(np.flatnonzero(idx == i)[0])
            for c in range(kst):
                axf = fig.add_subplot(sub_gs[c][row])
                axf.imshow(D["frames"][D["obs_idx"][i, c]])
                axf.set_xticks([]); axf.set_yticks([])
                lab = ["oldest", "middle", "newest"][c] if kst == 3 else f"t-{kst - 1 - c}"
                if c == 0:
                    gx, gy, ga = D["goal"][i]
                    axf.set_ylabel(f"dec {n}", color=cols[n % 10], fontsize=10)
                axf.set_title(f"{lab} (frame {int(D['frame_src_idx'][D['obs_idx'][i, c]])})"
                              + (f" | goal ({D['goal'][i][0]:.1f},{D['goal'][i][1]:.1f}) m, r {rew[i]:.2f}, fd {fd[i]:.2f}" if c == kst - 1 else ""),
                              fontsize=8)
    png = a.png or str(Path(a.npz).with_name(Path(a.npz).stem + "_check.png"))
    fig.savefig(png, dpi=90, bbox_inches="tight")
    print(f"\nsheet: {png}  (episodes {pick})")


if __name__ == "__main__":
    main()
