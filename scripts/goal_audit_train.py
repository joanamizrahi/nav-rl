#!/usr/bin/env python3
"""Spawn/goal audit through the REAL training sampler, CPU only, no rendering (2026-12-27).

What runs is the training code itself:
  * the argument namespace comes from the REAL argparse in scripts/train_ppo_real.py (captured at
    parse_args; nothing after it runs), fed either the exact dry-run line of an arm
    (--from_arm ours_fn runs `bash scripts/submit_arm.sh ours_fn --dry`), a pasted line
    (--args_file), or a built-in copy of ours_fn's goal/spawn flags;
  * SceneEnvConfig = train_ppo_real._scene_env_cfg(args)            (real)
  * SceneEnv.reset()                                                (real: mirror draw, spawn support
    redraws, goal support redraws, lateral goal jitter with the min_score walkability test, goal-case
    labelling, max_steps from the band)
  * CalibratedRealWorldBackend.sample_start_pose / _corner_spawn_frames / _jitter_spawn /
    sample_goal_position / last_spawn_base_yaw                      (real)
  * NavCalibration.from_npz, walk_direction, robot_pose_nav         (real)
  * SceneEnv.set_goal_dist / set_goal_turn_mix                      (real curriculum hooks)
  * SceneEnv._load_obstacle_points -> build_label_grid              (real map; terrain under goals)

Re-implemented here (small, listed so nothing hides):
  * CalibratedBackendConfig is filled field-by-field exactly as make_live_vec_env does it
    (train_ppo_real.py ~1314-1347); only paths are swapped for --poses_dir.
  * the backend's load_scene is replaced: it loads the poses npz and a K for look_ahead_auto
    (from the npz intrinsics prior), and does NOT reconstruct / touch a GPU.
  * the corner-mix ramp of GoalDistCurriculum (3 lines: mix = turn_mix * clip((d-from)/(end-from),0,1)).
  * instrumentation only: wrappers record the spawn frame and the goal frame / corner-hit flag of
    each sample_goal_position call; they return the real results unchanged.

Output (in --out): <scene>.png per scene (two panels: training ramp | corner mix forced to 1.0),
summary.txt (the table), draws.csv (every draw), sampler_log.txt (the real code's own prints).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import os
import shlex
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

SCENES11 = ("packard1_08 quad2_00 quad1_05 quad2_12 quad2_36 sequoia1_21 sequoia1_17 "
            "quad1_01 quad1_03 quad1_07 quad1_04").split()
KNOWN_FLAGS = {"quad1_04": [56, 57, 58, 60, 61, 62, 63]}


# --------------------------------------------------------------------------- real args
def _stub_sb3():
    """train_ppo_real imports stable_baselines3 at module level; it is only needed for class
    definitions, so a stub is enough when SB3 is not installed (local tests)."""
    class _Any:
        def __init__(self, *a, **k):
            pass
    root = types.ModuleType("stable_baselines3"); root.PPO = _Any
    common = types.ModuleType("stable_baselines3.common")
    cb = types.ModuleType("stable_baselines3.common.callbacks"); cb.BaseCallback = _Any; cb.CheckpointCallback = _Any
    mon = types.ModuleType("stable_baselines3.common.monitor"); mon.Monitor = _Any
    sys.modules.update({"stable_baselines3": root, "stable_baselines3.common": common,
                        "stable_baselines3.common.callbacks": cb, "stable_baselines3.common.monitor": mon})


def import_train_module(repo: Path):
    sys.path.insert(0, str(repo))
    try:
        import stable_baselines3  # noqa: F401
    except Exception:
        print("[audit] stable_baselines3 not importable -> stubbed (only class definitions need it)")
        _stub_sb3()
    spec = importlib.util.spec_from_file_location("train_ppo_real", repo / "scripts" / "train_ppo_real.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_ppo_real"] = mod
    spec.loader.exec_module(mod)
    return mod


def capture_args(tp, argv: list):
    """Run train_ppo_real.main() up to ap.parse_args(argv) and return that namespace."""
    class _Got(Exception):
        pass
    orig = argparse.ArgumentParser.parse_args

    def _patched(self, args=None, namespace=None):
        raise _Got(orig(self, argv, namespace))
    argparse.ArgumentParser.parse_args = _patched
    try:
        tp.main()
    except _Got as g:
        return g.args[0]
    finally:
        argparse.ArgumentParser.parse_args = orig
    raise RuntimeError("train_ppo_real.main() returned without parsing arguments")


def args_from_arm(repo: Path, arm: str) -> str:
    r = subprocess.run(["bash", "scripts/submit_arm.sh", arm, "--dry"], cwd=repo,
                       capture_output=True, text=True)
    out = r.stdout.splitlines()
    i = next((k for k, l in enumerate(out) if l.strip().startswith("ARGS:")), None)
    if i is None:
        sys.exit("[audit] submit_arm.sh --dry printed no ARGS line:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    parts = []
    for l in out[i:]:
        if l.strip().startswith("OUT:"):
            break
        parts.append(l[4:] if l.startswith("    ") else l)     # undo the 4-space indent; fold keeps the spaces
    line = "".join(parts).strip()
    return line[len("ARGS:"):].strip()


def default_spawn_frames(scenes, flags_dir: "Path | None") -> str:
    out = []
    for s in scenes:
        fl = set(KNOWN_FLAGS.get(s, []))
        if flags_dir is not None and (flags_dir / f"{s}_pose_vs_odom.json").exists():
            fl = set(json.load(open(flags_dir / f"{s}_pose_vs_odom.json"))["flagged_frames"])
        out.append(f"{s}:" + ",".join(str(f) for f in range(5, 61)
                                      if f not in fl and (f - 1) not in fl and (f + 1) not in fl))
    return ";".join(out)


def builtin_args(scenes, flags_dir) -> str:
    # ours_fn's goal/spawn/episode flags as given by the 2026-12-27 dry run (+ base reward/box flags
    # that reset() reads: crash threshold for spawn support, near box, look-ahead auto, map inflation)
    return (" --live --goal_frame_range 15 70 --goal_min_sep 1.5 --goal_radius 1.0 --spawn_heading_from_walk"
            " --spawn_yaw_jitter 20 --spawn_lat_jitter 0.4 --spawn_support_tries 12 --mirror_prob 0.5"
            " --goal_support_radius 0.6 --goal_dist_range 2,4 --goal_dist_window 2 --goal_dist 10 --goal_dist_start 2"
            " --goal_turn_deg 45 --goal_turn_mix 1.0 --goal_turn_beyond_m 2.0 --goal_turn_from 5"
            " --goal_lat_jitter_m 0.5 --goal_min_score 0.5 --forward_only --max_steps 90 --max_steps_per_m 16"
            " --max_steps_base 40 --action_chunk 8 --obs_frame_stack 3 --obs_frame_stride 8"
            " --collision_terminate_frac 0.5 --look_ahead_auto --collision_box_memory 5 --collision_look_ahead 0.7"
            " --map_inflate_m 0.1 --map_inflate_classes 10,11,13 --reward_source generated"
            " --trav_path config/traversability_v14_walkway.yaml"
            f" --scenes {' '.join(scenes)} --spawn_frames {default_spawn_frames(scenes, flags_dir)}")


# --------------------------------------------------------------------------- env
def build(repo: Path, ns, poses_dir: Path, clouds_dir: Path, scenes):
    from src.env.real_calibrated import CalibratedRealWorldBackend, CalibratedBackendConfig, NavCalibration
    from src.env.scene_env import SceneEnv

    class AuditBackend(CalibratedRealWorldBackend):
        """Real sampler; load_scene loads poses only (no reconstruction, no GPU)."""
        def load_scene(self, scene_id):
            if scene_id not in self._calib:
                p = self.cfg.scene_poses_paths[scene_id]
                cal = NavCalibration.from_npz(p)
                _orig = cal.robot_pose_nav

                def _rec(frame, heading_from_walk=False, _o=_orig, _b=self):
                    _b._audit_spawn_frame = int(frame)          # instrumentation only
                    return _o(frame, heading_from_walk=heading_from_walk)
                cal.robot_pose_nav = _rec
                self._calib[scene_id] = cal
                K = self._intrinsics_prior_for(scene_id)
                if K is None:
                    d = np.load(p)
                    K = np.asarray(d["K"], np.float32) if "K" in d else np.array(
                        [[0.6 * self.W, 0, self.W / 2], [0, 0.6 * self.W, self.H / 2], [0, 0, 1]], np.float32)
                self._cache[scene_id] = {"K": K}
            self._current_scene_id = scene_id

        def sample_goal_position(self, scene_id, rng, spawn_xy, min_sep_m=None, cone_yaw=None):
            h0 = int(getattr(self, "_goal_turn_hits", 0))
            g = super().sample_goal_position(scene_id, rng, spawn_xy, min_sep_m=min_sep_m, cone_yaw=cone_yaw)
            self._audit_hit = int(getattr(self, "_goal_turn_hits", 0)) > h0
            P = np.asarray(self._calib[scene_id].positions)[:, :2]
            self._audit_goal_frame = int(np.argmin(np.linalg.norm(P - np.asarray(g)[:2], axis=1)))
            self._audit_calls = int(getattr(self, "_audit_calls", 0)) + 1
            return g

    a = ns
    # field-by-field as make_live_vec_env (train_ppo_real.py ~1314-1347); paths swapped
    bcfg = CalibratedBackendConfig(
        scene_video_paths={s: "" for s in scenes},
        scene_poses_paths={s: str(poses_dir / f"{s}_poses.npz") for s in scenes},
        scene_labels_paths={},
        goal_frame=a.goal_frame,
        goal_frame_range=tuple(a.goal_frame_range) if a.goal_frame_range else None,
        goal_min_sep_m=a.goal_min_sep,
        spawn_max_frame=a.spawn_max_frame,
        goal_xy_override=(tuple(float(v) for v in a.goal_xy.split(",")) if getattr(a, "goal_xy", None) else None),
        goal_dir_360=getattr(a, "goal_dir_360", False),
        goal_cone_deg=getattr(a, "goal_cone_deg", 360.0),
        goal_dist_range=(tuple(float(v) for v in a.goal_dist_range.split(","))
                         if getattr(a, "goal_dist_range", None) else None),
        goal_dist_window_m=getattr(a, "goal_dist_window", None),
        goal_turn_deg=float(getattr(a, "goal_turn_deg", 0.0) or 0.0),
        goal_turn_mix=float(getattr(a, "goal_turn_mix", 0.0) or 0.0),
        goal_turn_beyond_m=float(getattr(a, "goal_turn_beyond_m", 2.0)),
        spawn_label_classes=None,     # training passes --spawn_classes only with SPAWNCLS; spawn lists win anyway
        spawn_yaw_jitter_deg=getattr(a, "spawn_yaw_jitter", 0.0),
        spawn_lat_jitter_m=getattr(a, "spawn_lat_jitter", 0.0),
        spawn_heading_from_walk=bool(getattr(a, "spawn_heading_from_walk", False)),
        spawn_frames_by_scene=str(getattr(a, "spawn_frames", "") or ""),
        render_mode="rasterizer_only",
        H=getattr(a, "render_height", None) or getattr(a, "obs_height", 336),
        W=getattr(a, "render_width", None) or getattr(a, "obs_width", 560),
        goal_dist_m=getattr(a, "goal_dist", None),
        spawn_min_frame=getattr(a, "spawn_min", 0),
    )
    if getattr(a, "spawn_classes", None):
        print("[audit] NOTE: --spawn_classes is set in the args; it only matters for scenes without a spawn list")
    be = AuditBackend(bcfg)
    import tempfile
    a.output_dir = Path(tempfile.mkdtemp(prefix="goal_audit_"))
    cfg = sys.modules["train_ppo_real"]._scene_env_cfg(a)            # REAL SceneEnvConfig
    cfg.clouds_dir = str(clouds_dir)
    if cfg.trav_path and not os.path.isabs(cfg.trav_path):
        cfg.trav_path = str(repo / cfg.trav_path)
    cfg.defer_render = True
    env = SceneEnv(world_backend=be, semantic_backend=None, scene_ids=[scenes[0]], cfg=cfg)
    return env, be


def ramp_mix(ns, d):
    """GoalDistCurriculum._on_rollout_start (train_ppo_real.py ~309-317), re-implemented."""
    turn_from, mix = getattr(ns, "goal_turn_from", None), float(getattr(ns, "goal_turn_mix", 0.0) or 0.0)
    if turn_from is None or mix <= 0.0:
        return mix
    span = max(1e-6, float(ns.goal_dist) - float(turn_from))
    return mix * min(1.0, max(0.0, (float(d) - float(turn_from)) / span))


# --------------------------------------------------------------------------- drawing samples
def ang(v):
    return float(np.arctan2(v[1], v[0]))


def wrapdeg(x):
    return float(np.degrees((x + np.pi) % (2 * np.pi) - np.pi))


def draw(env, be, scene, d, mix, n, flagged, log):
    env.scene_ids = [scene]
    with contextlib.redirect_stdout(log):
        rng_range = env.set_goal_dist(float(d))                       # real hook: band + max_steps
        env.set_goal_turn_mix(float(mix))                              # real hook
    lo, hi = rng_range
    cal = None
    rows = []
    for i in range(n):
        be._audit_calls = 0
        with contextlib.redirect_stdout(log):
            env.reset()
        cal = be._calib[scene]
        P = np.asarray(cal.positions)[:, :2]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        pose = np.asarray(env._robot_pose_world, float)
        sp = pose[:2, 3]; yaw = ang(pose[:2, 0])
        base = be.last_spawn_base_yaw()
        g = np.asarray(env._goal_world, float)[:2]
        v = g - sp
        dist = float(np.linalg.norm(v))
        berr = abs(wrapdeg(ang(v) - yaw))
        berr_base = abs(wrapdeg(ang(v) - base)) if base is not None else float("nan")
        fs, fg = int(be._audit_spawn_frame), int(be._audit_goal_frame)
        d0, d1 = cal.walk_direction(fs), cal.walk_direction(fg)
        bend = (float(np.degrees(np.arccos(np.clip(np.dot(d0[:2], d1[:2]), -1, 1))))
                if d0 is not None and d1 is not None else float("nan"))
        grid = getattr(env, "_label_grids", {}).get(scene)
        cls = int(grid.lookup(g[None])[0]) if grid is not None else -9
        score = float(env._trav_scores[cls]) if cls >= 0 else float("nan")
        doomed = env._spawn_doomed(env._robot_pose_world)
        thr = float(env.cfg.collision_terminate_frac) if env.cfg.collision_terminate_frac > 0 else 0.35
        rows.append(dict(
            scene=scene, d=float(d), lo=float(lo), hi=float(hi), mix=float(mix),
            sx=sp[0], sy=sp[1], yaw=yaw, base=base if base is not None else float("nan"), gx=g[0], gy=g[1],
            dist=dist, berr=berr, berr_base=berr_base, fs=fs, fg=fg, arc=abs(arc[fg] - arc[fs]),
            back_on_walk=int(fg < fs), bend=bend,
            corner_ep=int(bool(getattr(be, "_corner_episode", False))), corner_hit=int(bool(getattr(be, "_audit_hit", False))),
            goal_calls=int(be._audit_calls), mirrored=int(bool(getattr(env, "_mirrored", False))),
            disc_walk=float(env._goal_walkable_frac), centre_cls=cls, centre_score=score,
            goal_flagged=int(fg in flagged), case=str(env._goal_case),
            doomed=float("nan") if doomed is None else float(doomed), doomed_kept=int(doomed is not None and doomed >= thr),
            max_steps=int(env.cfg.max_steps), K=int(env.cfg.action_chunk), step=float(env.cfg.step_size_m),
            min_score=float(getattr(env.cfg, "goal_min_score", 0.0) or 0.0)))
    return rows


def pct(x):
    x = np.asarray(x, float)
    return 100.0 * float(np.nanmean(x)) if len(x) else float("nan")


def summarize(rows):
    r = {k: np.array([q[k] for q in rows]) for k in rows[0] if not isinstance(rows[0][k], str)}
    lo, hi = rows[0]["lo"], rows[0]["hi"]
    reach = r["max_steps"] * r["step"]
    ms = r["min_score"][0]
    hit = r["corner_hit"] == 1
    return dict(
        n=len(rows), band=f"{lo:.1f}-{hi:.1f}", mix=rows[0]["mix"], max_steps=int(r["max_steps"][0]),
        decisions=int(np.ceil(r["max_steps"][0] / max(1, r["K"][0]))),
        behind=pct(r["berr"] > 90), over60=pct(r["berr"] > 60), behind_base=pct(r["berr_base"] > 90),
        dist_med=float(np.median(r["dist"])),
        below=pct(r["dist"] < lo - 1e-3), below1=pct(r["dist"] < lo - 1.0), above=pct(r["dist"] > hi + 1e-3),
        corner_ep=pct(r["corner_ep"]), corner_hit=pct(hit),
        bend_hit=float(np.nanmean(r["bend"][hit])) if hit.any() else float("nan"),
        geo45=pct(r["bend"] >= 45),
        centre_nonwalk=pct((r["centre_score"] < ms) & np.isfinite(r["centre_score"])),
        centre_unknown=pct(~np.isfinite(r["centre_score"])),
        disc_lt06=pct((r["disc_walk"] < 0.6) & np.isfinite(r["disc_walk"])),
        flagged=pct(r["goal_flagged"]), back=pct(r["back_on_walk"]),
        arc_ratio=float(np.nanmedian(r["arc"] / np.maximum(r["dist"], 1e-6))), arc_max=float(r["arc"].max()),
        tight=pct(r["arc"] > 0.6 * reach), mirrored=pct(r["mirrored"]), doomed_kept=pct(r["doomed_kept"]),
        calls=float(r["goal_calls"].mean()),
        dist_hist=np.histogram(r["dist"], bins=np.arange(0, 13, 1.0))[0],
        bear_hist=np.histogram(r["berr"], bins=np.arange(0, 181, 15))[0])


HDR = (f"{'scene':<12}{'mode':<6}{'band':>9}{'mix':>5}{'steps':>6}{'dec':>4}{'n':>5}"
       f"{'beh%':>6}{'>60%':>6}{'med_d':>6}{'<band%':>7}{'<-1m%':>6}{'>band%':>7}"
       f"{'cEp%':>6}{'cHit%':>6}{'bend':>5}{'geo45%':>7}{'cNW%':>6}{'cUnk%':>6}{'disc<.6%':>9}"
       f"{'flag%':>6}{'back%':>6}{'arc/d':>6}{'arcMx':>6}{'tight%':>7}{'mir%':>5}{'doom%':>6}")


def fmt(scene, mode, s):
    return (f"{scene:<12}{mode:<6}{s['band']:>9}{s['mix']:>5.2f}{s['max_steps']:>6}{s['decisions']:>4}{s['n']:>5}"
            f"{s['behind']:>6.1f}{s['over60']:>6.1f}{s['dist_med']:>6.1f}{s['below']:>7.1f}{s['below1']:>6.1f}"
            f"{s['above']:>7.1f}{s['corner_ep']:>6.0f}{s['corner_hit']:>6.0f}{s['bend_hit']:>5.0f}{s['geo45']:>7.0f}"
            f"{s['centre_nonwalk']:>6.1f}{s['centre_unknown']:>6.1f}{s['disc_lt06']:>9.1f}{s['flagged']:>6.1f}"
            f"{s['back']:>6.1f}{s['arc_ratio']:>6.2f}{s['arc_max']:>6.1f}{s['tight']:>7.1f}{s['mirrored']:>5.0f}"
            f"{s['doomed_kept']:>6.1f}")


# --------------------------------------------------------------------------- picture
BAND_BGR = [(230, 120, 30), (0, 150, 255), (200, 40, 200), (40, 200, 200)]


def panel(env, scene, rows_by_band, title, flagged, gfr, bounds, size=900, header=150):
    import cv2
    cal = env.world_backend._calib[scene]
    P = np.asarray(cal.positions)[:, :2]
    mn, mx = bounds
    sx, sy = float(mx[0] - mn[0]), float(mx[1] - mn[1])
    s = (size - 20) / max(sx, sy * 0.75)                 # map area at most size x 0.75*size
    Hm = int(sy * s) + 20

    def px(xy):
        xy = np.atleast_2d(xy)
        return np.stack([10 + (xy[:, 0] - mn[0]) * s, header + Hm - 10 - (xy[:, 1] - mn[1]) * s], 1).astype(int)
    img = np.full((header + Hm, size, 3), 25, np.uint8)
    grid = getattr(env, "_label_grids", {}).get(scene)
    if grid is not None:
        u, v = np.meshgrid(np.arange(size), np.arange(header, header + Hm))
        wx = mn[0] + (u - 10) / s; wy = mn[1] + (header + Hm - 10 - v) / s
        lab = grid.lookup(np.c_[wx.ravel(), wy.ravel()]).reshape(v.shape).astype(int)
        sc = np.where(lab >= 0, env._trav_scores[np.clip(lab, 0, len(env._trav_scores) - 1)], -1.0)
        ms = float(getattr(env.cfg, "goal_min_score", 0.5) or 0.5)
        sub = img[header:]
        sub[(sc >= ms)] = (165, 165, 165)
        sub[(sc > env.cfg.collision_threshold) & (sc < ms)] = (90, 130, 160)
        sub[(sc >= 0) & (sc <= env.cfg.collision_threshold)] = (50, 105, 50)
    pp = px(P)
    cv2.polylines(img, [pp.reshape(-1, 1, 2)], False, (255, 255, 255), 2, cv2.LINE_AA)
    for f in range(0, len(P), 10):
        cv2.circle(img, tuple(int(c) for c in pp[f]), 3, (255, 255, 255), -1)
        cv2.putText(img, str(f), tuple(int(c) for c in pp[f] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    for f in flagged:
        if f < len(P):
            cv2.circle(img, tuple(int(c) for c in pp[f]), 4, (0, 0, 255), -1)
    if gfr:
        for f in gfr:
            f = min(int(f), len(P) - 1)
            q = tuple(int(c) for c in pp[f]); cv2.rectangle(img, (q[0] - 5, q[1] - 5), (q[0] + 5, q[1] + 5), (0, 255, 255), 2)
    for bi, rows in enumerate(rows_by_band):
        col = BAND_BGR[bi % len(BAND_BGR)]
        for q in rows[:80]:                                # arrows for the first 80 spawns per band (legibility)
            a = px([q["sx"], q["sy"]])[0]
            b = px([q["sx"] + 0.6 * np.cos(q["yaw"]), q["sy"] + 0.6 * np.sin(q["yaw"])])[0]
            cv2.arrowedLine(img, tuple(int(c) for c in a), tuple(int(c) for c in b), col, 1, cv2.LINE_AA, tipLength=0.4)
        for q in rows:
            g = tuple(int(c) for c in px([q["gx"], q["gy"]])[0])
            cv2.circle(img, g, 3, col, -1)
            if q["corner_hit"]:
                cv2.circle(img, g, 7, (0, 0, 0), 1)
            if q["berr"] > 90:
                cv2.drawMarker(img, g, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    y = 18
    for line in [title,
                 "white = recorded walk (dots every 10 frames), red dots = pose-flagged frames,",
                 "yellow squares = goal_frame_range ends; arrows = spawn heading (after jitter),",
                 "dots = goals by band, black ring = corner-rule goal, red X = goal >90 deg off heading;",
                 "map: grey walkable (>= min_score), blue-grey low score, green non-traversable, dark = unknown"]:
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA); y += 16
    for bi, rows in enumerate(rows_by_band):
        if rows:
            cv2.putText(img, f"band {rows[0]['lo']:.1f}-{rows[0]['hi']:.1f} m, corner mix {rows[0]['mix']:.2f}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BAND_BGR[bi % len(BAND_BGR)], 1, cv2.LINE_AA); y += 16
    return img


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # 2026-12-27: code repo = this file's repo; data live NEXT to it on Expanse (~/wn/nav-rl + ~/wn/outputs)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--poses_dir", type=Path, default=None, help="default <repo>/../outputs/poses")
    ap.add_argument("--clouds_dir", type=Path, default=None, help="default <repo>/../outputs/scene_clouds/clouds")
    ap.add_argument("--flags_dir", type=Path, default=None,
                    help="pose_vs_odom json dir (default <repo>/../outputs/pose_vs_odom_kprior) for flagged frames")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--from_arm", default=None, help="e.g. ours_fn: run submit_arm.sh <arm> --dry and use its ARGS")
    src.add_argument("--args_file", type=Path, default=None, help="file holding the ARGS line of a dry run")
    ap.add_argument("--scenes", nargs="+", default=None, help="subset (default: the args' --scenes)")
    ap.add_argument("--bands", default="4,7,10", help="curriculum values d; band = (max(2, d-2), d)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("goal_audit_out"))
    o = ap.parse_args()
    repo = o.repo.expanduser().resolve()
    poses_dir = (o.poses_dir or repo.parent / "outputs" / "poses").expanduser()
    clouds_dir = (o.clouds_dir or repo.parent / "outputs" / "scene_clouds" / "clouds").expanduser()
    flags_dir = (o.flags_dir or repo.parent / "outputs" / "pose_vs_odom_kprior").expanduser()
    os.chdir(repo)

    if o.from_arm:
        line = args_from_arm(repo, o.from_arm); origin = f"submit_arm.sh {o.from_arm} --dry"
    elif o.args_file:
        line = o.args_file.read_text().strip()
        line = line[len("ARGS:"):].strip() if line.startswith("ARGS:") else line; origin = str(o.args_file)
    else:
        line = builtin_args(o.scenes or SCENES11, flags_dir if flags_dir.exists() else None); origin = "built-in ours_fn flags"
    argv = ["--clips_dir", "x", "--poses_dir", str(poses_dir), "--labels_dir", "x"] + shlex.split(line)
    tp = import_train_module(repo)
    ns = capture_args(tp, argv)
    scenes = o.scenes or list(ns.scenes or [ns.scene])
    print(f"[audit] args from {origin}; scenes {scenes}")
    print(f"[audit] goal_frame_range={ns.goal_frame_range} min_sep={ns.goal_min_sep} band0={ns.goal_dist_range} "
          f"win={ns.goal_dist_window} ceiling={ns.goal_dist} start={ns.goal_dist_start} turn={ns.goal_turn_deg}/"
          f"{ns.goal_turn_mix}/beyond {ns.goal_turn_beyond_m}/from {ns.goal_turn_from} jitter={ns.spawn_yaw_jitter}deg/"
          f"{ns.spawn_lat_jitter}m mirror={ns.mirror_prob} K={ns.action_chunk} forward_only={ns.forward_only}")
    env, be = build(repo, ns, poses_dir, clouds_dir, scenes)
    env.reset(seed=o.seed)                      # seeds env.np_random (the generator every draw uses)
    o.out.mkdir(parents=True, exist_ok=True)
    log = io.StringIO()
    bands = [float(v) for v in o.bands.split(",")]
    gfr = list(ns.goal_frame_range) if ns.goal_frame_range else None
    all_rows, lines = [], [HDR]
    import cv2
    for sc in scenes:
        fl = set(KNOWN_FLAGS.get(sc, []))
        if (flags_dir / f"{sc}_pose_vs_odom.json").exists():
            fl = set(json.load(open(flags_dir / f"{sc}_pose_vs_odom.json"))["flagged_frames"])
        panels, per_mode = [], []
        for mode in ("ramp", "mix1"):
            per_band = []
            for d in bands:
                mix = ramp_mix(ns, d) if mode == "ramp" else 1.0
                rows = draw(env, be, sc, d, mix, o.n, fl, log)
                for q in rows:
                    q["mode"] = mode
                all_rows += rows; per_band.append(rows)
                s = summarize(rows)
                lines.append(fmt(sc, mode, s))
                lines.append(f"{'':<18}dist hist 0..12 m by 1 m: {' '.join(str(int(c)) for c in s['dist_hist'])}"
                             f"   |bearing| hist 0..180 by 15 deg: {' '.join(str(int(c)) for c in s['bear_hist'])}"
                             f"   goal draws/episode {s['calls']:.1f}")
                print(lines[-2]); print(lines[-1], flush=True)
            per_mode.append((mode, per_band))
        P = np.asarray(be._calib[sc].positions)[:, :2]
        A = np.concatenate([P] + [np.array([[q[a], q[b]] for q in rows]) for _, pb in per_mode for rows in pb
                                  for a, b in (("sx", "sy"), ("gx", "gy"))])
        bounds = (A.min(0) - 1.5, A.max(0) + 1.5)
        for mode, per_band in per_mode:
            panels.append(panel(env, sc, per_band,
                                f"{sc}  {'TRAINING RAMP (corner mix by band)' if mode == 'ramp' else 'corner mix FORCED to 1.0'}",
                                sorted(fl), gfr, bounds))
        cv2.imwrite(str(o.out / f"{sc}.png"), np.concatenate(panels, axis=1))
    legend = """
columns: steps = episode budget in MOVES (max_steps, counted per sub-move), dec = decisions (steps / K);
beh% = goal >90 deg off the spawn heading AFTER yaw jitter; >60% = >60 deg; med_d = median straight distance;
<band% / <-1m% / >band% = straight distance below the band / >1 m below / above (the real sampler falls back to the
closest-ahead frame when nothing ahead is in the band); cEp% = episodes flagged corner by sample_start_pose;
cHit% = the FINAL goal came from the corner candidates; bend = mean walk bend spawn->goal on hits; geo45% = walk bend
spawn frame -> goal frame >= 45 deg (any reason); cNW% = goal centre cell scores < goal_min_score; cUnk% = centre cell
unknown/void; disc<.6% = walkable share of the arrival disc < 0.6; flag% = goal frame is pose-flagged; back% = goal frame
earlier than spawn frame; arc/d = median walk-arc / straight; arcMx = max walk arc (m); tight% = walk arc > 60% of the
full-throttle reach (max_steps x step); mir% = mirrored episodes; doom% = spawn kept with its box over the crash threshold.
"""
    (o.out / "summary.txt").write_text("\n".join(lines) + "\n" + legend)
    (o.out / "sampler_log.txt").write_text(log.getvalue())
    keys = [k for k in all_rows[0]]
    with open(o.out / "draws.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(all_rows)
    print(legend)
    print(f"[audit] wrote {o.out}/<scene>.png, summary.txt, draws.csv, sampler_log.txt")


if __name__ == "__main__":
    main()
