#!/usr/bin/env python3
"""Offline-RL dataset (CQL + BC baseline, rebuttal 2026-12): the robot's RECORDED walks driven
through the REAL SceneEnv, with real camera frames instead of the world model.

Reviewer question: "is the world model needed?"  Answer we build: train the SAME policy network
offline, from the same real frames our method used (the 81-frame campus clips of the 10 RL
training scenes), with NO world model, and compare.

What this script does, per scene
--------------------------------
1. Walk.  The recorded positions (poses npz `positions`, METRES, 81 rows = the clip's 81 frames)
   are mapped to the env's nav frame exactly as the env does it (NavCalibration.from_npz: y is
   mirrored, see src/env/real_calibrated.py) and resampled to points spaced exactly STEP = 0.25 m
   along the polyline.
2. Actions.  Per resampled segment: yaw action = wrap(heading of next segment - current heading)
   / 0.3, throttle 1.0.  Integrating SceneEnv._advance_pose (rotate yaw, then step forward)
   from the first point reproduces the resampled path exactly unless a yaw action saturates
   (|a| > 1, i.e. a turn sharper than 0.3 rad per 0.25 m); the count is reported. In the env the
   actions are computed closed-loop toward the next resampled point (same formula; identical to
   the open-loop actions when nothing saturates, and recovers the walk when something does).
3. Episodes.  A start at every resampled point (poses flagged by the pose-vs-odometry screen are
   skipped, as training skipped them as spawns); per start up to --goals_per_start goals =
   RECORDED frame positions further along the walk, AHEAD of the start heading, whose
   STRAIGHT-LINE distance (the env's goal-distance semantics) is spread over
   [goal_dist_range lo, goal_dist] = the band the curriculum starts at .. the curriculum ceiling
   (2..10 m for "ours").  The episode is driven chunk by chunk (8 sub-actions = 2 m per decision)
   through SceneEnv.step until the env terminates it (goal radius), truncates it (crash, timeout)
   or the walk runs out.
4. Frames.  The stub world backend (RealFrameBackend below) answers render(pose) with the
   recorded clip frame NEAREST the pose in xy (ties within 0.3 m broken by heading), prepared
   exactly as the reconstructor's input views (diffsynth load_video, center-crop to W x H).
   The distance pose -> chosen frame is recorded (frame_dist_m).

How the stub plugs into SceneEnv (no edits to SceneEnv)
--------------------------------------------------------
SceneEnv(world_backend=RealFrameBackend, semantic_backend=VoidLabels, cfg=<the arm's
SceneEnvConfig>).  RealFrameBackend has NO sample_start_pose / sample_goal_position, so
SceneEnv.reset() takes its fallback branch and asks start_pose(scene) / goal_position(scene),
which return the pose and goal this script queued with backend.set_episode(start_pose, goal).
reset(options={"scene": s}) picks the scene and (because options is non-empty) disables the
random mirror -- the trainer mirrors on the fly.  defer_render stays False, so the env renders
every sub-step itself and stacks the views with its own code (_obs).  The config is the one
train_ppo_real.py builds (_scene_env_cfg) from the arm's real launch line; see build_config().

Reward terms (reward_source = map, i.e. the `ours_maplabels` ablation's reward)
--------------------------------------------------------------------------------
ACTIVE, computed by the env exactly as in training (scene cloud map + kinematics, no render):
  semantic (map terrain under the graded box), goal (progress), collision (map near box, 0.7 m),
  step cost, void (map), spin, smooth (action change), goal_bonus, crash (COLLTERM, map),
  timeout (distance-scaled; only when the env's step budget runs out), proximity (obstacle
  points of the cloud, delta form), proximity_ground (grass points of the cloud), speed_refund
  (SPEEDCOST, if on), and the reward_scale.
DISABLED here (set to 0 in the config, recorded in meta):
  coherence cost + coherence termination -- they read the world model's per-frame alpha coverage
  (how much Gaussian support the generated view had). A real camera frame has no such quantity;
  without a value SceneEnv would make them inert anyway (it prints a warning). Equivalent to
  coverage = 1.
INERT for this arm (off in the arm files; asserted 0): disagree (generated vs map labels),
  rgb_align (generated vs raster), image_void termination, refusal / halt terms.
NOT USED: the GENERATED labels (they come from the world model). The env still computes its
  image-path reading for diagnostics (map-vs-generated); we feed it an all-void label image, so
  the gen_* / phantom / missed / label_agree diagnostics are meaningless here and are not saved.

CPU only: needs the clips, poses npz and outputs/scene_clouds/clouds/<scene>_cloud.npz (the
map and proximity terms read the cloud). The reconstructor / GPU is never touched.

RUN ON EXPANSE (login node, ~5-15 min with 4 workers; output ~250-400 MB)
------------------------------------------------------------------------
    cd ~/wn/nav-rl
    PY=/home/jmizrahi/miniforge3/envs/neoverse/bin/python
    PYTHONNOUSERSITE=1 $PY scripts/offline/make_offline_dataset.py --workers 4
    PYTHONNOUSERSITE=1 $PY scripts/offline/check_offline_dataset.py ~/wn/outputs/offline/cql_dataset_v1.npz

  Defaults: --arm ours_stack3_chunk8 with reward_source forced to map (the result is checked
  against configs/arms/ours_maplabels.env), scenes = configs/arms/scenes_campus10.env, output
  <WN>/outputs/offline/cql_dataset_v1.npz where <WN> is the folder holding nav-rl/
  (~/wn on Expanse). Do NOT run it inside a GPU job: Expanse GPU nodes mount /home read-only.
  Quick smoke: add --scenes quad2_00 --max_starts 5 --out /tmp/offline_smoke.npz
  Optional: --env_config <run>/env_config.json (overrides the fields that file records),
            --look_ahead_log <training slurm.out> (use the look-ahead the run printed per scene).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
WN_ROOT = REPO_ROOT.parent                      # ~/wn on Expanse == /scratch/m000204-pm07b/joana on Marlowe
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
if (WN_ROOT / "NeoVerse").exists():
    sys.path.insert(1, str(WN_ROOT / "NeoVerse"))

# The sub-action keys the env sums into the reward (SceneEnv._step_single: reward = breakdown.total
# + spin + backward + smooth + goal_bonus + crash + proximity + proximity_ground + timeout
# + coherence + coherence_crash + speed_refund + refusal_bonus + disagree + rgb_align, with
# breakdown.total = semantic + goal + collision + step + void). Unscaled (env units);
# rew = reward_scale * sum(rc_*), checked per sample.
REWARD_COMPONENTS = ("semantic", "goal", "collision", "step", "void", "spin", "backward", "smooth",
                     "goal_bonus", "crash", "proximity", "proximity_ground", "timeout", "coherence",
                     "coherence_crash", "speed_refund", "refusal_bonus", "disagree", "rgb_align")


# =============================================================================================
# Pure functions (unit-tested in tests/test_offline_dataset.py)
# =============================================================================================

def wrap_angle(a):
    return (np.asarray(a, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def resample_polyline(xy: np.ndarray, step: float):
    """Points spaced exactly `step` metres along the polyline through `xy` (T,2), starting at
    xy[0]. Returns (pts (n,2), s (n,) arc length of each point, src (n,) fractional index into
    xy). The leftover tail shorter than `step` is dropped. Zero-length segments are skipped."""
    xy = np.asarray(xy, dtype=np.float64)[:, :2]
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-9])          # strictly increasing arc for interp
    arc_k, xy_k, idx_k = arc[keep], xy[keep], np.arange(len(xy), dtype=np.float64)[keep]
    n = int(math.floor(arc_k[-1] / step + 1e-9)) + 1
    s = np.arange(n, dtype=np.float64) * step
    pts = np.stack([np.interp(s, arc_k, xy_k[:, 0]), np.interp(s, arc_k, xy_k[:, 1])], axis=1)
    src = np.interp(s, arc_k, idx_k)
    return pts, s, src


def frame_arc_positions(xy: np.ndarray) -> np.ndarray:
    """Arc length along the walk of every recorded frame (T,)."""
    xy = np.asarray(xy, dtype=np.float64)[:, :2]
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])


def advance(x: float, y: float, yaw: float, throttle_m: float, yaw_rad: float):
    """SceneEnv._advance_pose in (x, y, yaw): rotate yaw first, then translate forward."""
    yaw = yaw + yaw_rad
    return x + throttle_m * math.cos(yaw), y + throttle_m * math.sin(yaw), yaw


def derive_actions(pts: np.ndarray, yaw0: float, step: float, yaw_step: float):
    """Open-loop actions that drive pts[0] -> pts[1] -> ... with the env kinematics, starting at
    heading yaw0. Returns (throttle (n-1,), yaw_action (n-1,) clipped to [-1,1], yaw_action_raw,
    poses (n,3) re-integrated). Unsaturated actions reproduce pts exactly (up to float error)."""
    n = len(pts)
    thr = np.ones(n - 1)
    raw = np.zeros(n - 1)
    poses = np.zeros((n, 3))
    x, y, yaw = float(pts[0, 0]), float(pts[0, 1]), float(yaw0)
    poses[0] = (x, y, yaw)
    for k in range(n - 1):
        d = pts[k + 1] - pts[k]
        h = math.atan2(d[1], d[0])
        raw[k] = float(wrap_angle(h - yaw)) / yaw_step
        a = float(np.clip(raw[k], -1.0, 1.0))
        thr[k] = float(np.clip(np.hypot(*d) / step, 0.0, 1.0))
        x, y, yaw = advance(x, y, yaw, thr[k] * step, a * yaw_step)
        poses[k + 1] = (x, y, yaw)
    return thr, np.clip(raw, -1.0, 1.0), raw, poses


def track_action(x: float, y: float, yaw: float, target, step: float, yaw_step: float):
    """Closed-loop version of derive_actions for one sub-step: the (throttle in [0,1], yaw action
    in [-1,1]) that brings the pose as close as the kinematics allow to `target`. Equal to
    derive_actions' action when the turn does not saturate."""
    dx, dy = float(target[0]) - x, float(target[1]) - y
    dist = math.hypot(dx, dy)
    if dist < 1e-9:
        return 0.0, 0.0
    bearing = math.atan2(dy, dx)
    a = float(np.clip(float(wrap_angle(bearing - yaw)) / yaw_step, -1.0, 1.0))
    new_yaw = yaw + a * yaw_step
    along = dist * math.cos(bearing - new_yaw)           # progress achievable along the new heading
    return float(np.clip(along / step, 0.0, 1.0)), a


def walk_progress(x: float, y: float, pts: np.ndarray, ptr: int, window: int = 4) -> int:
    """Index of the resampled point nearest (x, y) among pts[ptr : ptr+window] -- progress along
    the walk never goes backwards and cannot jump to a later pass of the same place."""
    hi = min(len(pts), ptr + window)
    d = np.hypot(pts[ptr:hi, 0] - x, pts[ptr:hi, 1] - y)
    return ptr + int(np.argmin(d))


def follow_walk(x: float, y: float, yaw: float, pts: np.ndarray, ptr: int, n: int, step: float, yaw_step: float):
    """Plan n sub-actions that follow the resampled walk from pose (x, y, yaw), progress pointer
    ptr: each sub-step aims at the point after the nearest one (walk_progress), so a robot pushed
    wide by a saturated turn converges back onto the walk instead of trailing a fixed index.
    Past the walk's end it stands still. Returns (actions [(throttle 0..1, yaw -1..1)] * n,
    simulated poses [(x, y, yaw)] * n, pointer after each sub-step)."""
    acts, poses, ptrs = [], [], []
    for _ in range(n):
        ptr = walk_progress(x, y, pts, ptr)
        if ptr + 1 < len(pts):
            t, ya = track_action(x, y, yaw, pts[ptr + 1], step, yaw_step)
        else:
            t, ya = 0.0, 0.0
        x, y, yaw = advance(x, y, yaw, t * step, ya * yaw_step)
        acts.append((t, ya)); poses.append((x, y, yaw))
        ptr = walk_progress(x, y, pts, ptr)
        ptrs.append(ptr)
    return acts, poses, ptrs


def nearest_frame(xy, yaw: float, frame_xy: np.ndarray, frame_yaw: np.ndarray, tie_m: float = 0.3,
                  max_heading_rad: float = math.pi / 2):
    """Index of the recorded frame nearest `xy` in xy. Exception: a walk that passes the same place
    twice in opposite directions must not show the view looking backwards, so among the frames
    within tie_m of the nearest distance, the nearest one whose recorded heading is within
    max_heading_rad of `yaw` wins; if none qualifies, the plain nearest. Returns (index,
    distance_m, heading_diff_rad)."""
    d = np.linalg.norm(np.asarray(frame_xy)[:, :2] - np.asarray(xy, dtype=np.float64)[None, :2], axis=1)
    hd_all = np.abs(wrap_angle(np.asarray(frame_yaw) - yaw))
    j = int(np.argmin(d))
    if hd_all[j] > max_heading_rad:
        cand = np.flatnonzero((d <= d[j] + tie_m) & (hd_all <= max_heading_rad))
        if len(cand):
            j = int(cand[int(np.argmin(d[cand]))])
    return j, float(d[j]), float(hd_all[j])


def choose_goals(start_xy, start_yaw: float, start_s: float, frame_xy: np.ndarray, frame_s: np.ndarray,
                 lo: float, hi: float, n_goals: int, min_sep: float = 0.0, bad_frames=(), rng=None):
    """Up to n_goals recorded frames further along the walk (arc > start_s), AHEAD of the start
    heading (the training sampler's rule for a forward-only robot), with straight-line distance in
    [lo, hi] and >= min_sep, spread over the band: one per target of linspace(lo, hi, n_goals)
    (jittered by rng when given), nearest unused candidate. Returns a sorted list of frame idx."""
    p = np.asarray(frame_xy, dtype=np.float64)[:, :2]
    d = np.linalg.norm(p - np.asarray(start_xy)[None, :2], axis=1)
    fwd = np.array([math.cos(start_yaw), math.sin(start_yaw)])
    ok = (frame_s > start_s + 1e-6) & (d >= lo) & (d <= hi) & (d >= min_sep) & ((p - np.asarray(start_xy)[None, :2]) @ fwd > 0.0)
    for b in bad_frames:
        if 0 <= b < len(ok):
            ok[b] = False
    cand = np.flatnonzero(ok)
    if len(cand) == 0 or n_goals <= 0:
        return []
    targets = np.linspace(lo, hi, n_goals)
    if rng is not None and n_goals > 1:
        targets = targets + rng.uniform(-0.5, 0.5, size=n_goals) * (hi - lo) / (n_goals - 1)
    chosen = []
    free = list(cand)
    for t in targets:
        if not free:
            break
        k = int(np.argmin(np.abs(d[free] - t)))
        chosen.append(int(free.pop(k)))
    return sorted(set(chosen))


def center_crop_resize(img: np.ndarray, W: int, H: int) -> np.ndarray:
    """diffsynth.utils.auxiliary.center_crop on a numpy RGB frame (scale to cover, LANCZOS,
    centre crop). Only used when diffsynth cannot be imported."""
    from PIL import Image
    im = Image.fromarray(img)
    w, h = im.size
    s = max(W / w, H / h)
    ow, oh = int(w * s), int(h * s)
    im = im.resize((ow, oh), resample=Image.LANCZOS)
    left, top = (ow - W) // 2, (oh - H) // 2
    return np.asarray(im.crop((left, top, left + W, top + H)).convert("RGB"))


def stack_indices(hist: list, k: int, stride: int) -> list:
    """SceneEnv._obs frame selection on a history list: oldest..newest."""
    return [hist[-1 - i * stride] for i in range(k)][::-1]


# =============================================================================================
# Stub backends
# =============================================================================================

def camera_w2c_nav(pose_robot: np.ndarray, cam_h: float) -> np.ndarray:
    """World(nav, metres) -> camera (OpenCV: x right, y down, z fwd) for a robot pose; the same
    camera RealWorldBackend renders (CalibratedRealWorldBackend._pose_nav_to_recon), without the
    recon-frame detour (its uniform 1/scale cancels in the projection)."""
    c2w = pose_robot.astype(np.float64).copy()
    c2w[:3, 3] += np.array([0.0, 0.0, cam_h])
    R_cam_local = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    c2w[:3, :3] = c2w[:3, :3] @ R_cam_local
    return np.linalg.inv(c2w).astype(np.float32)


class RealFrameBackend:
    """World backend for SceneEnv that renders nothing: render(pose) returns the recorded clip
    frame nearest the pose. Implements only what SceneEnv calls on this path: H, W, load_scene,
    render, start_pose, goal_position, plus _calib / _cache["K"] for look_ahead_auto."""

    last_coverage = None                         # no world model -> no alpha coverage

    def __init__(self, H: int, W: int):
        self.H, self.W = int(H), int(W)
        self._calib, self._cache, self._frames = {}, {}, {}
        self._frame_xy, self._frame_yaw = {}, {}
        self._current_scene_id = None
        self._next_start = self._next_goal = None
        self.render_log = []                     # (frame_idx, dist_m, heading_diff, x, y) per render

    def add_scene(self, scene: str, calib, frames: np.ndarray, K: np.ndarray) -> None:
        self._calib[scene] = calib
        self._frames[scene] = frames
        self._cache[scene] = {"K": np.asarray(K, dtype=np.float32)}
        self._frame_xy[scene] = np.asarray(calib.positions)[:, :2].astype(np.float64)
        h = np.asarray(calib.headings, dtype=np.float64)
        self._frame_yaw[scene] = np.arctan2(h[:, 1], h[:, 0])

    def load_scene(self, scene_id: str) -> None:
        if scene_id not in self._calib:
            raise ValueError(f"scene {scene_id} was not added to RealFrameBackend")
        self._current_scene_id = scene_id

    def set_episode(self, start_pose: np.ndarray, goal: np.ndarray) -> None:
        self._next_start = np.asarray(start_pose, dtype=np.float32).copy()
        self._next_goal = np.asarray(goal, dtype=np.float32).copy()

    def start_pose(self, scene_id: str) -> np.ndarray:
        assert self._next_start is not None, "call set_episode() before env.reset()"
        return self._next_start.copy()

    def goal_position(self, scene_id: str) -> np.ndarray:
        assert self._next_goal is not None, "call set_episode() before env.reset()"
        return self._next_goal.copy()

    def render(self, pose: np.ndarray):
        s = self._current_scene_id
        yaw = float(math.atan2(pose[1, 0], pose[0, 0]))
        j, dist, hd = nearest_frame(pose[:2, 3], yaw, self._frame_xy[s], self._frame_yaw[s])
        self.render_log.append((j, dist, hd, float(pose[0, 3]), float(pose[1, 3])))
        K = self._cache[s]["K"]
        return self._frames[s][j], K, camera_w2c_nav(pose, float(self._calib[s].camera_height_m))


class VoidLabels:
    """Semantic backend: the generated labels need the world model, so the env's image-path
    reading (diagnostic only when reward_source == map) sees an all-void label image."""

    def __init__(self, H: int, W: int):
        self._lab = np.zeros((H, W), dtype=np.int32)

    def segment(self, rgb):
        return self._lab


# =============================================================================================
# Config: the arm's real launch line -> train_ppo_real's argparse -> _scene_env_cfg
# =============================================================================================

def arm_launch_args(arm: str, scenes_file: str) -> tuple[list, dict]:
    """The python arguments scripts/slurm/train_ppo_real.sh builds for this arm (PRINTARGS=1, the
    same path `submit_arm.sh --dry` uses), plus the knobs the launcher reads outside BC_ARGS."""
    base, armf = REPO_ROOT / "configs/arms/_base_campus.env", REPO_ROOT / f"configs/arms/{arm}.env"
    scf = REPO_ROOT / f"configs/arms/{scenes_file}.env"
    for f in (base, armf, scf):
        if not f.exists():
            raise SystemExit(f"no such config file: {f}")
    env = {k: v for k, v in os.environ.items() if k not in ("LIVEGPUS", "SLURM_JOB_ID", "LOCALOUT", "WARMSTART")}
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")   # the launcher's `python` = ours
    cmd = (f'set -a; . "{base}"; . "{scf}"; . "{armf}"; set +a; '
           f'export SCENES="$(echo $SCENES_LIST | tr " " ",")"; '
           f'echo "KNOB_CLIPS_DIR: $CLIPS_DIR"; echo "KNOB_SCENES: $SCENES_LIST"; '
           f'PRINTARGS=1 bash scripts/slurm/train_ppo_real.sh')
    r = subprocess.run(["bash", "-c", cmd], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    out = r.stdout.splitlines()
    args_line = next((l[len("ARGS:"):] for l in out if l.startswith("ARGS:")), None)
    if args_line is None:
        raise SystemExit(f"launcher printed no ARGS line for arm {arm}:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    knobs = {"CLIPS_DIR": next(l.split(":", 1)[1].strip() for l in out if l.startswith("KNOB_CLIPS_DIR:")),
             "SCENES_LIST": next(l.split(":", 1)[1].strip() for l in out if l.startswith("KNOB_SCENES:")).split()}
    return shlex.split(args_line), knobs


class _Captured(Exception):
    pass


def parse_train_args(argv: list):
    """train_ppo_real.py's own argparse on argv (its parser lives inside main(); parse_args is
    intercepted so nothing after it runs)."""
    import argparse as _ap
    import train_ppo_real as T
    orig = _ap.ArgumentParser.parse_args

    def _grab(self, args=None, namespace=None):
        raise _Captured(orig(self, argv, namespace))
    _ap.ArgumentParser.parse_args = _grab
    try:
        T.main()
    except _Captured as e:
        return e.args[0], T
    finally:
        _ap.ArgumentParser.parse_args = orig
    raise RuntimeError("train_ppo_real.main() returned without parsing arguments")


ENV_CONFIG_RENAMES = {"semantic_weight": ("reward", "semantic"), "goal_weight": ("reward", "goal"),
                      "collision_weight": ("reward", "collision"), "step_cost": ("reward", "step_cost"),
                      "void_cost": ("reward", "void_cost"), "terrain_as_cost": ("reward", "terrain_as_cost")}


def apply_env_config(cfg, path: str) -> list:
    """Override the SceneEnvConfig fields that a run's env_config.json records (same names, plus
    the reward weights). Returns [(field, arm value, env_config value)] for every difference."""
    ec = json.loads(Path(path).read_text())
    names = {f.name for f in dataclasses.fields(cfg)}
    diffs = []
    for k, v in ec.items():
        if k in ENV_CONFIG_RENAMES:
            obj, attr = getattr(cfg, ENV_CONFIG_RENAMES[k][0]), ENV_CONFIG_RENAMES[k][1]
        elif k in names:
            obj, attr = cfg, k
        else:
            continue
        old = getattr(obj, attr)
        if isinstance(old, tuple) and isinstance(v, list):
            v = tuple(v)
        if old != v and not (isinstance(old, float) and isinstance(v, (int, float)) and abs(old - v) < 1e-12):
            diffs.append((k, old, v))
        setattr(obj, attr, v)
    return diffs


def build_config(a):
    """(args namespace, SceneEnvConfig, record dict) for the dataset env."""
    argv, knobs = arm_launch_args(a.arm, a.scenes_file)
    poses_dir = a.poses_dir or str(WN_ROOT / "outputs/poses")
    pre = ["--clips_dir", a.clips_dir or knobs["CLIPS_DIR"], "--poses_dir", poses_dir,
           "--labels_dir", str(WN_ROOT / "NeoVerse/outputs/sam3_labels"),
           "--output_dir", "/tmp/offline_dataset_unused"]
    targs, T = parse_train_args(pre + argv)
    disabled = {}
    if targs.reward_source != a.reward_source:
        disabled["reward_source"] = f"{targs.reward_source} -> {a.reward_source} (generated labels need the world model)"
        targs.reward_source = a.reward_source
    cfg = T._scene_env_cfg(targs)
    env_cfg_diffs = apply_env_config(cfg, a.env_config) if a.env_config else []
    cfg.reward_source = a.reward_source               # env_config would restore the run's "generated"
    # no world model -> no coverage; equivalent to coverage = 1 (the terms would be inert anyway)
    for f in ("coherence_cost_weight", "coherence_terminate_tau"):
        if float(getattr(cfg, f)) != 0.0:
            disabled[f] = f"{getattr(cfg, f)} -> 0 (reads the world model's alpha coverage; real frames have none)"
            setattr(cfg, f, 0.0)
    cfg.failure_snap_dir = None                        # no crash pictures
    cfg.memory_snap_every = 0
    cfg.defer_render = False
    cfg.random_spawn = True                             # irrelevant: the stub has no sample_start_pose
    cfg.mirror_prob = 0.0                               # the trainer mirrors on the fly
    if cfg.clouds_dir is None:
        raise SystemExit("the arm sets no clouds_dir: the map reward cannot be computed")
    if a.clouds_dir:
        cfg.clouds_dir = a.clouds_dir
    if cfg.trav_path and not os.path.isabs(cfg.trav_path):
        cfg.trav_path = str(REPO_ROOT / cfg.trav_path)
    # terms that would need a render or generated labels must be off in this arm
    for f in ("disagree_cost_weight", "rgb_align_cost_weight", "image_void_terminate_frac", "goal_noise_std"):
        assert float(getattr(cfg, f) or 0.0) == 0.0, f"{f} is on in this arm and needs the world model"
    # episode budget at the curriculum's final band (training grows it with the band)
    gd_hi = float(a.goal_hi if a.goal_hi is not None else (targs.goal_dist or 10.0))
    gr = [float(v) for v in targs.goal_dist_range.split(",")] if targs.goal_dist_range else [2.0, gd_hi]
    gd_lo = float(a.goal_lo if a.goal_lo is not None else gr[0])
    if float(cfg.max_steps_per_m or 0.0) > 0.0:
        cfg.max_steps = int(round(float(cfg.max_steps_base) + float(cfg.max_steps_per_m) * gd_hi))
    rec = {"arm": a.arm, "scenes_file": a.scenes_file, "launch_args": pre + argv, "scenes_in_arm": knobs["SCENES_LIST"],
           "disabled": disabled, "env_config": a.env_config, "env_config_overrides": [list(map(str, d)) for d in env_cfg_diffs],
           "goal_band_m": [gd_lo, gd_hi], "goal_min_sep_m": float(targs.goal_min_sep or 0.0),
           "max_steps": int(cfg.max_steps), "clips_dir": a.clips_dir or knobs["CLIPS_DIR"], "poses_dir": poses_dir}
    return targs, cfg, rec


def check_against_arm(a, rec) -> list:
    """Diff the launch line of --compare_arm (default ours_maplabels) against ours + reward_source
    override: the only expected difference is --reward_source."""
    if not a.compare_arm or not (REPO_ROOT / f"configs/arms/{a.compare_arm}.env").exists():
        return []
    argv, _ = arm_launch_args(a.compare_arm, a.scenes_file)
    def last(tokens):
        d = {}
        for n, t in enumerate(tokens):
            if t.startswith("--"):
                d[t] = tokens[n + 1] if n + 1 < len(tokens) and not tokens[n + 1].startswith("--") else ""
        return d
    mine, other = last(rec["launch_args"]), last(argv)
    return [f"{k}: {a.arm}={mine.get(k, '<absent>')!r} {a.compare_arm}={other.get(k, '<absent>')!r}"
            for k in sorted(set(mine) | set(other))
            if k not in ("--reward_source", "--clips_dir", "--poses_dir", "--labels_dir", "--output_dir")
            and mine.get(k, "<absent>") != other.get(k, "<absent>")]


# =============================================================================================
# Scene data
# =============================================================================================

def load_frames(video: str, W: int, H: int, num_frames: int = 81) -> tuple[np.ndarray, str]:
    """Clip frames exactly as the reconstructor got them (diffsynth load_video, center crop)."""
    try:
        from diffsynth.utils.auxiliary import load_video
        ims = load_video(video, num_frames, resolution=(W, H), resize_mode="center_crop", static_scene=False)
        return np.stack([np.asarray(im.convert("RGB")) for im in ims]).astype(np.uint8), "diffsynth.load_video"
    except ImportError:
        import cv2
        cap = cv2.VideoCapture(video)
        raw = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            raw.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if not raw:
            raise SystemExit(f"could not read {video}")
        idx = np.linspace(0, len(raw) - 1, num_frames, dtype=int)
        return np.stack([center_crop_resize(raw[i], W, H) for i in idx]), "cv2 + local center_crop (diffsynth missing)"


def scene_K(poses_npz: str, W: int, H: int):
    """The intrinsics the runtime reconstruction is conditioned on (poses npz `intrinsics_prior`,
    rescaled like CalibratedRealWorldBackend._intrinsics_prior_for); fallback: the npz `K`."""
    d = np.load(poses_npz)
    for key in ("intrinsics_prior", "K"):
        if key in d.files:
            K = np.asarray(d[key], dtype=np.float32)
            if K.shape == (3, 3) and float(K[1, 1]) > 0:
                if abs(2 * float(K[0, 2]) - float(W)) > 4:
                    sx, sy = float(W) / (2 * float(K[0, 2])), float(H) / (2 * float(K[1, 2]))
                    K = K.copy(); K[0, :] *= sx; K[1, :] *= sy
                return K, key
    raise SystemExit(f"{poses_npz}: no usable intrinsics_prior or K (look_ahead_auto needs fy, cy)")


def flagged_frames(scene: str) -> tuple[set, str]:
    p = WN_ROOT / f"outputs/pose_vs_odom_kprior/{scene}_pose_vs_odom.json"
    if not p.exists():
        return set(), "no pose_vs_odom json"
    fl = set(int(f) for f in json.loads(p.read_text()).get("flagged_frames", []))
    return {g for f in fl for g in (f - 1, f, f + 1)}, str(p)


def look_ahead_from_log(path: str) -> dict:
    pat = re.compile(r"look-ahead AUTO on (\S+): image bottom at ([0-9.]+) m -> box centre ([0-9.]+) m")
    out = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        m = pat.search(line)
        if m:
            out[m.group(1)] = float(m.group(3))
    return out


# =============================================================================================
# One scene
# =============================================================================================

_CTX: dict = {}       # (targs, cfg, rec) built once in main(); forked workers inherit it


def build_scene(job: dict) -> dict:
    import copy
    a = argparse.Namespace(**job["a"])
    scene, si = job["scene"], job["scene_idx"]
    targs, rec = _CTX["targs"], _CTX["rec"]
    cfg = copy.deepcopy(_CTX["cfg"])                    # the env mutates cfg (look-ahead per scene)
    from src.env.real_calibrated import NavCalibration
    from src.env.scene_env import SceneEnv

    H = int(getattr(targs, "render_height", None) or targs.obs_height)
    W = int(getattr(targs, "render_width", None) or targs.obs_width)
    oh, ow = (int(cfg.obs_out_hw[0]), int(cfg.obs_out_hw[1])) if cfg.obs_out_hw is not None else (H, W)
    step, ystep = float(cfg.step_size_m), float(cfg.yaw_step_rad)
    chunk, kst, stride = int(cfg.action_chunk), int(cfg.obs_frame_stack), int(cfg.obs_frame_stride)
    poses_npz = f"{rec['poses_dir']}/{scene}_poses.npz"
    cal = NavCalibration.from_npz(poses_npz)
    frames, loader = load_frames(f"{rec['clips_dir']}/{scene}.mp4", W, H)
    if len(frames) != len(cal.positions):
        raise SystemExit(f"{scene}: {len(frames)} clip frames but {len(cal.positions)} poses")
    K, Ksrc = scene_K(poses_npz, W, H)
    log = {"scene": scene, "frames_loader": loader, "K_source": Ksrc, "K": K.tolist(),
           "camera_height_m": float(cal.camera_height_m)}

    # cloud walk vs poses walk: same frame? (the map is built from the cloud's traj_positions)
    cp = Path(cfg.clouds_dir) / f"{scene}_cloud.npz"
    if not cp.exists():
        raise SystemExit(f"{scene}: no cloud at {cp} -- the map reward needs it")
    with np.load(cp) as c:
        if "traj_positions" in c.files and len(c["traj_positions"]) == len(cal.positions):
            tw = np.asarray(c["traj_positions"], float) * np.array([1.0, -1.0, 1.0])
            log["cloud_vs_poses_walk_max_m"] = float(np.abs(tw[:, :2] - cal.positions[:, :2]).max())

    backend = RealFrameBackend(H, W)
    backend.add_scene(scene, cal, frames, K)
    env = SceneEnv(world_backend=backend, semantic_backend=VoidLabels(H, W), scene_ids=[scene], cfg=cfg)
    # env.np_random is never consulted on this path: options pin the scene and switch the mirror
    # off, and goal_noise_std is 0 for the arm (asserted in build_config)
    return _drive_scene(a, scene, si, env, backend, cal, frames, cfg, rec, log, step, ystep, chunk, kst, stride, oh, ow)


def _drive_scene(a, scene, si, env, backend, cal, frames, cfg, rec, log, step, ystep, chunk, kst, stride, oh, ow):
    import cv2
    rng = np.random.default_rng(int(a.seed) * 1000 + si)
    fxy = np.asarray(cal.positions)[:, :2].astype(np.float64)
    fs = frame_arc_positions(fxy)
    pts, s, src = resample_polyline(fxy, step)
    yaw0 = math.atan2(pts[1, 1] - pts[0, 1], pts[1, 0] - pts[0, 0])
    _, _, raw, re_poses = derive_actions(pts, yaw0, step, ystep)
    sat = np.abs(raw) > 1.0 + 1e-9
    unsat_err = float(np.abs(re_poses[: int(np.argmax(sat)) if sat.any() else len(pts), :2]
                             - pts[: int(np.argmax(sat)) if sat.any() else len(pts)]).max())
    bad, bad_src = (set(), "kept (--keep_flagged)") if a.keep_flagged else flagged_frames(scene)
    log.update({"walk_m": float(fs[-1]), "n_resampled": int(len(pts)), "yaw_saturated": int(sat.sum()),
                "yaw_actions": int(len(raw)), "reintegration_err_before_first_saturation_m": unsat_err,
                "flagged_frames_excluded": sorted(int(b) for b in bad), "flagged_source": bad_src,
                "walk_xy": np.round(fxy, 3).tolist()})

    # look-ahead: the env's own auto rule from K (default) or the value the training run printed
    la_log = look_ahead_from_log(a.look_ahead_log) if a.look_ahead_log else {}
    if scene in la_log:
        env.cfg.look_ahead_auto = False
        env.cfg.look_ahead_dist = la_log[scene]
        log["look_ahead_m"] = la_log[scene]; log["look_ahead_source"] = a.look_ahead_log
    elif bool(env.cfg.look_ahead_auto):
        log["look_ahead_source"] = "SceneEnv look_ahead_auto from K"

    starts = list(range(0, len(pts) - 1, max(1, int(a.start_every))))
    starts = [i for i in starts if int(round(src[i])) not in bad]
    if a.max_starts:
        starts = starts[: int(a.max_starts)]
    lo, hi = rec["goal_band_m"]
    used = {}                                   # local frame idx -> compact idx in this scene's list
    out = {k: [] for k in ("obs_idx", "goal", "act", "rew", "next_obs_idx", "next_goal", "terminated",
                           "truncated", "episode", "frame_dist_m", "dbg_pose", "dbg_goal_xy",
                           "dbg_sub_xy", "dbg_frame_xy", "dbg_goal_frame", "dbg_start_idx", "dbg_walk_ran_out")}
    rc = {k: [] for k in REWARD_COMPONENTS}
    n_ep = 0; ends = {"goal": 0, "crash_or_env_trunc": 0, "walk_ran_out": 0}
    max_pose_err = 0.0; max_rew_err = 0.0; obs_checks = 0
    t0 = time.time()

    def cidx(j):
        if j not in used:
            used[j] = len(used)
        return used[j]

    def pose_of(i, yaw):
        c, sn = math.cos(yaw), math.sin(yaw)
        P = np.eye(4, dtype=np.float32)
        P[:3, 0] = (c, sn, 0.0); P[:3, 1] = (-sn, c, 0.0)
        P[0, 3], P[1, 3] = pts[i]
        return P

    for i in starts:
        yaw_i = math.atan2(pts[i + 1, 1] - pts[i, 1], pts[i + 1, 0] - pts[i, 0])   # face the walk
        goals = choose_goals(pts[i], yaw_i, s[i], fxy, fs, lo, hi, int(a.goals_per_start),
                             min_sep=rec["goal_min_sep_m"], bad_frames=bad, rng=rng if a.jitter_goals else None)
        for gf in goals:
            goal = np.array([fxy[gf, 0], fxy[gf, 1], 0.0], dtype=np.float32)   # recorded position, z = 0 as training
            backend.set_episode(pose_of(i, yaw_i), goal)
            backend.render_log.clear()
            obs, _ = env.reset(options={"scene": scene})
            assert not getattr(env, "_mirrored", False)
            hist = [backend.render_log[-1][0]] * ((kst - 1) * stride + 1)      # episode start repeats the first view
            ptr = i
            ep_id = si * 1_000_000 + n_ep
            n_ep += 1
            while True:
                P = env._robot_pose_world
                x, y, yaw = float(P[0, 3]), float(P[1, 3]), float(math.atan2(P[1, 0], P[0, 0]))
                dec_pose = (x, y, yaw)
                act = np.zeros(2 * chunk, dtype=np.float32)
                plan, sim, ptrs = follow_walk(x, y, yaw, pts, ptr, chunk, step, ystep)
                for m, (t, ya) in enumerate(plan):
                    act[2 * m] = t if not cfg.throttle01 else 2.0 * t - 1.0
                    act[2 * m + 1] = ya
                cur_idx = stack_indices(hist, kst, stride)
                goal_obs = obs["goal"].astype(np.float32)
                if a.verify_obs:
                    exp = np.concatenate([frames[j] for j in cur_idx], axis=2)
                    if (oh, ow) != exp.shape[:2]:
                        exp = np.concatenate([cv2.resize(frames[j], (ow, oh), interpolation=cv2.INTER_AREA) for j in cur_idx], axis=2)
                    assert np.array_equal(exp, obs["rgb"]), f"{scene}: stacked obs != expected frames {cur_idx}"
                    obs_checks += 1
                n_log = len(backend.render_log)
                obs, r, term, trunc, info = env.step(act)
                rl = backend.render_log[n_log:]
                sub_xy = np.full((chunk, 2), np.nan, np.float32); fr_xy = np.full((chunk, 2), np.nan, np.float32)
                for m, (j, dist, _hd, rx, ry) in enumerate(rl):
                    hist = (hist + [j])[-((kst - 1) * stride + 1):]
                    sub_xy[m] = (rx, ry); fr_xy[m] = fxy[j]
                    e = math.hypot(rx - sim[m][0], ry - sim[m][1])
                    max_pose_err = max(max_pose_err, e)
                n_exec = len(rl)
                ptr = ptrs[n_exec - 1] if n_exec else ptr
                walk_out = (not term and not trunc and ptr >= len(pts) - 1)
                comps = {k: float(info.get(k, 0.0)) for k in REWARD_COMPONENTS}
                max_rew_err = max(max_rew_err, abs(float(r) - float(cfg.reward_scale) * sum(comps.values())))
                out["obs_idx"].append([cidx(j) for j in cur_idx])
                out["goal"].append(goal_obs)
                out["act"].append(act)
                out["rew"].append(float(r))
                out["next_obs_idx"].append([cidx(j) for j in stack_indices(hist, kst, stride)])
                out["next_goal"].append(obs["goal"].astype(np.float32))
                out["terminated"].append(bool(term))
                out["truncated"].append(bool(trunc or walk_out))
                out["episode"].append(ep_id)
                out["frame_dist_m"].append(max((d for _, d, _, _, _ in rl), default=0.0))
                out["dbg_pose"].append(dec_pose)
                out["dbg_goal_xy"].append(goal[:2])
                out["dbg_sub_xy"].append(sub_xy)
                out["dbg_frame_xy"].append(fr_xy)
                out["dbg_goal_frame"].append(gf)
                out["dbg_start_idx"].append(i)
                out["dbg_walk_ran_out"].append(bool(walk_out))
                for k in REWARD_COMPONENTS:
                    rc[k].append(comps[k])
                if term:
                    ends["goal"] += 1; break
                if trunc:
                    ends["crash_or_env_trunc"] += 1; break
                if walk_out:
                    ends["walk_ran_out"] += 1; break
    order = sorted(used, key=used.get)
    log.update({"episodes": n_ep, "samples": len(out["rew"]), "ends": ends, "starts": len(starts),
                "max_env_vs_planned_pose_err_m": max_pose_err, "max_rew_vs_components_err": max_rew_err,
                "obs_checks": obs_checks, "frames_used": len(order), "seconds": round(time.time() - t0, 1),
                "look_ahead_m": float(env.cfg.look_ahead_dist)})
    fr = frames[order]
    if (oh, ow) != fr.shape[1:3]:
        fr = np.stack([cv2.resize(f, (ow, oh), interpolation=cv2.INTER_AREA) for f in fr])
    print(f"[{scene}] {log['samples']} samples, {n_ep} episodes from {len(starts)} starts, ends {ends}, "
          f"yaw saturated {int(sat.sum())}/{len(raw)}, frames {len(order)}, {log['seconds']} s", flush=True)
    return {"scene": scene, "scene_idx": si, "frames": fr, "frame_src_idx": np.asarray(order, np.int16),
            "out": out, "rc": rc, "log": log}


# =============================================================================================
# Main
# =============================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", default="ours_stack3_chunk8", help="configs/arms/<arm>.env on top of _base_campus.env")
    ap.add_argument("--compare_arm", default="ours_maplabels",
                    help="arm whose launch line must equal --arm's except --reward_source ('' = skip)")
    ap.add_argument("--scenes_file", default="scenes_campus10")
    ap.add_argument("--scenes", nargs="+", default=None, help="subset of the arm's scenes (default: all)")
    ap.add_argument("--reward_source", default="map", choices=("map",),
                    help="map = the recording's fused cloud map (generated labels need the world model)")
    ap.add_argument("--env_config", default=None, help="a run's env_config.json; overrides the fields it records")
    ap.add_argument("--look_ahead_log", default=None,
                    help="training slurm.out: use the per-scene 'look-ahead AUTO' values it printed")
    ap.add_argument("--clips_dir", default=None); ap.add_argument("--poses_dir", default=None)
    ap.add_argument("--clouds_dir", default=None)
    ap.add_argument("--goals_per_start", type=int, default=10)
    ap.add_argument("--goal_lo", type=float, default=None, help="default: low end of GOALRANGE (2 m)")
    ap.add_argument("--goal_hi", type=float, default=None, help="default: GOALDIST, the curriculum ceiling (10 m)")
    ap.add_argument("--jitter_goals", type=int, default=1, help="jitter the distance targets inside the band")
    ap.add_argument("--start_every", type=int, default=1, help="a start at every k-th resampled point")
    ap.add_argument("--max_starts", type=int, default=0, help="per scene; 0 = all (smoke tests)")
    ap.add_argument("--keep_flagged", action="store_true", help="also start/aim at pose-vs-odom flagged frames")
    ap.add_argument("--verify_obs", type=int, default=1, help="assert every stacked obs equals the recorded frames")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(WN_ROOT / "outputs/offline/cql_dataset_v1.npz"))
    a = ap.parse_args()

    t0 = time.time()
    targs, cfg, rec = build_config(a)
    _CTX.update(targs=targs, cfg=cfg, rec=rec)
    scenes = list(a.scenes or rec["scenes_in_arm"])
    unknown = [s for s in scenes if s not in rec["scenes_in_arm"]]
    if unknown:
        raise SystemExit(f"scenes not in the arm's training list: {unknown}")
    diffs = check_against_arm(a, rec)
    print(f"[config] arm {a.arm}, reward_source {cfg.reward_source}, chunk {cfg.action_chunk}, stack "
          f"{cfg.obs_frame_stack}/stride {cfg.obs_frame_stride}, step {cfg.step_size_m} m, yaw {cfg.yaw_step_rad} rad, "
          f"forward_only {cfg.forward_only}, throttle01 {cfg.throttle01}, goal radius {cfg.goal_radius} m, "
          f"max_steps {cfg.max_steps}, goal band {rec['goal_band_m']} m, reward_scale {cfg.reward_scale}", flush=True)
    print(f"[config] disabled: {rec['disabled']}", flush=True)
    if diffs:
        print(f"[config] !!! launch line differs from {a.compare_arm} beyond --reward_source:\n    " + "\n    ".join(diffs), flush=True)
    elif a.compare_arm:
        print(f"[config] launch line == {a.compare_arm} except --reward_source (checked)", flush=True)

    jobs = [{"a": vars(a), "scene": s, "scene_idx": k} for k, s in enumerate(scenes)]
    if a.workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(a.workers, len(jobs))) as pool:
            res = pool.map(build_scene, jobs)
    else:
        res = [build_scene(j) for j in jobs]

    # merge: frame indices become global
    frames, cols, rcs, logs, off = [], {}, {k: [] for k in REWARD_COMPONENTS}, [], 0
    scene_col, frame_scene, frame_src = [], [], []
    for r in res:
        o = r["out"]
        n = len(o["rew"])
        for k, v in o.items():
            if k in ("obs_idx", "next_obs_idx"):
                v = np.asarray(v, np.int32).reshape(n, -1) + off
            cols.setdefault(k, []).append(np.asarray(v))
        for k in REWARD_COMPONENTS:
            rcs[k].append(np.asarray(r["rc"][k], np.float32))
        scene_col.append(np.full(n, r["scene_idx"], np.int16))
        frames.append(r["frames"]); frame_scene.append(np.full(len(r["frames"]), r["scene_idx"], np.int16))
        frame_src.append(r["frame_src_idx"])
        off += len(r["frames"])
        logs.append(r["log"])
    cat = {k: np.concatenate(v) for k, v in cols.items()}
    H, W = frames[0].shape[1:3]
    try:
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                                    capture_output=True, text=True).stdout.strip())
    except Exception:
        git, dirty = "unknown", None
    meta = {
        "what": "offline RL dataset: recorded campus walks driven through SceneEnv with real frames (no world model)",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git, "git_dirty": dirty,
        "scenes": scenes, "H": int(H), "W": int(W), "stack": int(cfg.obs_frame_stack),
        "stride": int(cfg.obs_frame_stride), "chunk": int(cfg.action_chunk), "step_size_m": float(cfg.step_size_m),
        "yaw_step_rad": float(cfg.yaw_step_rad), "forward_only": bool(cfg.forward_only), "throttle01": bool(cfg.throttle01),
        "goal_radius_m": float(cfg.goal_radius), "reward_source": cfg.reward_source, "reward_scale": float(cfg.reward_scale),
        "reward_components": list(REWARD_COMPONENTS),
        "rew_definition": "env.step reward (scaled, summed over the executed sub-steps); rc_* are the unscaled env-unit components, rew = reward_scale * sum(rc_*)",
        "act_definition": "policy action units: 8 x (throttle, yaw) in [-1,1]; throttle <0 = stop (forward_only); NOT mirrored",
        "goal_definition": "SceneEnv goal obs (dx, dy, atan2(dy,dx)) in the robot frame, metres, unmirrored",
        "obs_idx_definition": "indices into frames, oldest..newest; stride counted in env SUB-steps; at episode start the first view repeats",
        "terminated_definition": "env terminated (goal radius reached)",
        "truncated_definition": "env truncated (crash termination, step budget) OR the recorded walk ran out before the goal",
        "frame_dist_definition": "max over the sample's executed sub-steps of |env pose - chosen recorded frame position| (xy, m)",
        "disabled_terms": rec["disabled"],
        "inert_terms": "disagree, rgb_align, image_void termination, refusal/halt: off in the arm files (asserted)",
        "generated_label_diagnostics": "not saved: the env's image-path reading saw an all-void label image",
        "config_record": rec, "arm_diff_vs_compare_arm": diffs,
        "cfg": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                for k, v in dataclasses.asdict(cfg).items()},
        "args": vars(a), "per_scene": logs, "frame_scene": "frame_scene array: scene index of each frame",
        "dbg_keys": "dbg_* arrays are for check_offline_dataset.py only (decision pose x,y,yaw; goal xy; per-sub-step env xy; chosen frame xy; goal frame; start index; walk ran out)",
        "seconds": round(time.time() - t0, 1),
    }
    save = {"frames": np.concatenate(frames).astype(np.uint8),
            "obs_idx": cat["obs_idx"].astype(np.int32), "goal": cat["goal"].astype(np.float32),
            "act": cat["act"].astype(np.float32), "rew": cat["rew"].astype(np.float32),
            "next_obs_idx": cat["next_obs_idx"].astype(np.int32), "next_goal": cat["next_goal"].astype(np.float32),
            "terminated": cat["terminated"].astype(bool), "truncated": cat["truncated"].astype(bool),
            "scene": np.concatenate(scene_col).astype(np.int16), "episode": cat["episode"].astype(np.int32),
            "frame_dist_m": cat["frame_dist_m"].astype(np.float32),
            "frame_scene": np.concatenate(frame_scene), "frame_src_idx": np.concatenate(frame_src),
            "meta": np.array(json.dumps(meta, default=str))}
    for k in REWARD_COMPONENTS:
        save[f"rc_{k}"] = np.concatenate(rcs[k]).astype(np.float32)
    for k in ("dbg_pose", "dbg_goal_xy", "dbg_sub_xy", "dbg_frame_xy"):
        save[k] = cat[k].astype(np.float32)
    save["dbg_goal_frame"] = cat["dbg_goal_frame"].astype(np.int16)
    save["dbg_start_idx"] = cat["dbg_start_idx"].astype(np.int32)
    save["dbg_walk_ran_out"] = cat["dbg_walk_ran_out"].astype(bool)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **save)
    N = len(save["rew"])
    sz = os.path.getsize(a.out) / 1e6
    print(f"[done] {a.out}: N={N} samples, {len(save['frames'])} frames {H}x{W}, {sz:.0f} MB, "
          f"{time.time() - t0:.0f} s", flush=True)
    for lg in logs:
        print(f"    {lg['scene']:12s} walk {lg['walk_m']:5.1f} m  samples {lg['samples']:5d}  ep {lg['episodes']:4d}  "
              f"ends {lg['ends']}  yaw sat {lg['yaw_saturated']}/{lg['yaw_actions']}  look-ahead {lg['look_ahead_m']:.2f} m  "
              f"pose err {lg['max_env_vs_planned_pose_err_m']:.1e}  rew err {lg['max_rew_vs_components_err']:.1e}  "
              f"cloud-vs-poses walk {lg.get('cloud_vs_poses_walk_max_m', float('nan')):.3f} m", flush=True)
    if sz > 500:
        print(f"[done] WARNING: {sz:.0f} MB is above the 500 MB budget (home quota)", flush=True)


if __name__ == "__main__":
    main()
