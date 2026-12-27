"""Metric-calibrated real backend + Gaussian-label semantic backend (Milestone B/C glue).

Adds two things on top of real_backend.RealWorldBackend, using artifacts we
already produced and validated:

1. CalibratedRealWorldBackend — SceneEnv talks METERS in a gravity-aligned
   "nav frame" (x/y ground plane, z up, ground at z=0 — the same frame
   scripts/extract_poses.py writes poses.npz in). This backend converts nav-frame
   robot poses to recon-frame camera poses using the per-scene calibration
   stored in that npz (plane normal/offset + metric scale), so
   SceneEnvConfig.step_size_m, look_ahead_dist, and the GO2 body dims are all
   REAL meters. start_pose()/goal_position() come from the clip's real
   trajectory (start = frame 0, goal = a configurable frame index's position).

2. GaussianLabelBackend — SemanticBackend for the reward that NEVER looks at
   generated RGB. On each render, the world backend also rasterizes the
   `labels` feature from the SAM3-labeled Gaussians at the same pose (real
   observed geometry -> projected class map). Holey/unseen pixels come out as
   void, which the traversability table already treats as collision-worthy →
   "unknown = risky" keeps the policy inside the reconstructed volume, where
   observations are trustworthy too.

The math here inverts scripts/extract_poses.poses_from_c2w_recon exactly:
    forward:  p_nav = s * (R_up @ R_rs @ p_recon - [0, 0, ground_z])
    inverse:  p_recon = (R_up @ R_rs)^T @ (p_nav / s + [0, 0, ground_z])
Verified by round-trip test (see scripts/test_calibration.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .real_backend import RealWorldBackend, RealWorldBackendConfig, R_SCENE_TO_RECON


def _rotation_aligning_to_z(normal: np.ndarray) -> np.ndarray:
    """Same Rodrigues construction as scripts/extract_poses.py (kept in sync)."""
    n = normal / np.linalg.norm(normal)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.clip(n @ z, -1.0, 1.0))
    if c > 1.0 - 1e-8:
        return np.eye(3)
    if c < -1.0 + 1e-8:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(n, z)
    axis /= np.linalg.norm(axis)
    s = np.sqrt(1.0 - c * c)
    Kx = np.array([[0.0, -axis[2], axis[1]],
                   [axis[2], 0.0, -axis[0]],
                   [-axis[1], axis[0], 0.0]])
    return np.eye(3) + s * Kx + (1.0 - c) * (Kx @ Kx)


@dataclass
class NavCalibration:
    """Per-scene nav(metric, z-up, ground z=0) <-> recon(normalized) transform."""
    A: np.ndarray            # (3,3) = R_up @ R_rs : recon -> aligned-scene rotation
    ground_z: float          # aligned-scene z of the ground plane (pre-scale)
    scale: float             # meters per recon unit
    positions: np.ndarray    # (T,3) real robot trajectory in nav frame (meters)
    headings: np.ndarray     # (T,3)
    camera_height_m: float   # camera mount height used at extraction

    @classmethod
    def from_npz(cls, path: str | Path) -> "NavCalibration":
        d = np.load(path)
        R_rs = R_SCENE_TO_RECON.T.astype(np.float64)
        R_up = _rotation_aligning_to_z(d["plane_normal_scene"].astype(np.float64))
        # YAW-MIRROR FIX (2026-08-13): the scene convention behind the npz is
        # left-handed ("x fwd, y RIGHT, z up"), which made the nav frame
        # left-handed too — commanded turn-left rendered as a visual
        # turn-right (confirmed by pose_direction_check sweep videos on two
        # scenes; the 07-20 deployment note predicted it). Fix: flip nav y
        # ONCE here, at the calibration boundary (nav' = F·nav,
        # F = diag(1,-1,1)). The flip cancels in every nav→recon composition
        # (A'ᵀ·F·F = Aᵀ on points, and the composed camera rotation is
        # column-for-column identical — verified by hand), so rendering is
        # bit-identical for the same physical pose. But the nav frame is now
        # right-handed: +yaw about +z MEANS turn-left in the image, and
        # real-robot action transfer needs no sign mirroring.
        # POLICY CHECKPOINTS trained before this fix learned the mirrored
        # convention — retrain (v14) before evaluating them.
        F = np.diag([1.0, -1.0, 1.0])
        return cls(
            A=F @ (R_up @ R_rs),
            ground_z=float(-d["plane_offset_scene"]),
            scale=float(d["scale_m_per_unit"]),
            positions=d["positions"].astype(np.float64) @ F,
            headings=d["headings"].astype(np.float64) @ F,
            camera_height_m=float(d["camera_height_m"]) if "camera_height_m" in d else 0.25,
        )

    # ---- point maps ----
    def nav_to_recon_point(self, p_nav: np.ndarray) -> np.ndarray:
        return self.A.T @ (p_nav / self.scale + np.array([0.0, 0.0, self.ground_z]))

    def recon_to_nav_point(self, p_recon: np.ndarray) -> np.ndarray:
        return self.scale * (self.A @ p_recon - np.array([0.0, 0.0, self.ground_z]))

    # ---- pose maps ----
    def nav_cam_to_recon_cam(self, c2w_nav: np.ndarray) -> np.ndarray:
        """(4,4) camera-to-world in nav frame -> camera-to-world in recon frame."""
        out = np.eye(4)
        out[:3, :3] = self.A.T @ c2w_nav[:3, :3]
        out[:3, 3] = self.nav_to_recon_point(c2w_nav[:3, 3])
        return out

    def nav_world_to_recon_homogeneous(self) -> np.ndarray:
        """(4,4) M with X_recon_h = M @ X_nav_h (linear part includes 1/scale).
        Composing w2c_recon @ M gives a w2c usable on nav-frame points: the
        uniform 1/scale on xyz cancels in the pinhole division, so pixel
        coordinates are exact."""
        M = np.eye(4)
        M[:3, :3] = self.A.T / self.scale
        M[:3, 3] = self.A.T @ np.array([0.0, 0.0, self.ground_z])
        return M

    def walk_direction(self, frame: int, half: int = 2) -> "np.ndarray | None":
        """Unit xy direction the walk MOVES at `frame` (positions[f+half] -
        positions[f-half]); None when the robot stood still there."""
        n = len(self.positions)
        a, b = max(0, frame - half), min(n - 1, frame + half)
        mv = np.asarray(self.positions[b], float) - np.asarray(self.positions[a], float)
        mv[2] = 0.0
        if np.linalg.norm(mv) < 0.05 * max(b - a, 1):
            return None
        return mv / np.linalg.norm(mv)

    def robot_pose_nav(self, frame: int, heading_from_walk: bool = False) -> np.ndarray:
        """(4,4) robot-to-nav-world pose from the real trajectory (z=0, yaw from
        the recorded camera heading, or -- 2026-09-07, Joana's spawn-pose check
        -- from the direction the walk moves, which the pose estimator's yaw
        errors do not touch; falls back to the recorded heading when standing)."""
        fwd = None
        if heading_from_walk:
            fwd = self.walk_direction(frame)
        if fwd is None:
            fwd = self.headings[frame].copy()
            fwd[2] = 0.0
        fwd = np.asarray(fwd, float).copy()
        fwd /= max(np.linalg.norm(fwd), 1e-8)
        up = np.array([0.0, 0.0, 1.0])
        pose = np.eye(4)
        # Right-handed since the 2026-08-13 yaw-mirror fix (see from_npz):
        # +y = up × fwd, det = +1. The old left-handed +y = fwd × up (needed
        # while the nav frame itself was mirrored — see the 07-20 note in git
        # history) composed with the flipped A to the SAME recon camera, so
        # rendering is unchanged; only the meaning of +yaw is now physical.
        pose[:3, 0] = fwd
        pose[:3, 1] = np.cross(up, fwd)
        pose[:3, 2] = up
        pose[:3, 3] = self.positions[frame] * np.array([1.0, 1.0, 0.0])
        return pose.astype(np.float32)


@dataclass
class CalibratedBackendConfig(RealWorldBackendConfig):
    # scene_id -> extract_poses npz (metric calibration + real trajectory)
    scene_poses_paths: dict = field(default_factory=dict)
    # scene_id -> SAM3 label npz (labels attach to Gaussians -> reward rasterization)
    scene_labels_paths: dict = field(default_factory=dict)
    # goal = real-trajectory position at this frame index (metric nav frame)
    goal_frame: int = 45
    # spawn curriculum: cap the spawn range. None = anywhere up to goal_frame-5
    # (short-range task); small value (e.g. 3) = full traverses from the start.
    spawn_max_frame: "int | None" = None
    # rung 6: sample the goal frame per EPISODE from this inclusive range instead
    # of the fixed goal_frame. Spawns then range over the whole trajectory, so
    # the policy also sees goals BEHIND it (learns to turn around / not overshoot).
    goal_frame_range: "tuple[int, int] | None" = None
    # rung 7 (multi-scene): max scene caches resident on GPU at once; older
    # ones are evicted to CPU and lazily moved back when their scene activates.
    # Each rasterizer-only cache is well under 1 GB, so a few coexist fine —
    # the cap is a guardrail, not a bottleneck.
    max_gpu_scenes: int = 2
    # v6d: spawn-goal separation guard is now a config knob. 1.0 was v6b/v6c's
    # close-range-exposure value; 1.5 is v6's (the only config that has learned
    # this task). Suspect in the v6c post-mortem — knob added to test it.
    goal_min_sep_m: float = 1.0
    # Designed obstacle/detour tests: pin the goal to an arbitrary nav-frame
    # (x, y) instead of a trajectory frame — e.g. just past a tree, so the
    # straight line crosses it. Overrides goal_frame/goal_frame_range.
    goal_xy_override: "tuple[float, float] | None" = None
    # RW5-v2 (advisor spec): fixed spawn->goal distance. When set, the goal
    # frame is chosen (within goal_frame_range) so the straight-line distance
    # from the spawn is as close as possible to this many meters.
    goal_dist_m: "float | None" = None
    # J-spec (2026-08-31, Jing meeting): goals at a random bearing (full 360,
    # NOT on the trajectory) and a random distance drawn from goal_dist_range.
    # Goals may land on non-traversable ground BY DESIGN — with the strict
    # traversability table the optimal policy walks the sidewalk to the edge
    # nearest the goal and stops. The robot itself stays on-corridor, so the
    # world model is never asked to render where reconstruction is empty.
    goal_dir_360: bool = False
    goal_dist_range: "tuple | None" = None      # (lo_m, hi_m), e.g. (5, 10)
    # Sliding-window distance curriculum. None = the near end stays pinned
    # wherever it started, so 2 m goals remain in the mix at full difficulty
    # (Joana, 2026-09-03: "if the policy starts getting goals at 2m maybe we
    # should add a curriculum that takes the closer goals away"). Set to a
    # width in metres and the range becomes (max(lo0, hi - width), hi), so
    # trivially close goals retire as the far end grows.
    goal_dist_window_m: "float | None" = None
    # CORNER GOALS (2026-09-21, Joana: "give them more corners"): with probability goal_turn_mix a
    # path goal must lie beyond a bend of the walk: the walk direction at the goal frame differs
    # from the direction at the spawn frame by at least goal_turn_deg. Falls back to the plain
    # draw when no frame in the distance band satisfies it (straight walks). 0 = off.
    goal_turn_deg: float = 0.0
    goal_turn_mix: float = 0.0
    # corner goals must lie at least this far ALONG THE WALK past the first bend (2026-09-21 evening,
    # Joana: "the robot can't just go in a straight line and has to detour"; on the stub L-walk 18% of
    # goals landed within 1 m of the bend, where the straight line is still walkable). 0 = off.
    goal_turn_beyond_m: float = 2.0
    # Cone constraint (2026-08-31, her spin sweep verdict: single-pass capture
    # only supports a forward viewing cone — backward views render the backs
    # of one-sided splats and the reward labels there are garbage). Goals are
    # sampled within +-goal_cone_deg/2 of the path tangent at the spawn.
    # 360 = unconstrained (the original J-spec; valid once pano scenes land).
    goal_cone_deg: float = 360.0
    # Pano side views are OPT-IN (her rule 2026-08-31: keep the dense-data
    # refinement and the pano experiment SEPARATE while pano is unproven —
    # auto-append on file presence would silently confound them).
    use_pano_views: bool = False
    # Spawn jitter (her J-v2 spec 2026-08-31): rotate/offset the spawn pose so
    # the policy can't equate "diverged from spawn axis" with "bad terrain" —
    # it must learn to stop at GRASS, not at deviation. Values certified by
    # the cold-start jitter walks (sy20/sl0.4) and the strafe cov sweep.
    spawn_yaw_jitter_deg: float = 0.0
    spawn_lat_jitter_m: float = 0.0
    # 2026-09-07: spawn heading = the walk's direction of travel instead of the
    # recorded camera yaw (spawn_pose_check found 30-150 deg errors on turns
    # and on GTc2d210 throughout). The goal cone is centred on it too.
    spawn_heading_from_walk: bool = False
    # 2026-09-07: spawn ONLY at these frames per scene, chosen from the goal
    # sheets: "gnd_AUd210:10,20,30,40,50,55;gnd_AUw360:10,20,40,50". Scenes
    # not listed keep the [spawn_min, spawn_max) range.
    spawn_frames_by_scene: str = ""
    # v14 palette version for the semantic pipe's colorize/DECODE. MUST match
    # the checkpoint's training palette: v21 and earlier = 1, v22b = 2,
    # v23 = 3, v24/v25 line = 4. Wrong version decodes to wrong classes and
    # silently poisons the reward (the live_backend gap, closed 2026-08-31).
    sem_palette_version: int = 1
    # Every Nth pano side-view frame joins the reconstruction (243 full views
    # OOM the gs_head; 3 -> 81+27+27=135). Raise to 4-5 if OOM persists.
    pano_view_stride: int = 3
    # FUSION WINDOW (2026-09-13, see src/env/window.py). render_window > 0:
    # RGB/depth/labels are rasterized from the w recorded frames nearest the
    # query only (static-21 = the middle ground between static and dynamic).
    # coverage_window > 0: the coverage statistic the coherence gate reads is
    # computed from that window (one extra opacity-only raster per step); the
    # image may still come from the full fusion. 0 = today's behaviour.
    render_window: int = 0
    coverage_window: int = 0
    # Spawn validity (her check): only spawn on frames whose ground patch is
    # labeled with one of these class ids (e.g. (6, 8) = sidewalk/pavement).
    # None = no filtering (all runs before this).
    spawn_label_classes: "tuple | None" = None
    # Keep spawns out of the weak-reconstruction zone at the clip's edges
    # (live generation confabulates there — measured 2026-08-29).
    spawn_min_frame: int = 0


class CalibratedRealWorldBackend(RealWorldBackend):
    """RealWorldBackend that speaks the metric nav frame and rasterizes labels.

    render(pose) takes a (4,4) ROBOT-to-nav-world pose in METERS. Returns
    (rgb, K, w2c_nav) where w2c_nav projects nav-frame points to pixels —
    exactly what SceneEnv's reward needs. After every render, the label map
    rasterized from the Gaussians at the same pose is stored in
    `_last_semantic_image` for GaussianLabelBackend.
    """

    def __init__(self, cfg: CalibratedBackendConfig):
        super().__init__(cfg)
        self.cfg: CalibratedBackendConfig = cfg
        self._calib: dict[str, NavCalibration] = {}
        self._last_semantic_image: Optional[np.ndarray] = None

    # ---------- scene registration ----------

    def load_scene(self, scene_id: str) -> None:
        if scene_id not in self._calib:
            poses_path = self.cfg.scene_poses_paths.get(scene_id)
            if not poses_path:
                raise ValueError(f"no poses npz configured for scene {scene_id}")
            self._calib[scene_id] = NavCalibration.from_npz(poses_path)
        # Parent calls _reconstruct_scene(video_path) without the scene id;
        # stash it so the label-attachment override can find the labels npz.
        self._current_loading_scene_id = scene_id
        super().load_scene(scene_id)
        if self.cfg.render_mode == "rasterizer_only":
            self._activate_scene_on_gpu(scene_id)

    _gpu_lru: "list | None" = None

    def _activate_scene_on_gpu(self, scene_id: str) -> None:
        """Rung 7 residency management: ensure the active scene's cache is on
        the GPU; evict least-recently-used caches to CPU past max_gpu_scenes.
        (Diffusion mode keeps its own stricter discipline — everything CPU.)"""
        import torch
        from .real_backend import _move_tree_to
        if self._reconstructor is None:
            return
        device = next(self._reconstructor.parameters()).device
        if device.type == "cpu":
            return
        scene = self._cache[scene_id]
        if torch.is_tensor(scene.get("K")) and scene["K"].device.type == "cpu":
            self._cache[scene_id] = _move_tree_to(scene, device)
        if self._gpu_lru is None:
            self._gpu_lru = []
        self._gpu_lru = [s for s in self._gpu_lru if s != scene_id and s in self._cache]
        self._gpu_lru.append(scene_id)
        while len(self._gpu_lru) > max(1, int(self.cfg.max_gpu_scenes)):
            victim = self._gpu_lru.pop(0)
            self._cache[victim] = _move_tree_to(self._cache[victim], "cpu")
            torch.cuda.empty_cache()

    def start_pose(self, scene_id: str) -> np.ndarray:
        return self._calib[scene_id].robot_pose_nav(0)

    def _corner_spawn_frames(self, scene_id: str, frames, rng_lo_hi) -> list:
        """Frames of `frames` that have a bend of >= cfg.goal_turn_deg within the goal band ahead
        of them (2026-09-21, Joana: "THERE'S A CORNER THERE": the corner rule can only pick a
        goal beyond a bend when the spawn is BEFORE the bend; the spawn draw must know that)."""
        cal = self._calib[scene_id]
        turn = float(getattr(self.cfg, "goal_turn_deg", 0.0) or 0.0)
        if turn <= 0.0 or not frames:
            return []
        pos = np.asarray(cal.positions)[:, :2]
        dirs = [cal.walk_direction(k) for k in range(len(pos))]
        lo_d, hi_d = (float(rng_lo_hi[0]), float(rng_lo_hi[1])) if rng_lo_hi else (1.0, 1e9)
        # 2026-12-27 (goal audit): goals can only come from goal_frame_range (sample_goal_position caps them at e.g.
        # frame 70), but this search accepted spawns whose only corner goal lay beyond it; the goal draw then found no
        # corner candidate and fell back to a short ahead goal. Search the SAME window the goal draw uses.
        _gfr = getattr(self.cfg, "goal_frame_range", None)
        g_lo, g_hi = ((int(_gfr[0]), min(int(_gfr[1]), len(pos) - 1)) if _gfr is not None else (0, len(pos) - 1))
        beyond = float(getattr(self.cfg, "goal_turn_beyond_m", 0.0) or 0.0)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))])
        keep = []
        for f in frames:
            d0 = dirs[f]
            if d0 is None:
                continue
            d = np.linalg.norm(pos - pos[f], axis=1)
            fwd = np.asarray(d0[:2])
            ahead = ((pos - pos[f]) @ fwd) > 0.0
            kb = None                                   # first frame after f where the walk has bent
            for k in range(f + 1, len(pos)):
                if dirs[k] is None:
                    continue
                c = float(np.clip(np.dot(fwd, np.asarray(dirs[k][:2])), -1.0, 1.0))
                bend = float(np.degrees(np.arccos(c)))
                if kb is None:
                    if bend >= turn:
                        kb = k
                        if arc[kb] - arc[f] < beyond:
                            break                       # spawn too close to the bend: a straight line would still fit
                    else:
                        continue
                # a usable GOAL frame: ahead, in the band, still bent, and `beyond` m of walk past the bend
                if (g_lo <= k <= g_hi and ahead[k] and lo_d <= d[k] <= hi_d and turn <= bend <= 150.0
                        and arc[k] - arc[kb] >= beyond):
                    keep.append(f); break
        return keep

    def sample_start_pose(self, scene_id: str, rng) -> np.ndarray:
        """Spawn curriculum: a random pose along the REAL trajectory, upstream
        of the goal (so some spawns are near it -> early successes to learn from).

        spawn_min_frame (2026-08-29): the reconstruction is weakest at the
        clip's edges (few overlapping views) and live generation there
        confabulates (the girl/sheep frames) — keep spawns out of that zone."""
        cal = self._calib[scene_id]
        lo = max(0, int(self.cfg.spawn_min_frame))
        if (self.cfg.goal_frame_range is not None
                or getattr(self.cfg, "goal_xy_override", None) is not None):
            # goal varies, or it is a fixed WORLD point rather than a path
            # frame — either way "stay upstream of goal_frame" is meaningless.
            # With goal_xy set, the old clamp used goal_frame's default of 30,
            # so hi=25 was then forced up to lo+1: a spawn range of exactly ONE
            # frame, and 20 identical episodes that looked like a real result
            # (2026-09-01).
            hi = len(cal.positions) - 6
        else:
            hi = min(self.cfg.goal_frame - 5, len(cal.positions) - 6)
        hi = max(lo + 1, hi)
        _sf = str(getattr(self.cfg, "spawn_frames_by_scene", "") or "").strip()
        if _sf:
            _lists = {}
            for tok in _sf.split(";"):
                if ":" in tok:
                    k, v = tok.split(":", 1)
                    _lists[k.strip()] = [int(x) for x in v.split(",") if x.strip()]
            if scene_id in _lists and _lists[scene_id]:
                _fr = [f for f in _lists[scene_id] if 0 <= f < len(cal.positions) - 1]
                # corner episode? decided HERE, once per episode, and read by sample_goal_position
                _mix = float(getattr(self.cfg, "goal_turn_mix", 0.0) or 0.0)
                self._corner_episode = bool(float(getattr(self.cfg, "goal_turn_deg", 0.0) or 0.0) > 0.0
                                            and _mix > 0.0 and float(rng.random()) < _mix)
                if self._corner_episode:
                    _pre = self._corner_spawn_frames(scene_id, _fr, getattr(self.cfg, "goal_dist_range", None))
                    self._corner_spawn_stats = getattr(self, "_corner_spawn_stats", [0, 0])
                    self._corner_spawn_stats[1] += 1
                    if _pre:
                        _fr = _pre; self._corner_spawn_stats[0] += 1
                    else:
                        self._corner_episode = False      # straight walk in this band: plain episode
                    if self._corner_spawn_stats[1] % 100 == 0:
                        print(f"[goals] corner episodes {self._corner_spawn_stats[0]}/{self._corner_spawn_stats[1]} "
                              f"had a spawn before a bend (band {getattr(self.cfg, 'goal_dist_range', None)})", flush=True)
                if not getattr(self, "_spawn_list_announced", {}).get(scene_id):
                    if not hasattr(self, "_spawn_list_announced"):
                        self._spawn_list_announced = {}
                    self._spawn_list_announced[scene_id] = True
                    print(f"[spawn frames] {scene_id}: spawning only at frames {_fr}", flush=True)
                return self._jitter_spawn(
                    cal.robot_pose_nav(int(_fr[int(rng.integers(0, len(_fr)))]),
                                       heading_from_walk=bool(getattr(self.cfg, "spawn_heading_from_walk", False))), rng)
        if self.cfg.spawn_max_frame is not None:
            hi = max(lo + 1, min(hi, self.cfg.spawn_max_frame))
        # SHOUT if the spawn range has collapsed. This has now bitten twice:
        # 2026-09-01 with goal_xy (hi forced to lo+1 -> 20 identical episodes
        # that read as a real result), and 2026-09-03 in eval, where
        # goal_frame_range was unset so hi = goal_frame(30) - 5 = 25 while
        # spawn_min was raised to 50 -- one single spawn frame. Both times the
        # numbers looked plausible. Printed once per scene, not per episode.
        if not hasattr(self, "_spawn_range_warned"):
            self._spawn_range_warned = set()
        if scene_id not in self._spawn_range_warned:
            self._spawn_range_warned.add(scene_id)
            n_fr = len(cal.positions)
            print(f"[spawn range] {scene_id}: frames [{lo},{hi}) of {n_fr} "
                  f"({hi - lo} frames, {100.0 * (hi - lo) / max(n_fr, 1):.0f}% "
                  f"of the walk)", flush=True)
            if hi - lo < 5:
                print(f"[spawn range] !!! {scene_id}: only {hi - lo} spawn "
                      f"frame(s). Every episode starts from nearly the same "
                      f"place. Set goal_frame_range (or lower spawn_min_frame) "
                      f"-- with goal_frame_range UNSET the bound is "
                      f"goal_frame({self.cfg.goal_frame}) - 5.", flush=True)
        ok = self._spawn_ok_frames(scene_id)
        if ok is not None:
            cand = [f for f in range(lo, hi) if ok[f]]
            if cand:
                return self._jitter_spawn(
                    cal.robot_pose_nav(int(cand[int(rng.integers(0, len(cand)))]),
                                       heading_from_walk=bool(getattr(self.cfg, "spawn_heading_from_walk", False))), rng)
            print(f"[spawn_label_classes] WARNING: no valid spawn frames in "
                  f"[{lo},{hi}) for {scene_id}; falling back to unfiltered")
        return self._jitter_spawn(
            cal.robot_pose_nav(int(rng.integers(lo, hi)),
                               heading_from_walk=bool(getattr(self.cfg, "spawn_heading_from_walk", False))), rng)

    _last_spawn_base_yaw: "float | None" = None

    def last_spawn_base_yaw(self) -> "float | None":
        """Recorded (un-jittered) heading of the most recent spawn, or None
        before the first spawn. The goal cone is centred on this."""
        return self._last_spawn_base_yaw

    def _jitter_spawn(self, pose: np.ndarray, rng) -> np.ndarray:
        """Anti-memorization spawn jitter (her spec): rotate heading by
        U(-yaw,+yaw) and slide laterally by U(-lat,+lat). Identity when both
        knobs are 0 (every run before 2026-08-31)."""
        # The RECORDED heading at this frame, before any jitter. The goal cone
        # is centred on THIS, not on the jittered pose: the cone should follow
        # the walk that was actually recorded, so the same spawn frame always
        # gets the same cone and the jitter only moves the robot within it.
        self._last_spawn_base_yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
        jy = float(getattr(self.cfg, "spawn_yaw_jitter_deg", 0.0))
        jl = float(getattr(self.cfg, "spawn_lat_jitter_m", 0.0))
        if jy <= 0.0 and jl <= 0.0:
            return pose
        pose = pose.copy()
        if jy > 0.0:
            a = float(rng.uniform(-1.0, 1.0)) * float(np.deg2rad(jy))
            c, s = np.cos(a), np.sin(a)
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
                          dtype=pose.dtype)
            pose[:3, :3] = Rz @ pose[:3, :3]
        if jl > 0.0:
            fwd = pose[:3, 0]
            lat = np.array([-fwd[1], fwd[0], 0.0], dtype=pose.dtype)
            n = float(np.linalg.norm(lat))
            if n > 1e-6:
                pose[:3, 3] += (float(rng.uniform(-1.0, 1.0)) * jl / n) * lat
        return pose

    _spawn_ok_cache: "dict | None" = None

    def _spawn_ok_frames(self, scene_id: str):
        """Per-frame spawn validity from the scene's label npz: the ground
        patch under the camera (bottom-center of the frame) must be one of
        cfg.spawn_label_classes. Computed once per scene. None = filter off."""
        if self.cfg.spawn_label_classes is None:
            return None
        if self._spawn_ok_cache is None:
            self._spawn_ok_cache = {}
        if scene_id in self._spawn_ok_cache:
            return self._spawn_ok_cache[scene_id]
        labels_path = self.cfg.scene_labels_paths.get(scene_id)
        if labels_path is None:
            self._spawn_ok_cache[scene_id] = None
            return None
        labels = np.load(labels_path)["labels"]          # [T, H, W]
        H, W = labels.shape[-2:]
        patch = labels[:, int(H * 0.8):, int(W * 0.35):int(W * 0.65)]
        allowed = set(int(c) for c in self.cfg.spawn_label_classes)
        ok = np.zeros(len(labels), dtype=bool)
        for i in range(len(labels)):
            vals, counts = np.unique(patch[i], return_counts=True)
            ok[i] = int(vals[np.argmax(counts)]) in allowed
        n = int(ok.sum())
        print(f"[spawn_label_classes] {scene_id}: {n}/{len(ok)} frames "
              f"spawnable on classes {sorted(allowed)}")
        self._spawn_ok_cache[scene_id] = ok
        return ok

    def goal_position(self, scene_id: str) -> np.ndarray:
        if self.cfg.goal_xy_override is not None:
            gx, gy = self.cfg.goal_xy_override
            return np.array([gx, gy, 0.0], dtype=np.float32)
        cal = self._calib[scene_id]
        frame = min(self.cfg.goal_frame, len(cal.positions) - 1)
        goal = cal.positions[frame].copy()
        goal[2] = 0.0
        return goal.astype(np.float32)

    def sample_goal_position(self, scene_id: str, rng, spawn_xy,
                             min_sep_m: "float | None" = None,
                             cone_yaw: "float | None" = None) -> np.ndarray:
        if min_sep_m is None:
            min_sep_m = self.cfg.goal_min_sep_m
        """Per-episode goal (rung 6). With goal_frame_range set, draw a frame
        uniformly, rejecting draws closer than min_sep_m to the spawn (those
        episodes are pre-won and teach nothing). Range unset -> fixed goal."""
        if self.cfg.goal_dir_360:
            lo_d, hi_d = self.cfg.goal_dist_range or (5.0, 10.0)
            d = float(rng.uniform(lo_d, hi_d))
            cone = float(self.cfg.goal_cone_deg)
            if cone >= 360.0:
                th = float(rng.uniform(0.0, 2.0 * np.pi))
            else:
                cal = self._calib[scene_id]
                pos = np.asarray(cal.positions)[:, :2]
                i = int(np.argmin(np.linalg.norm(
                    pos - np.asarray(spawn_xy), axis=1)))
                if cone_yaw is not None:
                    # The RECORDED heading at the spawn frame (see
                    # last_spawn_base_yaw). NOT the jittered pose: the cone
                    # belongs to the recorded walk, and jitter should move the
                    # robot inside a fixed cone rather than drag the cone with
                    # it.
                    #
                    # The bug this replaces was never "tangent vs heading", it
                    # was WHICH FRAME: the heading came from the spawn frame f
                    # while the cone came from the frame nearest the laterally
                    # JITTERED spawn, which can be f+-1 -- and where the walk
                    # turns, adjacent frames disagree by up to 180 deg
                    # (measured: 19.6% of gtown2c1_w210 goals landed BEHIND a
                    # forward-only robot, which can then only time out).
                    # Smoothing the tangent does not fix that -- at a genuine
                    # reversal a +-3 frame span flips just as hard. Taking both
                    # from the SAME frame does.
                    base = float(cone_yaw)
                else:
                    k = 3
                    a = pos[max(i - k, 0)]
                    b = pos[min(i + k, len(pos) - 1)]
                    fwd = b - a
                    if float(np.hypot(*fwd)) < 1e-6:
                        fwd = pos[min(i + 1, len(pos) - 1)] - pos[max(i - 1, 0)]
                    base = float(np.arctan2(fwd[1], fwd[0]))
                half = float(np.deg2rad(cone)) / 2.0
                th = base + float(rng.uniform(-half, half))
            return np.array([spawn_xy[0] + d * np.cos(th),
                             spawn_xy[1] + d * np.sin(th), 0.0],
                            dtype=np.float32)
        if self.cfg.goal_xy_override is not None or self.cfg.goal_frame_range is None:
            return self.goal_position(scene_id)
        cal = self._calib[scene_id]
        lo, hi = self.cfg.goal_frame_range
        hi = min(hi, len(cal.positions) - 1)
        if self.cfg.goal_dist_m is not None:
            # fixed-distance mode: frame whose straight-line distance from the
            # spawn best matches goal_dist_m (small jitter keeps episodes varied).
            # 2026-09-17 (Joana): path goals get the same RANGE curriculum the
            # 360 branch had (2-4 m, then 2.5-4.5, 3-5 ... as wins come in):
            # set_goal_dist keeps cfg.goal_dist_range = (near, far) and, with
            # goal_dist_window_m set, the target distance is drawn uniformly in
            # it instead of sitting at one value per level.
            pos = np.asarray(cal.positions[lo:hi + 1])
            d = np.linalg.norm(pos[:, :2] - np.asarray(spawn_xy), axis=1)
            target = float(self.cfg.goal_dist_m)
            rng_lo_hi = getattr(self.cfg, "goal_dist_range", None)
            if getattr(self.cfg, "goal_dist_window_m", None) and rng_lo_hi:
                target = float(rng.uniform(float(rng_lo_hi[0]), float(rng_lo_hi[1])))
            # 2026-09-18: the frame at distance `target` exists on BOTH sides of
            # the spawn (the walk passed through it), and argmin took whichever
            # came first -- 50.8% of the goals of runs 490807-810 were BEHIND a
            # forward-only robot (startup probe). Keep only frames in front of
            # the spawn heading (cone_yaw = the heading the robot spawns with);
            # fall back to all frames when nothing ahead is within 1 m of target.
            cost = np.abs(d - target)
            # corner goals: restrict to frames beyond a bend (see cfg.goal_turn_deg)
            _turn_deg = float(getattr(self.cfg, "goal_turn_deg", 0.0) or 0.0)
            _turn_mix = float(getattr(self.cfg, "goal_turn_mix", 0.0) or 0.0)
            # the flag is set per EPISODE by sample_start_pose and stays on for every goal redraw of
            # that episode (goal-support and goal-case retries), so a redraw cannot silently become plain
            _corner_draw = bool(getattr(self, "_corner_episode", False)) if _turn_deg > 0.0 and _turn_mix > 0.0 else False
            self._goal_turn_tries = int(getattr(self, "_goal_turn_tries", 0)) + int(_corner_draw)
            if _corner_draw:
                _sp = lo + int(np.argmin(d))                       # recorded frame nearest the spawn
                _d0 = cal.walk_direction(_sp)
                if _d0 is not None:
                    _bend = np.full(len(pos), np.inf)
                    for _k in range(len(pos)):
                        _dk = cal.walk_direction(lo + _k)
                        if _dk is None:
                            continue
                        _c = float(np.clip(np.dot(_d0[:2], _dk[:2]), -1.0, 1.0))
                        _bend[_k] = float(np.degrees(np.arccos(_c)))
                    _band = (d >= float(rng_lo_hi[0])) & (d <= float(rng_lo_hi[1])) if rng_lo_hi else np.ones(len(pos), bool)
                    _cand = (_bend >= _turn_deg) & (_bend <= 150.0) & _band
                    # at least goal_turn_beyond_m of WALK past the first bend after the spawn, so the
                    # straight spawn->goal line has to cut through the inside of the corner
                    _beyond_m = float(getattr(self.cfg, "goal_turn_beyond_m", 0.0) or 0.0)
                    _after = np.arange(len(pos)) > (_sp - lo)
                    _kb = np.flatnonzero(_after & (_bend >= _turn_deg))
                    if len(_kb) and _beyond_m > 0.0:
                        _arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1))])
                        _cand &= _after & ((_arc - _arc[int(_kb[0])]) >= _beyond_m)
                    elif not len(_kb):
                        _cand[:] = False
                    if cone_yaw is not None:
                        _fwd0 = np.array([np.cos(float(cone_yaw)), np.sin(float(cone_yaw))])
                        _cand &= ((pos[:, :2] - np.asarray(spawn_xy)) @ _fwd0) > 0.0
                    if bool(np.any(_cand)):
                        cost = np.where(_cand, cost, np.inf)
                        self._goal_turn_hits = int(getattr(self, "_goal_turn_hits", 0)) + 1
                        _no_jitter = True                 # the +-2 frame jitter could pull the goal back to the bend
                if self._goal_turn_tries % 100 == 0:
                    print(f"[goals] corner draws {int(getattr(self, '_goal_turn_hits', 0))}/{self._goal_turn_tries} "
                          f"found a frame beyond a {_turn_deg:.0f} deg bend in the band", flush=True)
            if cone_yaw is not None:
                fwd = np.array([np.cos(float(cone_yaw)), np.sin(float(cone_yaw))])
                ahead = ((pos[:, :2] - np.asarray(spawn_xy)) @ fwd) > 0.0
                # 2026-09-18 evening: the first version only kept frames ahead
                # when one lay within 1 m of the target, else fell back to ALL
                # frames -- near the end of the walk that fallback put 24% of
                # goals behind the robot (run 491267's probe). Now: whenever any
                # frame ahead is beyond the minimum separation, the goal is the
                # ahead frame closest to the target, even if that is shorter
                # than asked; only a spawn with nothing ahead at all falls back.
                _ok = ahead & (d >= float(min_sep_m or 0.0)) & np.isfinite(cost)
                if bool(np.any(_ok)):
                    cost = np.where(_ok, cost, np.inf)
                elif bool(np.any(ahead & (d >= float(min_sep_m or 0.0)))):
                    # corner restriction left nothing ahead: drop it, keep the ahead rule
                    _ok = ahead & (d >= float(min_sep_m or 0.0))
                    cost = np.where(_ok, np.abs(d - target), np.inf)
            frame = lo + int(np.argmin(cost))
            if not locals().get("_no_jitter", False):
                frame = int(np.clip(frame + rng.integers(-2, 3), lo, hi))
            goal = cal.positions[frame].copy()
            goal[2] = 0.0
            return goal.astype(np.float32)
        # 2026-09-19: the plain frame-range draw (evals, no curriculum) now also
        # keeps goals IN FRONT of the spawn heading when one is given; the eval
        # of 09-19 drew half its goals behind a forward-only robot through here.
        _fwd = (np.array([np.cos(float(cone_yaw)), np.sin(float(cone_yaw))])
                if cone_yaw is not None else None)
        goal = None
        for _try in range(60):
            frame = int(rng.integers(lo, hi + 1))
            goal = cal.positions[frame].copy()
            goal[2] = 0.0
            d_vec = goal[:2] - np.asarray(spawn_xy)
            if np.linalg.norm(d_vec) < min_sep_m:
                continue
            if _fwd is not None and _try < 50 and float(d_vec @ _fwd) <= 0.0:
                continue
            break
        return goal.astype(np.float32)

    # ---------- label attachment (SAM3 -> Gaussians) ----------

    def _intrinsics_prior_for(self, scene_id: str):
        """3x3 K the extractor gave the reconstructor for this scene, from the
        poses npz key `intrinsics_prior` (zeros = none). None if absent."""
        poses_path = self.cfg.scene_poses_paths.get(scene_id)
        if not poses_path:
            return None
        try:
            d = np.load(poses_path)
        except (OSError, ValueError):
            return None
        if "intrinsics_prior" not in d:
            return None
        K = np.asarray(d["intrinsics_prior"], dtype=np.float32)
        if K.shape != (3, 3) or float(K[1, 1]) <= 0:
            return None
        if (float(self.cfg.W), float(self.cfg.H)) != (2 * float(K[0, 2]), 2 * float(K[1, 2])) and \
           abs(2 * float(K[0, 2]) - float(self.cfg.W)) > 4:
            # prior was recorded at another render size: rescale (K scales with pixels)
            sx, sy = float(self.cfg.W) / (2 * float(K[0, 2])), float(self.cfg.H) / (2 * float(K[1, 2]))
            K = K.copy(); K[0, :] *= sx; K[1, :] *= sy
        return K

    def _reconstruct_scene(self, video_path: str) -> dict:
        """Same as the parent, plus: attach the scene's SAM3 labels to the views
        BEFORE reconstruction so the Gaussians carry class ids and the labels
        feature can be rasterized for the reward."""
        import torch

        # Parent builds views internally; easiest robust hook is to temporarily
        # wrap load_video is invasive — instead reimplement the small view-build
        # with labels, then call the parent's heavy path via monkey-free copy.
        # To keep this maintainable we call the parent and then re-reconstruct
        # ONLY if labels are configured (labels change the gaussians).
        scene_id = self._current_loading_scene_id
        labels_path = self.cfg.scene_labels_paths.get(scene_id)
        if labels_path is None:
            return super()._reconstruct_scene(video_path)

        from torchvision.transforms import functional as F
        from diffsynth.utils.auxiliary import load_video

        cfg = self.cfg
        reconstructor = self._reconstructor
        device = next(reconstructor.parameters()).device
        dtype = next(reconstructor.parameters()).dtype

        images = load_video(video_path, cfg.num_frames,
                            resolution=(cfg.W, cfg.H), resize_mode="center_crop",
                            static_scene=False)
        labels = np.load(labels_path)["labels"]
        # Label npz files are stored at the labeler's resolution (336x560);
        # when the backend runs at another (e.g. the 112-multiple speed rungs)
        # resize nearest-neighbor so labels stay per-pixel aligned with views.
        if labels.shape[-2:] != (cfg.H, cfg.W):
            lt = torch.as_tensor(np.ascontiguousarray(labels))[:, None].float()
            labels = torch.nn.functional.interpolate(
                lt, size=(cfg.H, cfg.W), mode="nearest"
            )[:, 0].to(torch.int64).numpy()
        n = min(len(images), len(labels))
        views = {
            "img": torch.stack([F.to_tensor(im)[None] for im in images[:n]], dim=1).to(device),
            "is_target": torch.zeros((1, n), dtype=torch.bool, device=device),
            "is_static": (torch.ones if bool(getattr(cfg, "static_scene", False)) else torch.zeros)((1, n), dtype=torch.bool, device=device),
            "timestamp": torch.arange(0, n, dtype=torch.int64, device=device).unsqueeze(0),
            "labels": torch.as_tensor(labels[:n], dtype=torch.long, device=device).unsqueeze(0),
        }
        # PANO SIDE-VIEWS (2026-08-31, the true-360 track): if virtual pinhole
        # side views carved from a 360 pano exist beside the clip
        # (<stem>_pano_yawNNN.mp4, made by prepare_rosbag_clips --pano_topic)
        # AND have v14 labels (<stem>_pano_yawNNN.npz in the labels dir),
        # append them to the reconstruction diet at the SAME timestamps —
        # real geometry at the flanks, so off-heading rendering stops
        # hallucinating. Back view (yaw180) excluded by convention: the
        # operator-followers live there. Inert when the files don't exist.
        from pathlib import Path as _P
        _vp, _lp = _P(video_path), _P(labels_path)
        _pano_on = bool(getattr(cfg, "use_pano_views", False))
        # Stride: full 81+81+81 = 243 views OOMs WorldMirror's gs_head
        # (458356 maiden flight, 2026-08-31). Side views carry flank SUPPORT
        # not detail — every 3rd frame (81+27+27=135) keeps the coverage at a
        # memory cost the reconstructor survives.
        _stride = int(getattr(cfg, "pano_view_stride", 3))
        # Timestamps must be NON-DECREASING across the whole concatenated view
        # list. is_static=True marks which gaussians are dynamic, but it does
        # NOT stop the dynamic builder's forward-pair lookup from reading the
        # NEXT INDEX in the list — so a side view restarting at 0 right after
        # the main sequence's 0..80 trips
        #   rasterization.py:53  assert forward_timestamp >= timestamp
        # (458625, and again 460610). Continue the counter instead of
        # restarting it: yaw090 -> 81..107, yaw270 -> 108..134. The values are
        # bookkeeping only here (use_motion=False); all that matters is that
        # they never go backwards.
        _ts_base = int(n)
        for _yaw in (90, 270) if _pano_on else ():
            side_mp4 = _vp.with_name(f"{_vp.stem}_pano_yaw{_yaw:03d}.mp4")
            side_lab = _lp.with_name(f"{_lp.stem}_pano_yaw{_yaw:03d}.npz")
            if not (side_mp4.exists() and side_lab.exists()):
                continue
            simgs = load_video(str(side_mp4), cfg.num_frames,
                               resolution=(cfg.W, cfg.H),
                               resize_mode="center_crop", static_scene=False)
            slab = np.load(side_lab)["labels"]
            if slab.shape[-2:] != (cfg.H, cfg.W):
                lt = torch.as_tensor(np.ascontiguousarray(slab))[:, None].float()
                slab = torch.nn.functional.interpolate(
                    lt, size=(cfg.H, cfg.W), mode="nearest"
                )[:, 0].to(torch.int64).numpy()
            m = min(len(simgs), len(slab), n)
            keep = list(range(0, m, _stride))
            ts = torch.arange(_ts_base, _ts_base + len(keep),
                              dtype=torch.int64, device=device)
            _ts_base += len(keep)
            views["img"] = torch.cat(
                [views["img"], torch.stack(
                    [F.to_tensor(simgs[j])[None] for j in keep],
                    dim=1).to(device)], dim=1)
            # is_static=True: side views carry static scene content, and the
            # dynamic-gaussian builder asserts non-decreasing timestamps
            # across views — appending a second 0..78 sequence after main's
            # 0..80 violates it (458625). Static views skip that machinery.
            for k2, fill in (("is_target", False), ("is_static", True)):
                views[k2] = torch.cat(
                    [views[k2], torch.full((1, len(keep)), fill,
                                           dtype=torch.bool,
                                           device=device)], dim=1)
            views["timestamp"] = torch.cat(
                [views["timestamp"], ts.unsqueeze(0)], dim=1)
            views["labels"] = torch.cat(
                [views["labels"], torch.as_tensor(
                    slab[keep], dtype=torch.long,
                    device=device).unsqueeze(0)], dim=1)
            print(f"[pano] {_vp.stem}: appended side view yaw{_yaw:03d} "
                  f"({len(keep)}/{m} frames, stride {_stride})", flush=True)
        # STATIC MOVERS (2026-09-07): with static_scene, Gaussians labelled with
        # these classes (12 person, 13 vehicle) stay per-frame instead of being
        # fused into the constant set, so a pedestrian is drawn once, at their
        # own frame, not as a trail over every view. Must match the label
        # head's training (v31/v32 = 12,13; v26/v30 = none).
        _mv = tuple(int(v) for v in str(getattr(cfg, "static_movers", "") or "").split(",") if v.strip())
        _rast = reconstructor.gs_renderer   # owns separate_splats / _classify_gaussians; .rasterizer only draws
        if tuple(getattr(_rast, "dynamic_label_ids", ())) != _mv:
            _rast.dynamic_label_ids = _mv
        if _mv:
            print(f"[RealWorldBackend] static movers: classes {_mv} stay per-frame", flush=True)
        # INTRINSICS PRIOR (2026-09-16): the poses npz records the camera
        # intrinsics the extractor gave the reconstructor (extract_poses
        # --intrinsics_prior). The runtime reconstruction must use the same
        # prior, or the Gaussians rendered here come from a different focal
        # than the poses were fitted with (packard1_06: 548 here vs 320 in the
        # poses -> box placed at the wrong depth, blind-zone test failed).
        # Flags are read by the transformer as [pose, depth, rays].
        cond_flags = [0, 0, 0]
        _kp = self._intrinsics_prior_for(scene_id)
        if _kp is not None:
            if views["img"].shape[1] == n:
                views["camera_intrs"] = torch.as_tensor(_kp, dtype=torch.float32, device=device)[None, None].repeat(1, n, 1, 1)
                cond_flags = [0, 0, 1]
                print(f"[RealWorldBackend] intrinsics prior for {scene_id}: fx {_kp[0,0]:.1f} fy {_kp[1,1]:.1f} "
                      f"cx {_kp[0,2]:.1f} cy {_kp[1,2]:.1f} (from its poses npz)", flush=True)
            else:
                print(f"[RealWorldBackend] intrinsics prior for {scene_id} SKIPPED: extra (pano) views present", flush=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
            predictions = reconstructor(views, cond_flags=cond_flags, is_inference=True, use_motion=False)
        cache = {
            "gaussians": predictions["splats"],
            "K": predictions["rendered_intrinsics"][0],
            "cam2world": predictions["rendered_extrinsics"][0],
            "timestamps": predictions["rendered_timestamps"][0],
            "views": views,
        }
        del predictions
        # MEMORY DISCIPLINE (parity with the parent class, lost in this override
        # and cause of the probe OOM): in diffusion mode the scene — including
        # the hefty one-hot label tensors — must live on CPU so the ~30GB Wan
        # pipeline can load; renders move it back per call.
        if self.cfg.render_mode == "rasterizer_plus_diffusion":
            from .real_backend import _move_tree_to
            import gc
            cache = _move_tree_to(cache, "cpu")
            gc.collect()
        torch.cuda.empty_cache()
        return cache

    _current_loading_scene_id: Optional[str] = None

    # ---------- rendering in the nav frame ----------

    def _pose_nav_to_recon(self, pose_nav_robot: np.ndarray):
        """(pose_recon, t_idx) for a nav-frame robot pose — the calibration
        math shared by render() and the batched live backend."""
        cal = self._calib[self._current_scene_id]

        # robot(nav) -> camera(nav): lift by mount height, robot->camera axes.
        c2w_nav = pose_nav_robot.astype(np.float64).copy()
        c2w_nav[:3, 3] += np.array([0.0, 0.0, cal.camera_height_m])
        # Columns = camera local axes expressed in ROBOT axes (robot: x fwd,
        # y LEFT, z up; camera: x right, y down, z fwd):
        #   cam_x (right) = -robot_y -> col0 (0,-1,0)
        #   cam_y (down)  = -robot_z -> col1 (0,0,-1)
        #   cam_z (fwd)   =  robot_x -> col2 (1,0,0)
        R_cam_local = np.array([
            [0.0,  0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ])
        c2w_nav[:3, :3] = c2w_nav[:3, :3] @ R_cam_local

        # nav camera pose -> recon camera pose.
        pose_recon = cal.nav_cam_to_recon_cam(c2w_nav)

        # TIME MATTERS (debugged 2026-07-21 via panning-then-black replay): the
        # scene is reconstructed as DYNAMIC — Gaussians are time-associated, and
        # rendering everything at timestamp 0 culls content that belongs to later
        # moments (works near frame 0's position, black further along). Render at
        # the timestamp of the NEAREST source-trajectory point instead: scene
        # content is densest at the time the camera actually stood nearby.
        t_idx = int(np.argmin(np.linalg.norm(
            cal.positions[:, :2] - pose_nav_robot[:2, 3], axis=1)))
        return pose_recon, t_idx

    def render(self, pose_nav_robot: np.ndarray):
        import torch
        from diffsynth.utils.auxiliary import homo_matrix_inverse

        scene = self._cache.get(self._current_scene_id)
        if scene is None:
            raise RuntimeError("call load_scene() first")
        cal = self._calib[self._current_scene_id]
        pose_recon, t_idx = self._pose_nav_to_recon(pose_nav_robot)

        if self.cfg.render_mode == "rasterizer_only":
            # Single-frame rasterization (the parent broadcasts to all 81 frames
            # for the diffusion path — 81x wasted work per RL step here).
            rgb, K, w2c_recon = self._rasterize_single(scene, pose_recon, t_idx)
        else:
            rgb, K, w2c_recon = self._rasterize_and_diffuse(scene, pose_recon.astype(np.float32))

        # Label rasterization at the SAME pose + time (reward source; never generated RGB).
        self._last_semantic_image = self._rasterize_labels(scene, pose_recon, t_idx)

        # Return a w2c usable on NAV-frame (metric) points.
        w2c_nav = w2c_recon.astype(np.float64) @ cal.nav_world_to_recon_homogeneous()
        return rgb, K, w2c_nav.astype(np.float32)

    def _single_frame_inputs(self, scene: dict, pose_recon: np.ndarray, t_idx: int):
        import torch
        from diffsynth.utils.auxiliary import homo_matrix_inverse
        device = next(self._reconstructor.parameters()).device
        c2w = torch.from_numpy(pose_recon.astype(np.float32)).to(
            device=device, dtype=scene["cam2world"].dtype).unsqueeze(0)
        w2c = homo_matrix_inverse(c2w)
        t_idx = int(np.clip(t_idx, 0, len(scene["timestamps"]) - 1))
        return w2c, scene["K"][0:1], scene["timestamps"][t_idx:t_idx + 1]

    def _render_gaussians(self, scene: dict, t_idx: int):
        """The Gaussian groups a render at query time t_idx may use: the whole
        scene, or the fusion window around t_idx when cfg.render_window > 0."""
        w = int(getattr(self.cfg, "render_window", 0) or 0)
        if w <= 0:
            return scene["gaussians"]
        from .window import window_gaussians
        return [window_gaussians(scene["gaussians"][0], int(t_idx), w)]

    def _window_coverage(self, scene: dict, w2c, K1, ts1, t_idx: int):
        """Coverage from the coverage window (None when the knob is off)."""
        w = int(getattr(self.cfg, "coverage_window", 0) or 0)
        if w <= 0:
            return None
        from .window import windowed_coverage
        return windowed_coverage(self._reconstructor.gs_renderer.rasterizer,
                                 scene["gaussians"][0], w2c, K1, ts1, int(t_idx), w,
                                 self.W, self.H)

    def _rasterize_single(self, scene: dict, pose_recon: np.ndarray, t_idx: int = 0):
        import torch
        w2c, K1, ts1 = self._single_frame_inputs(scene, pose_recon, t_idx)
        rgb, _, _ = self._reconstructor.gs_renderer.rasterizer.forward(
            self._render_gaussians(scene, t_idx), render_viewmats=[w2c], render_Ks=[K1],
            render_timestamps=[ts1], sh_degree=0, width=self.W, height=self.H,
        )
        rgb_np = (rgb[0, 0].detach().clamp(0, 1).float().cpu().numpy() * 255).astype(np.uint8)
        return rgb_np, K1[0].detach().cpu().float().numpy(), w2c[0].detach().cpu().float().numpy()

    def _rasterize_labels(self, scene: dict, pose_recon: np.ndarray, t_idx: int = 0) -> np.ndarray:
        import torch
        w2c, K1, ts1 = self._single_frame_inputs(scene, pose_recon, t_idx)
        sem_probs, _, _ = self._reconstructor.gs_renderer.rasterizer.forward(
            self._render_gaussians(scene, t_idx), render_viewmats=[w2c], render_Ks=[K1],
            render_timestamps=[ts1], sh_degree=0, width=self.W, height=self.H,
            feature="labels",
        )
        return sem_probs[0, 0].argmax(dim=-1).to(torch.int32).cpu().numpy()


class GaussianLabelBackend:
    """SemanticBackend whose labels come from the 3D Gaussians, not from RGB.

    Real observed geometry projected at the current pose. Unseen regions ->
    void -> treated as collision-worthy by the traversability table, which
    keeps the policy inside the reconstructed volume.
    """
    def __init__(self, world_backend: CalibratedRealWorldBackend):
        self._world = world_backend

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        if self._world._last_semantic_image is None:
            raise RuntimeError("GaussianLabelBackend.segment called before world.render()")
        return self._world._last_semantic_image
