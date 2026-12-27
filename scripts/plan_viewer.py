#!/usr/bin/env python
"""What does the policy PLAN from here? Offline, open loop, laptop CPU (2026-12-25, Jing: "see how our policy plans").

Feeds a recorded walk (camera frames + poses) and a goal to a trained policy and draws, for every frame, the 8-move
plan it outputs (noise-free): on the camera image where it is visible, and in a top-down inset where it always is.
No world model, no semantics: the policy's input is only (stacked camera frames, goal vector).

OPEN LOOP: the recording does not follow the plan. Each frame answers "standing HERE, facing THIS way, with the goal
THERE, what would the policy do next?".

Matches training (src/env/scene_env.py):
  - frame stack: one history entry per MOVE; stack K stride S = now, S moves ago, 2S moves ago (oldest first on
    channels). The recording's frames are ~0.33 m apart, so history frames are picked by DISTANCE: back k*S*move_m
    metres along the walk (move_m = the policy's own metres per move; default from its noise-free evals).
  - goal = (dx, dy, atan2(dy, dx)) in the robot frame (x forward, y left), SceneEnv._goal_in_robot_frame.
  - plan = SceneEnv._advance_pose per move: yaw += a_w * yaw_step, then forward a_v * step_size (src/eval/panels.py).
Check drawn on every frame: the RECORDED walk ahead, projected with the same camera model (thin cyan). If it does not
lie on the path in the image, the camera model (height/intrinsics/frame) is wrong and the plan drawing is too.

    python scripts/plan_viewer.py --ckpt ~/code/outputs/ckpt_1225/ours_corner_310k.zip \
        --env_config ~/code/outputs/ckpt_1225/ours_corner_env_config.json \
        --video ~/Downloads/quad2_04.mp4 --poses ~/code/outputs/ckpt_1225/quad2_04_poses.npz --goal_frame 66 \
        --out ~/code/outputs/plan_viewer/ours_quad2_04.mp4
"""
import argparse
import json
from pathlib import Path

import sys

import cv2
import numpy as np
import torch as th
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src.policy.encoders for FEATNORM checkpoints

th.set_grad_enabled(False)


def load_frames(path):
    cap = cv2.VideoCapture(str(path)); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f[:, :, ::-1].copy())          # RGB, as the env renders
    return fr


def pose_mat(xy, yaw):
    P = np.eye(4); c, s = np.cos(yaw), np.sin(yaw)
    P[:2, :2] = [[c, -s], [s, c]]; P[0, 3], P[1, 3] = xy
    return P


def to_robot(P, pts_xy):
    """world xy (N,2) -> robot frame (N,2), x forward y left."""
    d = np.asarray(pts_xy, float) - P[:2, 3]
    return d @ P[:2, :2]                          # R^T d, row form


def project_ground(p_robot, K, cam_h):
    """robot-frame ground points (N,2) -> pixel (N,2), mask in front. Level camera at height cam_h, looking forward."""
    p = np.atleast_2d(p_robot)
    xc, yc, zc = -p[:, 1], np.full(len(p), cam_h), p[:, 0]
    front = zc > 0.05
    uv = np.stack([K[0, 0] * xc / np.maximum(zc, 1e-6) + K[0, 2], K[1, 1] * yc / np.maximum(zc, 1e-6) + K[1, 2]], 1)
    return uv, front


def integrate(P, a, step, yaw_step, forward_only=False, throttle01=False):
    x, y = P[0, 3], P[1, 3]; yaw = np.arctan2(P[1, 0], P[0, 0]); out = []
    for k in range(len(a) // 2):
        yaw += float(a[2 * k + 1]) * yaw_step
        th_ = float(a[2 * k])
        # 2026-12-27: as the env does (scene_env.py _step_single / throttle01): forward_only clamps a negative throttle
        # to 0, throttle01 maps -1..1 -> 0..1. The viewer used to draw negative throttle as driving backwards.
        th_ = (th_ + 1.0) / 2.0 if throttle01 else (max(th_, 0.0) if forward_only else th_)
        v = th_ * step
        x += v * np.cos(yaw); y += v * np.sin(yaw); out.append((x, y))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--env_config", required=True)
    ap.add_argument("--video", required=True); ap.add_argument("--poses", required=True)
    ap.add_argument("--goal_frame", type=int, default=-1, help="goal = the walk's position at this frame (-1 = last)")
    ap.add_argument("--goal_xy", type=float, nargs=2, default=None, help="goal in the SIMULATOR's frame, as configs/eval_scenes.env GOAL_XY (overrides --goal_frame)")
    ap.add_argument("--no_flip", action="store_true", help="use the poses' frame as is (WRONG for the simulator; debugging only)")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--move_m", type=float, default=None,
                    help="policy metres per move for the frame-stack spacing (default: read from --move_m_from or 0.06)")
    ap.add_argument("--label", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--inset_m", type=float, default=1.0, help="half-width of the top-down inset, metres (plans are ~0.3-0.6 m)")
    ap.add_argument("--fps", type=float, default=4.0)
    a = ap.parse_args()

    cfg = json.load(open(Path(a.env_config).expanduser()))
    K_st, S_st = int(cfg.get("obs_frame_stack", 1)), int(cfg.get("obs_frame_stride", 1))
    chunk = int(cfg.get("action_chunk", 1)); step, yaw_step = float(cfg["step_size_m"]), float(cfg["yaw_step_rad"])
    model = PPO.load(str(Path(a.ckpt).expanduser()), device="cpu",
                     custom_objects={"n_steps": 1, "n_envs": 1, "batch_size": 1})
    sp = model.observation_space
    rgb_shape = tuple(sp["rgb"].shape)
    chan_first = rgb_shape[0] == 3 * K_st
    lo, hi = model.action_space.low, model.action_space.high
    assert model.action_space.shape[0] == 2 * chunk, f"action dim {model.action_space.shape} vs chunk {chunk}"

    frames = load_frames(Path(a.video).expanduser())
    ps = np.load(Path(a.poses).expanduser())
    pos = np.asarray(ps["positions"], float)[:, :2].copy(); hd = np.asarray(ps["headings"], float)[:, :2].copy()
    if not a.no_flip:
        # 2026-12-26: the SIMULATOR's world is the poses' frame mirrored in y (eval spawns match walk frames only after
        # flipping: quad2_04 0.17-0.34 m flipped vs 1.5-2.8 m not; eval goal 13.07,+7.78 sits by the walk at y=-7.78).
        # Without the flip the policy was handed the goal on the WRONG SIDE. --goal_xy is in the simulator's frame.
        pos[:, 1] *= -1.0; hd[:, 1] *= -1.0
    yaw = np.arctan2(hd[:, 1], hd[:, 0]); K = np.asarray(ps["K"], float); cam_h = float(ps["camera_height_m"])
    n = min(len(frames), len(pos))
    H, W = frames[0].shape[:2]
    oh, ow = (rgb_shape[1], rgb_shape[2]) if chan_first else (rgb_shape[0], rgb_shape[1])
    assert (H, W) == (oh, ow), f"video {H}x{W} but policy wants {oh}x{ow}"
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos[:n], axis=0), axis=1))]
    gi = a.goal_frame if a.goal_frame >= 0 else n - 1
    goal = pos[gi]
    if a.goal_xy is not None:
        goal = np.asarray(a.goal_xy, float)
        gi = int(np.argmin(np.linalg.norm(pos[:n] - goal, axis=1)))      # run up to the walk's nearest frame
    move_m = a.move_m if a.move_m is not None else 0.06
    near_ground = cam_h * K[1, 1] / (H - K[1, 2])      # nearest ground distance that is still inside the image
    label = a.label or Path(a.ckpt).stem
    end = min(a.end if a.end is not None else gi, n)
    print(f"{label}: stack {K_st} stride {S_st} (history {S_st * move_m:.2f} m apart at {move_m} m/move), chunk {chunk}, "
          f"camera {cam_h:.2f} m high -> ground visible from {near_ground:.2f} m; goal = frame {gi}")

    out = Path(a.out).expanduser(); out.parent.mkdir(parents=True, exist_ok=True)
    vw = None; rows = []
    for i in range(a.start, end):
        # frame stack by distance travelled, oldest first
        idx = []
        for k in reversed(range(K_st)):
            target = arc[i] - k * S_st * move_m
            idx.append(int(np.argmin(np.abs(arc[: i + 1] - target))))
        rgb = np.concatenate([frames[j] for j in idx], axis=2)
        if chan_first:
            rgb = rgb.transpose(2, 0, 1)
        P = pose_mat(pos[i], yaw[i])
        g = to_robot(P, goal[None])[0]
        obs = {"rgb": rgb[None], "goal": np.array([[g[0], g[1], np.arctan2(g[1], g[0])]], np.float32)}
        act, _ = model.predict(obs, deterministic=True)
        act = np.clip(act[0], lo, hi)
        plan_w = integrate(P, act, step, yaw_step, forward_only=bool(cfg.get("forward_only", False)),
                           throttle01=bool(cfg.get("throttle01", False)))
        plan_r = to_robot(P, plan_w)
        plan_len = float(np.sum(np.linalg.norm(np.diff(np.r_[[[0, 0]], plan_r], axis=0), axis=1)))
        rows.append(dict(frame=i, goal_robot=g.round(2).tolist(), action=np.round(act, 3).tolist(),
                         plan_end_robot=plan_r[-1].round(3).tolist(), plan_len_m=round(plan_len, 3), history=idx))

        img = frames[i][:, :, ::-1].copy()                  # BGR for drawing
        # geometry check: the recorded walk ahead (cyan)
        ahead = to_robot(P, pos[i:n])
        uv, fr = project_ground(ahead, K, cam_h)
        pts = [tuple(map(int, q)) for q, f in zip(uv, fr) if f and -W < q[0] < 2 * W and -H < q[1] < 2 * H]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cv2.line(img, p0, p1, (255, 255, 0), 1, cv2.LINE_AA)
        # the plan (orange) where it is in view
        uv, fr = project_ground(np.r_[[[0.0, 0.0]], plan_r], K, cam_h)
        vis = [(tuple(map(int, q)), f and 0 <= q[1] < H and 0 <= q[0] < W) for q, f in zip(uv, fr)]
        for (p0, v0), (p1, v1) in zip(vis[:-1], vis[1:]):
            if v0 or v1:
                cv2.line(img, p0, p1, (0, 140, 255), 3, cv2.LINE_AA)
        for q, v in vis[1:]:
            if v:
                cv2.circle(img, q, 4, (0, 140, 255), -1, cv2.LINE_AA)
        if not any(v for _, v in vis[1:]):
            cv2.putText(img, f"plan below view: ends {plan_r[-1][0]:.2f} m ahead, ground visible from {near_ground:.1f} m",
                        (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 140, 255), 1, cv2.LINE_AA)
        # goal direction arrow at the top
        cx = int(W / 2 - np.tan(np.clip(np.arctan2(g[1], g[0]), -1.2, 1.2)) * K[0, 0])
        cv2.arrowedLine(img, (W // 2, 40), (int(np.clip(cx, 10, W - 10)), 40), (0, 220, 0), 2, tipLength=0.3)
        cv2.putText(img, f"{label}  frame {i}  goal {np.hypot(*g):.1f} m  plan {plan_len:.2f} m",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

        # top-down inset: robot at the bottom centre, forward = up
        S = 200; ppm = S / (2 * a.inset_m)
        ins = np.full((S, S, 3), 40, np.uint8)
        org = np.array([S / 2, S * 0.8])
        t = lambda pr: tuple(int(v) for v in (org + np.array([-pr[1], -pr[0]]) * ppm))   # robot (x fwd, y left) -> px
        ring = 0.25 if a.inset_m <= 1.5 else 1.0
        for r in range(1, int(2 * a.inset_m / ring) + 1):
            cv2.circle(ins, t((0, 0)), int(r * ring * ppm), (75, 75, 75), 1)
        walk = to_robot(P, pos[:n])
        cv2.polylines(ins, [np.array([t(w) for w in walk], np.int32)], False, (255, 255, 0), 1, cv2.LINE_AA)
        gp = t(g)
        if 0 <= gp[0] < S and 0 <= gp[1] < S:
            cv2.drawMarker(ins, gp, (0, 220, 0), cv2.MARKER_STAR, 14, 2)
        else:
            d = np.array(gp, float) - org; d = d / (np.linalg.norm(d) + 1e-9)
            cv2.arrowedLine(ins, t((0, 0)), tuple(int(v) for v in org + d * S * 0.45), (0, 220, 0), 2, tipLength=0.2)
        tri = np.array([t((0.0, 0)), t((-0.12, 0.07)), t((-0.12, -0.07))], np.int32)   # robot: nose at its position
        cv2.polylines(ins, [np.array([t((0, 0))] + [t(p) for p in plan_r], np.int32)], False, (0, 140, 255), 4, cv2.LINE_AA)
        for p in plan_r:
            cv2.circle(ins, t(p), 5, (0, 140, 255), -1, cv2.LINE_AA)
            cv2.circle(ins, t(p), 5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.fillPoly(ins, [tri], (255, 255, 255))
        cv2.putText(ins, f"top-down, rings {ring:g} m  plan {plan_len:.2f} m", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1)
        img[H - S - 4:H - 4, W - S - 4:W - 4] = ins
        if vw is None:
            vw = cv2.VideoWriter(str(out.with_suffix(".tmp.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
            cv2.imwrite(str(out.with_name(out.stem + "_first.png")), img)
        vw.write(img)
    vw.release()
    import subprocess
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(out.with_suffix(".tmp.mp4")),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    out.with_suffix(".tmp.mp4").unlink()
    json.dump(dict(label=label, ckpt=a.ckpt, goal_frame=gi, move_m=move_m, cam_h=cam_h, near_ground_m=near_ground,
                   rows=rows), open(out.with_suffix(".json"), "w"), indent=1)
    L = [r["plan_len_m"] for r in rows]
    print(f"wrote {out} ({len(rows)} frames)  plan length: mean {np.mean(L):.2f} m  max {np.max(L):.2f} m")


if __name__ == "__main__":
    main()
