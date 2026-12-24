"""Pure-function tests for scripts/offline/make_offline_dataset.py (numpy only, no data, no env).

    python tests/test_offline_dataset.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "offline"))
import make_offline_dataset as M  # noqa: E402

STEP, YAW = 0.25, 0.3


def test_resample_spacing():
    xy = np.array([[0, 0], [1.0, 0], [1.0, 2.0], [1.0, 2.0], [3.0, 2.0]])   # L-walk with a duplicate frame
    pts, s, src = M.resample_polyline(xy, STEP)
    assert np.allclose(s, np.arange(len(s)) * STEP)
    assert len(pts) == int(5.0 / STEP) + 1
    assert np.allclose(pts[4], [1.0, 0.0]) and np.allclose(pts[12], [1.0, 2.0])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    straight = np.r_[True, np.abs(np.diff(seg)) < 1e-9]                     # chords across a corner are shorter
    assert np.all(seg <= STEP + 1e-9) and straight.mean() > 0.8
    assert src[0] == 0 and abs(src[-1] - 4.0) < 1e-9


def test_derive_actions_reintegrates_smooth_arc():
    th = np.linspace(0, math.pi / 2, 60)                                     # radius-5 quarter circle (~7.9 m)
    xy = np.stack([5 * np.sin(th), 5 * (1 - np.cos(th))], 1)
    pts, _, _ = M.resample_polyline(xy, STEP)
    yaw0 = math.atan2(pts[1, 1] - pts[0, 1], pts[1, 0] - pts[0, 0])
    thr, ya, raw, poses = M.derive_actions(pts, yaw0, STEP, YAW)
    assert np.all(np.abs(raw) <= 1.0)
    assert np.abs(poses[:, :2] - pts).max() < 1e-9
    assert np.all(thr > 0.999) and np.all(thr <= 1.0)          # chords across input vertices are a hair short of 0.25


def test_derive_actions_saturates_on_sharp_corner():
    xy = np.array([[0, 0], [2.0, 0], [2.0, 2.0]])                            # 90 deg corner in one step
    pts, _, _ = M.resample_polyline(xy, STEP)
    _, ya, raw, poses = M.derive_actions(pts, 0.0, STEP, YAW)
    assert (np.abs(raw) > 1).sum() >= 1 and np.all(np.abs(ya) <= 1)
    assert np.abs(poses[:, :2] - pts).max() > 0.01                           # open loop drifts after saturation


def test_track_action_matches_open_loop_and_recovers():
    th = np.linspace(0, math.pi / 3, 40)
    xy = np.stack([4 * np.sin(th), 4 * (1 - np.cos(th))], 1)
    pts, _, _ = M.resample_polyline(xy, STEP)
    yaw0 = math.atan2(pts[1, 1] - pts[0, 1], pts[1, 0] - pts[0, 0])
    thr, ya, _, _ = M.derive_actions(pts, yaw0, STEP, YAW)
    x, y, yaw = pts[0, 0], pts[0, 1], yaw0
    for k in range(len(pts) - 1):
        t, a = M.track_action(x, y, yaw, pts[k + 1], STEP, YAW)
        assert abs(t - thr[k]) < 1e-9 and abs(a - ya[k]) < 1e-9
        x, y, yaw = M.advance(x, y, yaw, t * STEP, a * YAW)
    # closed loop after a saturating corner comes back onto the walk
    pts, _, _ = M.resample_polyline(np.array([[0, 0], [2.0, 0], [2.0, 3.0]]), STEP)
    acts, poses, ptrs = M.follow_walk(0.0, 0.0, 0.0, pts, 0, 30, STEP, YAW)
    xy = np.array(poses)[:, :2]
    off = [np.min(np.linalg.norm(pts - q, axis=1)) for q in xy]
    assert max(off) < 0.6 and abs(xy[-1, 0] - 2.0) < 0.01 and off[-1] <= STEP / 2 + 1e-9   # back on the walk line
    assert ptrs[-1] == len(pts) - 1 and acts[-1] == (0.0, 0.0)                # reaches the end, then stands
    assert all(b >= a for a, b in zip(ptrs, ptrs[1:]))


def test_follow_walk_equals_open_loop_when_unsaturated():
    th = np.linspace(0, math.pi / 3, 40)
    xy = np.stack([4 * np.sin(th), 4 * (1 - np.cos(th))], 1)
    pts, _, _ = M.resample_polyline(xy, STEP)
    yaw0 = math.atan2(pts[1, 1] - pts[0, 1], pts[1, 0] - pts[0, 0])
    thr, ya, _, poses = M.derive_actions(pts, yaw0, STEP, YAW)
    acts, sim, ptrs = M.follow_walk(pts[0, 0], pts[0, 1], yaw0, pts, 0, 8, STEP, YAW)
    assert np.allclose(np.array(acts), np.stack([thr[:8], ya[:8]], 1), atol=1e-9)
    assert ptrs == list(range(1, 9))


def test_advance_matches_env_kinematics():
    # SceneEnv._advance_pose: R_yaw @ R, then pos += v * R[:, 0]
    x, y, yaw = 1.0, 2.0, 0.4
    P = np.eye(3); c, s = math.cos(yaw), math.sin(yaw); P[:2, :2] = [[c, -s], [s, c]]
    w = 0.3 * -0.7; Rw = np.eye(3); Rw[:2, :2] = [[math.cos(w), -math.sin(w)], [math.sin(w), math.cos(w)]]
    P2 = Rw @ P; pos = np.array([x, y, 0.0]) + 0.25 * 0.6 * P2[:, 0]
    nx, ny, nyaw = M.advance(x, y, yaw, 0.25 * 0.6, w)
    assert abs(nx - pos[0]) < 1e-12 and abs(ny - pos[1]) < 1e-12
    assert abs(M.wrap_angle(nyaw - math.atan2(P2[1, 0], P2[0, 0]))) < 1e-12


def test_nearest_frame_prefers_matching_heading_on_a_return_pass():
    fxy = np.array([[0, 0], [1, 0], [2, 0], [2, 0.1], [1, 0.1], [0, 0.1]], float)   # out and back
    fyaw = np.array([0, 0, 0, math.pi, math.pi, math.pi])
    j, d, hd = M.nearest_frame([1.0, 0.06], 0.0, fxy, fyaw)
    assert j == 1 and abs(d - 0.06) < 1e-9 and hd < 1e-9
    j, _, _ = M.nearest_frame([1.0, 0.06], math.pi, fxy, fyaw)
    assert j == 4
    j, _, _ = M.nearest_frame([1.0, 0.07], 0.0, fxy, fyaw, tie_m=0.0)          # no same-direction frame within tie: plain nearest
    assert j == 4


def test_choose_goals_band_ahead_and_later():
    fxy = np.stack([np.linspace(0, 20, 81), np.zeros(81)], 1)
    fs = M.frame_arc_positions(fxy)
    g = M.choose_goals([5.0, 0.0], 0.0, 5.0, fxy, fs, 2.0, 10.0, 10, min_sep=1.5)
    d = np.abs(fxy[g, 0] - 5.0)
    assert len(g) == 10 and np.all((d >= 2) & (d <= 10)) and np.all(fxy[g, 0] > 5.0)
    assert d.max() - d.min() > 7.0                                             # spread over the band
    assert M.choose_goals([5.0, 0.0], math.pi, 5.0, fxy, fs, 2.0, 10.0, 10) == []   # nothing ahead of a reversed robot
    g2 = M.choose_goals([5.0, 0.0], 0.0, 5.0, fxy, fs, 2.0, 10.0, 10, bad_frames=set(range(81)))
    assert g2 == []


def test_stack_indices_like_scene_env():
    k, st = 3, 3
    need = (k - 1) * st + 1
    hist = [7] * need                                                          # episode start
    assert M.stack_indices(hist, k, st) == [7, 7, 7]
    for f in range(8, 16):
        hist = (hist + [f])[-need:]
    assert M.stack_indices(hist, k, st) == [9, 12, 15]


def test_center_crop_resize_shape():
    img = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype(np.uint8)
    out = M.center_crop_resize(img, 560, 336)
    assert out.shape == (336, 560, 3) and out.dtype == np.uint8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
