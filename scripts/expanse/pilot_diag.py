#!/usr/bin/env python
"""Is the pilot policy still USING the camera? (2026-12-28, after the pilot gate.)

The gate showed the CNN's raw output size collapsing 25 -> ~1 (policy) and 10 -> ~0.5 (value) between 8k and 12k
steps, while the clip fraction climbed to 0.7. LayerNorm hides the size from the heads, so the run kept going -- but a
CNN whose units have died passes almost no image information. This checks each checkpoint on REAL campus frames:
  dead units     share of the 256 CNN outputs (and of each conv layer's channels) that are zero for EVERY frame
  raw size       mean per-frame norm of the 256 CNN outputs before the LayerNorm
  image effect   how much the planned action changes when the image changes, with the goal held fixed:
                   real vs black image  |  real vs ANOTHER scene's frames (shuffled)
  goal effect    how much it changes when the goal is mirrored left/right, image held fixed
A policy that ignores the camera has image effect ~0 and goal effect > 0.

CPU only, login node (pull checkpoints first: bash scripts/expanse/s3pull.sh ckpt <job> <steps>):
    python scripts/expanse/pilot_diag.py <ckpt.zip> [<ckpt.zip> ...] [--clips ~/wn/data/campus_clips]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch as th

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from stable_baselines3 import PPO  # noqa: E402

SCENES = "packard1_08 quad2_00 quad1_05 quad2_12 quad2_36 sequoia1_21 sequoia1_17 quad1_01 quad1_03 quad1_07 quad1_04"


def load(path):
    # n_steps/n_envs/batch_size shrunk: PPO.load builds the ROLLOUT BUFFER (128 x 16 x 9 x 336 x 560 = 3.2 GB) that a
    # diagnostic never uses, and the login node refuses that much memory (2026-12-28). The policy weights are unchanged.
    small = {"n_steps": 2, "n_envs": 1, "batch_size": 2}
    try:
        return PPO.load(path, device="cpu", custom_objects=small)
    except Exception:
        co = dict(small, **{"lr_schedule": (lambda _: 0.0), "clip_range": (lambda _: 0.2), "_last_obs": None,
                            "_last_episode_starts": None, "ep_info_buffer": None, "ep_success_buffer": None})
        return PPO.load(path, device="cpu", custom_objects=co)


def frames_from_clips(clips, H, W, k, stride, per_scene, rng):
    import cv2
    out = []
    for s in SCENES.split():
        p = Path(clips).expanduser() / f"{s}.mp4"
        if not p.exists():
            continue
        cap = cv2.VideoCapture(str(p)); fr = []
        while True:
            ok, x = cap.read()
            if not ok:
                break
            fr.append(cv2.resize(x[:, :, ::-1], (W, H), interpolation=cv2.INTER_AREA))   # RGB, policy size
        if len(fr) < (k - 1) * stride + 1:
            continue
        for t in rng.integers((k - 1) * stride, len(fr), per_scene):
            out.append(np.concatenate([fr[t - i * stride] for i in range(k - 1, -1, -1)], axis=2))  # oldest..newest
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--clips", default="~/wn/data/campus_clips")
    ap.add_argument("--per_scene", type=int, default=12)
    ap.add_argument("--stride_frames", type=int, default=3, help="recording frames between stacked views (~0.25 m/frame)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for path in a.ckpts:
        m = load(path); p = m.policy; p.set_training_mode(False)
        shp = p.observation_space["rgb"].shape                      # CHW after VecTransposeImage
        C, H, W = (shp if shp[0] <= 30 else (shp[2], shp[0], shp[1]))
        chw = shp[0] <= 30
        k = C // 3
        imgs = frames_from_clips(a.clips, H, W, k, a.stride_frames, a.per_scene, rng)
        if not imgs:
            print(f"{path}: no clips found in {a.clips}; using random images (numbers then mean little)")
            imgs = [rng.integers(0, 256, (H, W, C)).astype(np.uint8) for _ in range(64)]
        X = np.stack(imgs)
        if chw:
            X = X.transpose(0, 3, 1, 2)
        n = len(X)
        d = rng.uniform(2, 8, n); b = rng.uniform(-1.0, 1.0, n)
        G = np.stack([d * np.cos(b), d * np.sin(b), b], 1).astype(np.float32)
        Gm = G * np.array([1, -1, -1], np.float32)

        ext_pi = getattr(p, "pi_features_extractor", None) or p.features_extractor
        ext_vf = getattr(p, "vf_features_extractor", None)
        acts = {}

        def mk(name):
            def hook(_m, _i, o):
                acts[name] = o.detach()
            return hook
        hooks = []
        for tag, ext in (("pi", ext_pi), ("vf", ext_vf if ext_vf is not ext_pi else None)):
            if ext is None:
                continue
            cnn = ext.extractors["rgb"]
            hooks.append(cnn.register_forward_hook(mk(f"{tag}_out")))
            for li, layer in enumerate(cnn.cnn):
                if isinstance(layer, th.nn.ReLU):
                    hooks.append(layer.register_forward_hook(mk(f"{tag}_relu{li}")))

        def mean_action(imgs_, goals_):
            with th.no_grad():
                o, _ = p.obs_to_tensor({"rgb": imgs_, "goal": goals_})
                p.predict_values(o)                       # runs the value CNN too (separate extractor)
                return p.get_distribution(o).distribution.mean.clamp(-1, 1).numpy()

        a_real = mean_action(X, G)
        stats = {k_: v.clone() for k_, v in acts.items()}
        a_black = mean_action(np.zeros_like(X), G)
        perm = rng.permutation(n)
        a_swap = mean_action(X[perm], G)
        a_gm = mean_action(X, Gm)
        for h in hooks:
            h.remove()
        print(f"\n=== {path}  ({n} frame stacks, K={a_real.shape[1] // 2} moves)")
        for tag in ("pi", "vf"):
            if f"{tag}_out" not in stats:
                continue
            f = stats[f"{tag}_out"]
            dead = float((f.max(0).values <= 1e-6).float().mean())
            line = f"   {tag} CNN: raw size {float(f.norm(dim=1).mean()):7.3f}   dead outputs {100 * dead:5.1f}% of {f.shape[1]}"
            for kk in sorted(x for x in stats if x.startswith(f"{tag}_relu")):
                r = stats[kk]
                chan_dead = float((r.amax(dim=(0, 2, 3)) <= 1e-6).float().mean()) if r.dim() == 4 else float("nan")
                line += f"   {kk.split('_')[1]} dead ch {100 * chan_dead:4.1f}%"
            print(line)
        nrm = lambda x: float(np.abs(x).mean())
        print(f"   action change (mean |delta| per number):  image->black {nrm(a_real - a_black):.4f}   "
              f"image->other scene {nrm(a_real - a_swap):.4f}   goal mirrored {nrm(a_real - a_gm):.4f}")
        print(f"   mean planned throttle {float(a_real[:, 0::2].mean()):+.3f}   mean |yaw| {float(np.abs(a_real[:, 1::2]).mean()):.3f}")


if __name__ == "__main__":
    main()
