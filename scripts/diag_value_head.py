#!/usr/bin/env python
"""Is a policy's VALUE network alive? (2026-12-25, ours_maplabels logs explained_variance exactly 0.)

explained_variance = 1 - Var(return - V) / Var(return) is EXACTLY 0 when V is a constant, whatever the constant.
So the suspicion is a value network that outputs the same number for every observation. This loads checkpoints
on the CPU (login node, no env needed), feeds the same batch of observations to each, and prints:
  value spread      std of V over the batch (about 0 = constant = dead)
  vf tanh saturated share of value-MLP units with |activation| > 0.99 (saturated tanh passes no gradient)
  pi tanh saturated the same for the policy MLP, for comparison
  image effect      how much V and the action mean change when only the image changes
Observations: random images + random goals, plus the image part zeroed -- crude, but a live value network
must give DIFFERENT values to different goals.

    python scripts/diag_value_head.py label1=/path/ckpt.zip label2=/path/ckpt.zip ...
"""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # src.policy.encoders for FEATNORM checkpoints

import numpy as np
import torch as th
from stable_baselines3 import PPO

th.set_grad_enabled(False)
rng = np.random.default_rng(0)
N = 64
batch = None


def make_batch(space):
    obs = {}
    for k, sp in space.spaces.items():
        if sp.dtype == np.uint8:
            obs[k] = rng.integers(0, 256, size=(N,) + sp.shape, dtype=np.uint8)
        else:
            lo = np.maximum(sp.low, -12.0); hi = np.minimum(sp.high, 12.0)
            obs[k] = rng.uniform(lo, hi, size=(N,) + sp.shape).astype(np.float32)
    return obs


def tanh_saturation(mlp, x):
    sat, n = 0, 0
    for layer in mlp:
        x = layer(x)
        if isinstance(layer, th.nn.Tanh):
            sat += int((x.abs() > 0.99).sum()); n += x.numel()
    return sat / max(n, 1)


for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    # n_steps/n_envs 1: PPO.load allocates its rollout buffer (128 x 16 x 9-channel images = 3.2 GB), which the
    # login node refuses; the buffer is never used here
    m = PPO.load(path, device="cpu", custom_objects={"n_steps": 1, "n_envs": 1, "batch_size": 1})
    p = m.policy
    space = p.observation_space
    # one batch per observation shape (paper = 1 frame, ours = 3), same seed so goals match across policies
    _key = tuple((k, sp.shape) for k, sp in space.spaces.items())
    if batch is None or batch[0] != _key:
        rng = np.random.default_rng(0)
        batch = (_key, make_batch(space))
    batch_obs = batch[1]
    obs_t, _ = p.obs_to_tensor(batch_obs)
    feats = p.extract_features(obs_t)
    if isinstance(feats, tuple):            # separate pi/vf extractors
        f_pi, f_vf = feats
    else:
        f_pi = f_vf = feats
    v = p.value_net(p.mlp_extractor.forward_critic(f_vf)).squeeze(-1).numpy()
    a = p.action_net(p.mlp_extractor.forward_actor(f_pi)).numpy()
    sat_vf = tanh_saturation(p.mlp_extractor.value_net, f_vf)
    sat_pi = tanh_saturation(p.mlp_extractor.policy_net, f_pi)
    # same goals, images zeroed: what does the image contribute?
    b0 = {k: (np.zeros_like(x) if x.dtype == np.uint8 else x) for k, x in batch_obs.items()}
    o0, _ = p.obs_to_tensor(b0)
    f0 = p.extract_features(o0)
    f0_pi, f0_vf = (f0 if isinstance(f0, tuple) else (f0, f0))
    v0 = p.value_net(p.mlp_extractor.forward_critic(f0_vf)).squeeze(-1).numpy()
    a0 = p.action_net(p.mlp_extractor.forward_actor(f0_pi)).numpy()
    print(f"== {label}")
    print(f"   value: mean {v.mean():9.3f}  spread(std) {v.std():9.5f}  min {v.min():9.3f}  max {v.max():9.3f}")
    print(f"   value-MLP tanh saturated {100 * sat_vf:5.1f}%   policy-MLP tanh saturated {100 * sat_pi:5.1f}%")
    print(f"   image effect: |dV| {np.abs(v - v0).mean():.5f}   |d action| {np.abs(a - a0).mean():.5f}   "
          f"noise std {float(p.log_std.exp().mean()):.3f}   value-net weight norm {float(p.value_net.weight.norm()):.4f}")
    # 2026-12-26: maplabels' FRESH value net (RESETVF) kept explained variance at 0.0000-0.0009 for 12k steps. The reset
    # re-initialises only the value MLP; it still reads the kept CNN's features. If those are huge, a brand-new tanh
    # layer saturates on its first input and cannot learn either. Measure the features and a fresh layer on them.
    fv = f_vf.detach()
    first = next(l for l in p.mlp_extractor.value_net if isinstance(l, th.nn.Linear))
    fresh = th.nn.Linear(first.in_features, first.out_features)
    th.nn.init.orthogonal_(fresh.weight, gain=np.sqrt(2)); th.nn.init.zeros_(fresh.bias)
    z_fresh = fresh(fv); z_now = first(fv)
    print(f"   CNN features into the value net: mean |f| {fv.abs().mean():.3f}  max |f| {fv.abs().max():.2f}  "
          f"norm/sample {fv.norm(dim=-1).mean():.2f}  (dim {fv.shape[-1]})")
    print(f"   first value layer |z|>3 (tanh flat): current {100 * (z_now.abs() > 3).float().mean():5.1f}%   "
          f"FRESH init {100 * (z_fresh.abs() > 3).float().mean():5.1f}%   (fresh near 0% = a reset can learn)")
