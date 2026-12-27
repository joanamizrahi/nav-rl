"""Offline RL (CQL) and behaviour cloning of the navigation policy from the robot's recorded walks.

Reviewer question (rebuttal, 2026-12): "is the world model needed?" -- train the SAME policy network
that PPO trains inside the world model, but offline, from real recorded transitions, no world model.

    python scripts/offline/train_offline.py --algo cql --data walks.npz \
        --ref_env_config <ours run>/env_config.json --out_dir outputs/offline_cql_ours
    python scripts/offline/train_offline.py --algo bc  ...
    python scripts/offline/train_offline.py --selftest          # CPU, synthetic data, ~1 min

Dataset (np.savez_compressed, built by the dataset builder, format FIXED):
    frames uint8 (F,H,W,3); obs_idx int32 (N,K) oldest..newest; goal f32 (N,3) robot frame (dx,dy,atan2);
    act f32 (N,2*chunk) pairs (throttle,yaw); rew f32 (N,) summed over the chunk's sub-steps;
    next_obs_idx (N,K); next_goal (N,3); terminated bool; truncated bool; scene; episode; frame_dist_m;
    rc_<name>; meta (json string: H, W, stack, stride, chunk, ...).

The policy:  an SB3 PPO "MultiInputPolicy" built exactly as scripts/train_ppo_real.py builds it for a
cold start (scripts/train_ppo_real.py:2452-2486): net_arch=[dict(pi=[64,64], vf=[64,64])], SB3's default
CombinedExtractor (NatureCNN on rgb, flatten on goal) for encoder "nature", normalize_images left True
(IMGFIX=0: SB3 divides by 255 once), optional log_std_init, PPO hyper-parameters as there. The observation
space is the env's (src/env/scene_env.py:592-598): rgb Box(0,255,(H,W,3K),uint8) -> VecTransposeImage ->
(3K,H,W); goal Box(-inf,inf,(3,)); action Box(-1,1,(2*chunk,)). The export is therefore a normal PPO zip
that scripts/eval_policy.py (PPO.load(ckpt, env=env)) and scripts/deploy_go2.py load unchanged.

Mirroring (p=0.5 per sample, on the fly), as SceneEnv does it: _obs() flips the image left-right
(rgb[:, ::-1], scene_env.py:2186-2187, the whole channel stack at once) and negates goal[1], goal[2]
(scene_env.py:2179-2182); step() negates every yaw act[1::2] (scene_env.py:1632-1635).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import gymnasium as gym
from gymnasium import spaces
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import NatureCNN
from stable_baselines3.common.vec_env import DummyVecEnv


# ----------------------------------------------------------------------------------------------
# dataset
# ----------------------------------------------------------------------------------------------
class OfflineData:
    """Frames live on the device once (plus their mirror images); batches are built by indexing."""

    def __init__(self, path, device, stack: int, chunk: int, need_transitions: bool,
                 holdout: float = 0.1, seed: int = 0, reward_scale: float = 1.0):
        d = np.load(path, allow_pickle=True)
        self.meta = {}
        if "meta" in d:
            m = d["meta"]
            m = m.item() if m.shape == () else m
            self.meta = json.loads(m if isinstance(m, str) else bytes(m).decode()) if not isinstance(m, dict) else m
        frames = np.asarray(d["frames"])
        assert frames.dtype == np.uint8 and frames.ndim == 4 and frames.shape[-1] == 3, frames.shape
        self.F_, self.H, self.W = frames.shape[0], frames.shape[1], frames.shape[2]
        obs_idx = np.asarray(d["obs_idx"]).astype(np.int64)
        if obs_idx.ndim == 1:
            obs_idx = obs_idx[:, None]
        self.data_stack = obs_idx.shape[1]
        act = np.asarray(d["act"], np.float32)
        self.data_chunk = act.shape[1] // 2
        if stack not in (1, self.data_stack):
            raise SystemExit(f"REFUSED: policy stack {stack} but the dataset stores {self.data_stack} frames per "
                             f"obs; only 1 (newest frame) or {self.data_stack} can be built from it")
        if chunk > self.data_chunk:
            raise SystemExit(f"REFUSED: policy chunk {chunk} > dataset chunk {self.data_chunk}")
        if need_transitions and chunk != self.data_chunk:
            raise SystemExit(
                f"REFUSED: CQL with chunk {chunk} on a dataset built with chunk {self.data_chunk}. Each stored "
                f"transition's reward, next obs and termination cover {self.data_chunk} sub-steps, so a "
                f"{chunk}-action policy would be trained on the wrong MDP. Rebuild the dataset with chunk {chunk} "
                f"(BC is fine: it only uses the first (throttle,yaw) pair).")
        self.stack, self.chunk, self.need_transitions = stack, chunk, need_transitions
        sel = slice(None) if stack == self.data_stack else slice(self.data_stack - 1, self.data_stack)
        N = len(act)
        self.N = N
        ep = np.asarray(d["episode"]).astype(np.int64) if "episode" in d else np.zeros(N, np.int64)
        sc = np.asarray(d["scene"]).astype(np.int64) if "scene" in d else np.zeros(N, np.int64)
        key = sc * (1 << 32) + ep
        uniq = np.unique(key)
        rng = np.random.default_rng(seed)
        n_hold = int(round(len(uniq) * holdout)) if len(uniq) > 1 and holdout > 0 else 0
        hold_keys = set(rng.choice(uniq, size=n_hold, replace=False).tolist()) if n_hold else set()
        hold = np.array([k in hold_keys for k in key], dtype=bool)
        self.n_episodes, self.n_hold_episodes = len(uniq), n_hold

        dev = device
        fr = th.as_tensor(frames).permute(0, 3, 1, 2).contiguous()               # (F,3,H,W) uint8
        self.frames = th.cat([fr, th.flip(fr, dims=[3])], 0).to(dev)            # [0,F) plain, [F,2F) mirrored
        self.obs_idx = th.as_tensor(obs_idx[:, sel]).to(dev)
        self.goal = th.as_tensor(np.asarray(d["goal"], np.float32)).to(dev)
        self.act = th.as_tensor(act[:, :2 * chunk]).to(dev)
        if need_transitions:
            self.next_idx = th.as_tensor(np.asarray(d["next_obs_idx"]).astype(np.int64).reshape(N, -1)[:, sel]).to(dev)
            self.next_goal = th.as_tensor(np.asarray(d["next_goal"], np.float32)).to(dev)
            self.rew = th.as_tensor(np.asarray(d["rew"], np.float32) * float(reward_scale)).to(dev)
            self.term = th.as_tensor(np.asarray(d["terminated"]).astype(np.float32)).to(dev)
            self.trunc_frac = float(np.asarray(d["truncated"]).mean()) if "truncated" in d else 0.0
        self.train_idx = th.as_tensor(np.nonzero(~hold)[0]).to(dev)
        self.hold_idx = th.as_tensor(np.nonzero(hold)[0]).to(dev)
        r = np.asarray(d["rew"], np.float32) * float(reward_scale) if "rew" in d else np.zeros(1)
        self.summary = dict(
            path=str(path), N=N, frames=self.F_, H=self.H, W=self.W, data_stack=self.data_stack,
            data_chunk=self.data_chunk, policy_stack=stack, policy_chunk=chunk, episodes=len(uniq),
            holdout_episodes=n_hold, train=int(len(self.train_idx)), holdout=int(len(self.hold_idx)),
            rew_mean=float(r.mean()), rew_std=float(r.std()), rew_min=float(r.min()), rew_max=float(r.max()),
            terminated_frac=float(np.asarray(d["terminated"]).mean()) if "terminated" in d else None,
            truncated_frac=float(np.asarray(d["truncated"]).mean()) if "truncated" in d else None,
            meta=self.meta)

    def _rgb(self, idx, mirror):
        """idx (B,K) frame indices, mirror (B,) bool -> (B,3K,H,W) uint8, oldest..newest on channels."""
        ii = idx + mirror.long()[:, None] * self.F_
        x = self.frames[ii]                                   # (B,K,3,H,W)
        return x.reshape(x.shape[0], -1, self.H, self.W)

    @staticmethod
    def _mirror_goal(g, mirror):
        s = th.ones_like(g); s[:, 1:3] = -1.0
        return th.where(mirror[:, None], g * s, g)

    @staticmethod
    def mirror_act(a, mirror):
        s = th.ones_like(a); s[:, 1::2] = -1.0
        return th.where(mirror[:, None], a * s, a)

    def batch(self, B, mirror_prob=0.5, rows=None):
        if rows is None:
            rows = self.train_idx[th.randint(len(self.train_idx), (B,), device=self.train_idx.device)]
        mirror = (th.rand(len(rows), device=rows.device) < mirror_prob)
        out = {"obs": {"rgb": self._rgb(self.obs_idx[rows], mirror),
                       "goal": self._mirror_goal(self.goal[rows], mirror)},
               "act": self.mirror_act(self.act[rows], mirror)}
        if self.need_transitions:
            out["next_obs"] = {"rgb": self._rgb(self.next_idx[rows], mirror),
                               "goal": self._mirror_goal(self.next_goal[rows], mirror)}
            out["rew"] = self.rew[rows]
            out["term"] = self.term[rows]
        return out


# ----------------------------------------------------------------------------------------------
# the PPO policy, built as train_ppo_real.py builds it
# ----------------------------------------------------------------------------------------------
class _SpacesEnv(gym.Env):
    """No world model: an env that only carries the spaces (src/env/scene_env.py:592-598)."""

    def __init__(self, H, W, stack, chunk):
        super().__init__()
        self.observation_space = spaces.Dict({
            "rgb": spaces.Box(low=0, high=255, shape=(H, W, 3 * stack), dtype=np.uint8),
            "goal": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32)})
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2 * chunk,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return {k: np.zeros(s.shape, s.dtype) for k, s in self.observation_space.spaces.items()}, {}

    def step(self, action):
        o, _ = self.reset()
        return o, 0.0, True, False, {}


def build_ppo(H, W, stack, chunk, encoder="nature", encoder_grid="", log_std_init=None,
              image_norm_fix=False, seed=0, device="auto", n_steps=128, feature_norm=False, separate_vf_cnn=False):
    """Mirror of scripts/train_ppo_real.py:2452-2486 (cold-start branch of main())."""
    env = DummyVecEnv([lambda: _SpacesEnv(H, W, stack, chunk)])   # PPO wraps VecTransposeImage itself
    policy_kwargs = dict(net_arch=[dict(pi=[64, 64], vf=[64, 64])])
    if encoder != "nature":
        from src.policy.encoders import FrozenBackboneExtractor
        _fk = dict(backbone=encoder)
        if encoder_grid:
            _fk["grid"] = tuple(int(v) for v in str(encoder_grid).lower().split("x"))
        policy_kwargs.update(features_extractor_class=FrozenBackboneExtractor, features_extractor_kwargs=_fk)
    if image_norm_fix:
        policy_kwargs["normalize_images"] = False
    if feature_norm:                                   # FEATNORM, as train_ppo_real.py (2026-12-26)
        if encoder != "nature":
            raise SystemExit("REFUSED: feature_norm is implemented for the nature CNN only")
        from src.policy.encoders import NormedCombinedExtractor
        policy_kwargs["features_extractor_class"] = NormedCombinedExtractor
    if separate_vf_cnn:                                # SEPVF, as train_ppo_real.py (2026-12-27)
        policy_kwargs["share_features_extractor"] = False
    if log_std_init is not None:
        policy_kwargs["log_std_init"] = float(log_std_init)
    model = PPO("MultiInputPolicy", env, policy_kwargs=policy_kwargs, verbose=0, seed=seed,
                n_steps=n_steps,
                batch_size=(64 if encoder == "nature" else max(8, (64 // max(1, stack)) // 8 * 8)),
                learning_rate=1e-4, target_kl=None, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                ent_coef=0.01, device=device)
    return model


def actor_parameters(policy):
    """Everything on the action path (shared extractor, pi MLP, action head, log_std); not the value net."""
    mods = [policy.pi_features_extractor, policy.mlp_extractor.policy_net, policy.action_net]
    seen, params = set(), []
    for m in mods:
        for p in m.parameters():
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p)); params.append(p)
    params.append(policy.log_std)
    return params


# ----------------------------------------------------------------------------------------------
# critics
# ----------------------------------------------------------------------------------------------
class QNet(nn.Module):
    """Own NatureCNN (as the policy's) + MLP on [features, goal, action]."""

    def __init__(self, rgb_space_chw, act_dim, hidden=256, feat=256):
        super().__init__()
        self.enc = NatureCNN(rgb_space_chw, features_dim=feat)
        self.mlp = nn.Sequential(nn.Linear(feat + 3 + act_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def features(self, obs):
        return th.cat([self.enc(obs["rgb"].float() / 255.0), obs["goal"]], -1)

    def q(self, feat, act):
        """feat (B,f); act (B,d) or (n,B,d) -> (B,) or (n,B)."""
        if act.dim() == 3:
            feat = feat.unsqueeze(0).expand(act.shape[0], -1, -1)
        return self.mlp(th.cat([feat, act], -1)).squeeze(-1)


def clip_st(a):
    """Clip to [-1,1] like the env (scene_env.py:1623) with a straight-through gradient."""
    return a + (a.clamp(-1.0, 1.0) - a).detach()


# ----------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------
def holdout_metrics(policy, data, critics=None, B=512):
    if len(data.hold_idx) == 0:
        return {}
    mse, thr, yaw, qd, n = 0.0, 0.0, 0.0, 0.0, 0
    with th.no_grad():
        for s in range(0, len(data.hold_idx), B):
            rows = data.hold_idx[s:s + B]
            b = data.batch(len(rows), mirror_prob=0.0, rows=rows)
            mu = policy.get_distribution(b["obs"]).distribution.mean.clamp(-1, 1)
            e = mu - b["act"]
            mse += float((e ** 2).mean(1).sum()); thr += float(e[:, 0::2].abs().mean(1).sum())
            yaw += float(e[:, 1::2].abs().mean(1).sum())
            if critics is not None:
                qd += float(critics[0].q(critics[0].features(b["obs"]), b["act"]).sum())
            n += len(rows)
    out = {"ho_bc_mse": mse / n, "ho_throttle_mae": thr / n, "ho_yaw_mae": yaw / n}
    if critics is not None:
        out["ho_q_data"] = qd / n
    return out


def save_ckpt(model, out_dir: Path, step: int, final=False):
    ck = out_dir / "checkpoints"; ck.mkdir(parents=True, exist_ok=True)
    model.num_timesteps = int(step)
    p = ck / f"ppo_{step}_steps.zip"
    model.save(str(p))
    if final:
        model.save(str(out_dir / "ppo_final.zip"))
    return p


def write_env_config(args, out_dir: Path, data: OfflineData, stack, chunk, encoder):
    ref = json.loads(Path(args.ref_env_config).read_text()) if args.ref_env_config else {}
    ref = dict(ref)
    ref["obs_frame_stack"] = int(stack)
    ref["obs_frame_stride"] = int(data.meta.get("stride", ref.get("obs_frame_stride", 1)) if stack > 1 else 1)
    ref["action_chunk"] = int(chunk)
    ref["encoder"] = encoder
    ref["image_norm_fix"] = bool(args.image_norm_fix)
    ref["feature_norm"] = bool(_feature_norm(args))
    ref["separate_vf_cnn"] = bool(_ref_flag(args, "separate_vf_cnn"))
    ref["reset_image_head"] = False
    ref["warmstart"] = ""
    ref["offline_training"] = {
        "algo": args.algo, "dataset": str(args.data), "ref_env_config": str(args.ref_env_config),
        "note": "trained OFFLINE from recorded robot walks, no world model (scripts/offline/train_offline.py). "
                "Env knobs below are copied from the reference run so the evaluator rebuilds the same env; "
                "training did not use its reward/curriculum settings.",
        "dataset_meta": data.meta, "obs_hw": [data.H, data.W]}
    (out_dir / "env_config.json").write_text(json.dumps(ref, indent=2, default=str))
    return ref


def _ref_flag(args, key):
    """A network flag (separate_vf_cnn, ...) follows the reference run: the offline policy must be the same network."""
    ref = json.loads(Path(args.ref_env_config).read_text()) if args.ref_env_config else {}
    return bool(ref.get(key, False))


def _feature_norm(args):
    """FEATNORM follows the reference run (the offline policy must be the same network); --feature_norm forces it."""
    ref = json.loads(Path(args.ref_env_config).read_text()) if args.ref_env_config else {}
    return bool(args.feature_norm or ref.get("feature_norm", False))


def resolve_arch(args):
    """stack/chunk/encoder: flags win, else the reference run's env_config.json, else the 'ours' arm."""
    ref = json.loads(Path(args.ref_env_config).read_text()) if args.ref_env_config else {}
    stack = args.stack or int(ref.get("obs_frame_stack", 3) or 1)
    chunk = args.chunk or int(ref.get("action_chunk", 8) or 1)
    encoder = args.encoder or str(ref.get("encoder", "nature"))
    if ref.get("throttle01"):
        print("[offline] WARNING: reference run has throttle01=True; dataset actions must be in that convention",
              flush=True)
    if encoder == "nature" and args.image_norm_fix:
        raise SystemExit("REFUSED: --image_norm_fix with the nature CNN (IMGFIX must be 0 for nature)")
    return stack, chunk, encoder, ref


def table_line(d: dict):
    return "| " + " | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in d.items()) + " |"


def train(args):
    th.manual_seed(args.seed); np.random.seed(args.seed)
    device = th.device("cuda" if (args.device == "auto" and th.cuda.is_available()) else
                       ("cpu" if args.device == "auto" else args.device))
    stack, chunk, encoder, ref = resolve_arch(args)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    data = OfflineData(args.data, device, stack, chunk, need_transitions=(args.algo == "cql"),
                       holdout=args.holdout, seed=args.seed, reward_scale=args.reward_scale)
    m = data.meta
    if stack > 1 and ref and "stride" in m and int(m["stride"]) != int(ref.get("obs_frame_stride", m["stride"])):
        print(f"[offline] WARNING: dataset stride {m['stride']} != reference run obs_frame_stride "
              f"{ref.get('obs_frame_stride')}", flush=True)
    for k_m, k_r in (("step_size_m", "step_size_m"), ("yaw_step_rad", "yaw_step_rad")):
        if k_m in m and k_r in ref and abs(float(m[k_m]) - float(ref[k_r])) > 1e-6:
            print(f"[offline] WARNING: dataset {k_m}={m[k_m]} != reference {ref[k_r]}", flush=True)
    print(f"[offline] data: {json.dumps({k: v for k, v in data.summary.items() if k != 'meta'})}", flush=True)
    print(f"[offline] policy: encoder {encoder}  stack {stack} ({3 * stack} ch)  chunk {chunk} "
          f"(action dim {2 * chunk})  algo {args.algo}  device {device}", flush=True)
    if args.algo == "bc" and chunk == 1 and data.data_chunk > 1:
        print(f"[offline] note: chunk 1 BC on a chunk-{data.data_chunk} dataset uses the FIRST (throttle,yaw) "
              f"pair of each decision; states are only those every {data.data_chunk} sub-steps", flush=True)

    model = build_ppo(data.H, data.W, stack, chunk, encoder=encoder, encoder_grid=args.encoder_grid,
                      log_std_init=args.log_std_init, image_norm_fix=args.image_norm_fix, seed=args.seed,
                      device=device, feature_norm=_feature_norm(args),
                      separate_vf_cnn=_ref_flag(args, "separate_vf_cnn"))
    policy = model.policy
    policy.train()
    act_dim = 2 * chunk
    a_params = actor_parameters(policy)
    a_opt = th.optim.Adam(a_params, lr=args.actor_lr)
    grad_clip = args.grad_clip if args.grad_clip is not None else (1.0 if args.algo == "bc" else 10.0)

    if args.algo == "cql":
        rgb_chw = spaces.Box(0, 255, (3 * stack, data.H, data.W), np.uint8)
        q1, q2 = QNet(rgb_chw, act_dim).to(device), QNet(rgb_chw, act_dim).to(device)
        q1_t, q2_t = copy.deepcopy(q1), copy.deepcopy(q2)
        for p in list(q1_t.parameters()) + list(q2_t.parameters()):
            p.requires_grad_(False)
        c_opt = th.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=args.critic_lr)
        log_alpha = th.zeros(1, device=device, requires_grad=True)
        if args.alpha_init != 1.0:
            with th.no_grad():
                log_alpha.fill_(math.log(args.alpha_init))
        al_opt = th.optim.Adam([log_alpha], lr=args.alpha_lr)
        # CQL-Lagrange (Kumar et al. 2020, sec. 3.2), 2026-12-25: with a FIXED cql_alpha the penalty drove every Q
        # down without bound on our 16-number actions (q_data -240 where the data's true return is +10). With
        # --cql_target_gap the penalty weight is learned: it grows while the gap is above the target and shrinks to 0
        # once it is below, so the penalty can never push Q further than needed.
        log_cql_alpha = th.zeros(1, device=device, requires_grad=True)
        if args.cql_target_gap is not None:
            with th.no_grad():
                log_cql_alpha.fill_(math.log(max(args.cql_alpha, 1e-3)))
        ca_opt = th.optim.Adam([log_cql_alpha], lr=args.alpha_lr)
        target_entropy = -float(act_dim) if args.target_entropy is None else args.target_entropy
        log_unif = act_dim * math.log(0.5)                         # density of U[-1,1]^d

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb_run = wandb.init(project=args.wandb_project, group=args.wandb_group or args.algo,
                                   name=args.run_name or out_dir.name, config=vars(args),
                                   dir=os.environ.get("WANDB_DIR") or str(out_dir))
        except Exception as e:
            print(f"[offline] wandb unavailable ({e}); continuing without", flush=True)

    write_env_config(args, out_dir, data, stack, chunk, encoder)
    history, acc, t0 = [], {}, time.time()
    head = None

    def _acc(k, v):
        acc.setdefault(k, []).append(float(v))

    for step in range(1, args.steps + 1):
        b = data.batch(args.batch_size, mirror_prob=args.mirror_prob)
        obs, a_data = b["obs"], b["act"]
        if args.algo == "bc":
            dist = policy.get_distribution(obs)
            lp = dist.log_prob(a_data)
            loss = -lp.mean() - args.bc_ent_coef * dist.entropy().mean()
            a_opt.zero_grad(); loss.backward()
            th.nn.utils.clip_grad_norm_(a_params, grad_clip); a_opt.step()
            _acc("bc_nll", -lp.mean().item())
            _acc("train_bc_mse", ((dist.distribution.mean.clamp(-1, 1) - a_data) ** 2).mean().item())
        else:
            alpha = log_alpha.exp().detach()
            nobs = b["next_obs"]
            # ---- target
            with th.no_grad():
                nd = policy.get_distribution(nobs).distribution
                na = nd.sample((args.cql_n,))                                     # (n,B,d)
                na_lp = nd.log_prob(na).sum(-1)                                   # (n,B)
                na_c = na.clamp(-1, 1)
                f1t, f2t = q1_t.features(nobs), q2_t.features(nobs)
                if args.backup_mean:
                    # 2026-12-25: back up from the policy's MEAN action. The BC warm-up (+entropy) leaves the policy at
                    # std ~1 on each of 16 numbers in [-1,1]: one sampled next action is nearly random, the CQL penalty
                    # (rightly) scores it low, and every target inherited that -> q_data sank (-97 at 17k, gap ~0).
                    a_next = nd.mean.clamp(-1, 1)
                    tq = th.min(q1_t.q(f1t, a_next), q2_t.q(f2t, a_next))
                else:
                    tq = th.min(q1_t.q(f1t, na_c[0]), q2_t.q(f2t, na_c[0]))
                if args.backup_entropy:
                    tq = tq - alpha * na_lp[0]
                y = b["rew"] + args.gamma * (1.0 - b["term"]) * tq
                cd = policy.get_distribution(obs).distribution
                ca = cd.sample((args.cql_n,)); ca_lp = cd.log_prob(ca).sum(-1); ca_c = ca.clamp(-1, 1)
                ra = th.rand(args.cql_n, args.batch_size, act_dim, device=device) * 2.0 - 1.0
            # ---- critics
            closs, gaps, qds = 0.0, [], []
            for qn in (q1, q2):
                f = qn.features(obs)
                qd = qn.q(f, a_data)
                td = F.mse_loss(qd, y)
                # 2026-12-27 fix: the third penalty term is Q(s, a') with a' ~ pi(.|s') (CQL's official code: the
                # next state's policy actions scored at the CURRENT state). It read Q(s', a'), which penalised the
                # next state's values instead of widening the action support at s.
                if args.cql_no_is:
                    # 2026-12-25: plain soft-max of the sampled actions' Q, no importance weights. With 16 action
                    # numbers the log-density corrections (~+-20) were larger than Q itself (~10): a HEALTHY critic
                    # (penalty off, q_data = 10.07 = the data's true return) still read a gap of 15-25, so a fixed
                    # penalty kept pushing every Q down without end. Minus log(3n), gap = 0 means "sampled actions
                    # score like the recorded one"; use with --cql_target_gap 0 (Lagrange).
                    cat = th.cat([qn.q(f, ra), qn.q(f, ca_c), qn.q(f, na_c)], 0)   # (3n,B)
                    lse = th.logsumexp(cat / args.cql_temp, 0) * args.cql_temp - math.log(cat.shape[0]) * args.cql_temp
                else:
                    cat = th.cat([qn.q(f, ra) - log_unif,
                                  qn.q(f, ca_c) - ca_lp,
                                  qn.q(f, na_c) - na_lp], 0)                       # (3n,B)  CQL(H), importance-weighted
                    lse = th.logsumexp(cat / args.cql_temp, 0) * args.cql_temp
                gap = (lse - qd).mean()
                if args.cql_target_gap is not None:
                    closs = closs + td + log_cql_alpha.exp().detach().clamp(0.0, 1e6) * (gap - args.cql_target_gap)
                else:
                    closs = closs + td + args.cql_alpha * gap
                gaps.append(gap.item()); qds.append(qd.mean().item()); _acc("td", td.item())
            c_opt.zero_grad(); closs.backward()
            th.nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), grad_clip); c_opt.step()
            if args.cql_target_gap is not None:
                ca_loss = -(log_cql_alpha.exp().clamp(0.0, 1e6) * (float(np.mean(gaps)) - args.cql_target_gap)).sum()
                ca_opt.zero_grad(); ca_loss.backward(); ca_opt.step()
                _acc("cql_alpha", float(log_cql_alpha.exp().item()))
            # ---- actor
            dist = policy.get_distribution(obs)
            a_new = dist.distribution.rsample()
            lp_new = dist.distribution.log_prob(a_new).sum(-1)
            mu = dist.distribution.mean
            if step <= args.bc_warmup:
                a_loss = (alpha * lp_new - dist.log_prob(a_data)).mean()
            else:
                with th.no_grad():
                    f1, f2 = q1.features(obs), q2.features(obs)
                a_c = clip_st(a_new)
                qpi = th.min(q1.q(f1, a_c), q2.q(f2, a_c))
                a_loss = (alpha * lp_new - qpi).mean()
                if args.actor_bc_weight > 0:
                    a_loss = a_loss - args.actor_bc_weight * dist.log_prob(a_data).mean()
            a_loss = a_loss + args.mean_bound_coef * F.relu(mu.abs() - 1.0).pow(2).sum(-1).mean()
            a_opt.zero_grad(); a_loss.backward()
            th.nn.utils.clip_grad_norm_(a_params, grad_clip); a_opt.step()
            # ---- temperature
            al_loss = -(log_alpha * (lp_new.detach() + target_entropy)).mean()
            al_opt.zero_grad(); al_loss.backward(); al_opt.step()
            # ---- targets
            with th.no_grad():
                for net, tgt in ((q1, q1_t), (q2, q2_t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1.0 - args.tau).add_(args.tau * p)
            _acc("critic_loss", closs.item() / 2); _acc("cql_gap", float(np.mean(gaps)))
            _acc("q_data", float(np.mean(qds))); _acc("q_target", y.mean().item())
            _acc("actor_loss", a_loss.item()); _acc("alpha", alpha.item()); _acc("entropy", -lp_new.mean().item())
            _acc("train_bc_mse", ((mu.detach().clamp(-1, 1) - a_data) ** 2).mean().item())

        if step % args.log_every == 0 or step == args.steps:
            row = {"step": step, **{k: float(np.mean(v)) for k, v in acc.items()}}
            row["std"] = float(policy.log_std.exp().mean().item())
            policy.eval()
            row.update(holdout_metrics(policy, data, (q1, q2) if args.algo == "cql" else None))
            policy.train()
            row["sps"] = step / max(1e-6, time.time() - t0)
            acc = {}
            history.append(row)
            if head is None or len(history) % 20 == 1:          # re-print so `s3pull.sh table` (tail -30) shows it
                head = "| " + " | ".join(row.keys()) + " |"
                print(head, flush=True)
            print(table_line(row), flush=True)
            if wandb_run is not None:
                wandb_run.log({f"offline/{k}": v for k, v in row.items() if k != "step"}, step=step)
        if step % args.ckpt_every == 0 and step != args.steps:
            p = save_ckpt(model, out_dir, step)
            print(f"[offline] saved {p}", flush=True)
            _dump_json(args, out_dir, data, history, stack, chunk, encoder, done=False)

    p = save_ckpt(model, out_dir, args.steps, final=True)
    print(f"[offline] saved {p} and {out_dir / 'ppo_final.zip'}", flush=True)
    try:
        from src.policy.encoders import image_sensitivity
        _is = image_sensitivity(model)
        print(f"[image check] normalize_images={_is['normalize_images']}  |action(random image) - action(black)| "
              f"= {_is['delta']:.4f}  ({'uses the image' if _is['delta'] > 1e-3 else 'BLIND'})", flush=True)
    except Exception as e:
        print(f"[image check] skipped: {e}", flush=True)
    _dump_json(args, out_dir, data, history, stack, chunk, encoder, done=True)
    if wandb_run is not None:
        wandb_run.finish()
    return model, data, history


def _dump_json(args, out_dir, data, history, stack, chunk, encoder, done):
    (out_dir / "train_offline.json").write_text(json.dumps({
        "args": vars(args), "done": done, "policy": {"stack": stack, "chunk": chunk, "encoder": encoder},
        "data": data.summary, "metrics": history}, indent=2, default=str))


# ----------------------------------------------------------------------------------------------
# self-test
# ----------------------------------------------------------------------------------------------
def _synthetic(path, F_=40, H=40, W=56, N=160, stack=3, chunk=8, n_ep=5, seed=0):
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 256, (F_, H, W, 3), dtype=np.uint8)
    base = rng.integers(0, F_ - 4, N)
    obs_idx = np.stack([np.clip(base - 2 + i, 0, F_ - 1) for i in range(stack)], 1).astype(np.int32)
    meta = dict(H=H, W=W, stack=stack, stride=3, chunk=chunk, step_size_m=0.25, yaw_step_rad=0.3)
    np.savez_compressed(
        path, frames=frames, obs_idx=obs_idx, goal=rng.normal(size=(N, 3)).astype(np.float32),
        act=rng.uniform(-1, 1, (N, 2 * chunk)).astype(np.float32), rew=rng.normal(size=N).astype(np.float32),
        next_obs_idx=np.clip(obs_idx + 1, 0, F_ - 1).astype(np.int32),
        next_goal=rng.normal(size=(N, 3)).astype(np.float32), terminated=rng.random(N) < 0.05,
        truncated=rng.random(N) < 0.05, scene=np.zeros(N, np.int16), episode=(np.arange(N) * n_ep // N).astype(np.int32),
        frame_dist_m=np.full(N, 0.25, np.float32), rc_goal=rng.normal(size=N).astype(np.float32),
        meta=json.dumps(meta))


def selftest(tmp: Path):
    tmp.mkdir(parents=True, exist_ok=True)
    npz = tmp / "synthetic.npz"; _synthetic(npz)
    ref = tmp / "env_config_ref.json"
    ref.write_text(json.dumps({"step_size_m": 0.25, "yaw_step_rad": 0.3, "forward_only": True,
                               "obs_frame_stack": 3, "obs_frame_stride": 3, "action_chunk": 8,
                               "encoder": "nature", "mirror_prob": 0.5}))
    # mirror convention: twice = identity; image flipped along W; goal[1:3] and yaw negated
    d = OfflineData(npz, th.device("cpu"), 3, 8, True)
    rows = d.train_idx[:4]
    b0 = d.batch(4, 0.0, rows); b1 = d.batch(4, 1.0, rows)
    assert th.equal(b1["obs"]["rgb"], th.flip(b0["obs"]["rgb"], dims=[3]))
    assert th.allclose(b1["obs"]["goal"][:, 0], b0["obs"]["goal"][:, 0])
    assert th.allclose(b1["obs"]["goal"][:, 1:], -b0["obs"]["goal"][:, 1:])
    assert th.allclose(b1["act"][:, 0::2], b0["act"][:, 0::2]) and th.allclose(b1["act"][:, 1::2], -b0["act"][:, 1::2])
    assert th.equal(b0["obs"]["rgb"][:, 6:9], d.frames[d.obs_idx[rows, 2]])          # newest last
    print("[selftest] mirror + stack order OK", flush=True)

    ap = build_parser()
    results = {}
    for name, extra in (("cql_stack3_chunk8", ["--algo", "cql", "--bc_warmup", "20"]),
                        ("bc_stack3_chunk8", ["--algo", "bc"]),
                        ("bc_paper_stack1_chunk1", ["--algo", "bc", "--stack", "1", "--chunk", "1"])):
        out = tmp / name
        a = ap.parse_args(["--data", str(npz), "--ref_env_config", str(ref), "--out_dir", str(out),
                           "--steps", "50", "--batch_size", "16", "--log_every", "25", "--ckpt_every", "25",
                           "--cql_n", "4", "--device", "cpu", "--holdout", "0.2"] + extra)
        model, data, hist = train(a)
        # reload as eval_policy.py does: env with the HWC spaces, PPO wraps VecTransposeImage, spaces must match
        st, ch = (1, 1) if "stack1" in name else (3, 8)
        env = DummyVecEnv([lambda: _SpacesEnv(data.H, data.W, st, ch)])
        m2 = PPO.load(str(out / "ppo_final.zip"), env=env, device="cpu")
        ck = sorted((out / "checkpoints").glob("ppo_*_steps.zip"))
        assert (Path(ck[-1]).resolve().parents[1] / "env_config.json").exists(), "eval reads env_config at parents[1]"
        o = {"rgb": np.random.randint(0, 256, (st * 3, data.H, data.W), np.uint8), "goal": np.ones(3, np.float32)}
        a1, _ = model.predict(o, deterministic=True); a2, _ = m2.predict(o, deterministic=True)
        assert np.allclose(a1, a2, atol=1e-5), (a1, a2)
        assert a2.shape == (2 * ch,)
        ec = json.loads((out / "env_config.json").read_text())
        assert ec["obs_frame_stack"] == st and ec["action_chunk"] == ch
        results[name] = {"last": hist[-1], "ckpts": [p.name for p in ck], "obs_space": str(m2.observation_space)}
        print(f"[selftest] {name}: reload OK, action {a2.shape}, ckpts {[p.name for p in ck]}", flush=True)
    try:
        train(ap.parse_args(["--data", str(npz), "--out_dir", str(tmp / "x"), "--algo", "cql",
                             "--stack", "1", "--chunk", "1", "--device", "cpu", "--steps", "1"]))
        raise AssertionError("CQL chunk 1 on a chunk-8 dataset was NOT refused")
    except SystemExit as e:
        print(f"[selftest] CQL chunk-1 refusal OK: {str(e)[:90]}...", flush=True)
    print("[selftest] ALL OK", flush=True)
    return results


# ----------------------------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["cql", "bc"], default="cql")
    ap.add_argument("--data", type=str, help="offline dataset .npz (fixed format, see module doc)")
    ap.add_argument("--ref_env_config", type=str, default="",
                    help="env_config.json of the PPO run whose network/env to match (ours or paper); copied, annotated")
    ap.add_argument("--out_dir", type=str)
    ap.add_argument("--run_name", type=str, default="")
    # network (default: read from --ref_env_config; else ours = stack 3 / chunk 8 / nature)
    ap.add_argument("--stack", type=int, default=0, help="frames per obs: 3 = ours, 1 = paper (0 = from ref)")
    ap.add_argument("--chunk", type=int, default=0, help="actions per decision: 8 = ours, 1 = paper (0 = from ref)")
    ap.add_argument("--encoder", type=str, default="", help="nature (default from ref)")
    ap.add_argument("--encoder_grid", type=str, default="")
    ap.add_argument("--feature_norm", action="store_true", help="FEATNORM network (default: follow --ref_env_config)")
    ap.add_argument("--image_norm_fix", action="store_true", help="IMGFIX=1 (dinov2 only); nature must leave it off")
    ap.add_argument("--log_std_init", type=float, default=None)
    # optimisation
    ap.add_argument("--steps", type=int, default=None, help="gradient steps (default cql 100000, bc 30000)")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--actor_lr", type=float, default=3e-4)
    ap.add_argument("--critic_lr", type=float, default=3e-4)
    ap.add_argument("--alpha_lr", type=float, default=3e-4)
    ap.add_argument("--grad_clip", type=float, default=None, help="default 1.0 for bc (as bc_pretrain), 10 for cql")
    ap.add_argument("--mirror_prob", type=float, default=0.5)
    ap.add_argument("--holdout", type=float, default=0.1, help="share of EPISODES held out")
    ap.add_argument("--reward_scale", type=float, default=1.0, help="multiplies the dataset's rew")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    # bc
    ap.add_argument("--bc_ent_coef", type=float, default=1e-3, help="as train_ppo_real.bc_pretrain")
    # cql
    ap.add_argument("--gamma", type=float, default=0.99, help="per DECISION (one transition = chunk sub-steps)")
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--cql_alpha", type=float, default=5.0)
    ap.add_argument("--backup_mean", action="store_true", help="TD target from the policy's mean next action, not one sample")
    ap.add_argument("--cql_no_is", action="store_true",
                    help="gap from the sampled actions' Q only (no log-density weights); 0 = they score like the data")
    ap.add_argument("--cql_target_gap", type=float, default=None,
                    help="CQL-Lagrange: learn the penalty weight so the gap stays at this value (off = fixed cql_alpha)")
    ap.add_argument("--cql_n", type=int, default=10, help="sampled actions per state (random, pi(s), pi(s'))")
    ap.add_argument("--cql_temp", type=float, default=1.0)
    ap.add_argument("--alpha_init", type=float, default=1.0)
    ap.add_argument("--target_entropy", type=float, default=None, help="default -action_dim")
    ap.add_argument("--backup_entropy", action="store_true", help="subtract alpha*logpi in the TD target")
    ap.add_argument("--bc_warmup", type=int, default=5000, help="actor steps on BC (+entropy) before Q (CQL paper)")
    ap.add_argument("--actor_bc_weight", type=float, default=0.0, help="optional BC term (-logpi(a_data)) after warmup")
    ap.add_argument("--mean_bound_coef", type=float, default=1.0, help="penalty on |mean|>1 (env clips, Q is flat there)")
    # logging
    ap.add_argument("--log_every", type=int, default=1000)
    ap.add_argument("--ckpt_every", type=int, default=10000)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb_project", type=str, default="worldnav-1124")
    ap.add_argument("--wandb_group", type=str, default="", help="default = algo (cql | bc)")
    ap.add_argument("--selftest", action="store_true")
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if args.selftest:
        import tempfile
        selftest(Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="offline_selftest_")))
        return
    if not args.data or not args.out_dir:
        ap.error("--data and --out_dir are required")
    if args.steps is None:
        args.steps = 100000 if args.algo == "cql" else 30000
    train(args)


if __name__ == "__main__":
    main()
