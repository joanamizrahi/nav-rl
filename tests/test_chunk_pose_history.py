"""2026-12-27: in the batched live path the world model must be conditioned on the robot's REAL recent path, as in
evaluation (which renders after every move). Before the fix only one pose per decision reached the history, and a
decision that moved > 0.5 m wiped it (jump rule), so the frame came from an invented walk-in. This drives
LiveVecEnv._render_and_inject with a stand-in backend that uses the REAL push_history / _robot_hist code.
Run: python tests/test_chunk_pose_history.py"""
import sys, types
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# stub the heavy modules vec_live_env imports at module level, if any
src = open(Path(__file__).resolve().parents[1] / "src/env/vec_live_env.py").read()
import ast
tree = ast.parse(src)
cls = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
fns = [f for f in cls["BatchedLiveDiffusedBackend"].body if isinstance(f, ast.FunctionDef) and f.name in ("push_history", "_robot_hist")]
inj = [f for f in cls["LiveVecEnv"].body if isinstance(f, ast.FunctionDef) and f.name == "_render_and_inject"][0]
live = types.ModuleType("src.env.live_backend")
live.INTERP_PATH_LEN = 16
live.cold_history = lambda pose, scene, k: [("COLD", tuple(pose[:2, 3].round(2)))] * 0 + [pose.copy() for _ in range(k)]
live.respace_history = lambda h, s, k: h
for _pk in ("src", "src.env"):
    _m = types.ModuleType(_pk); _m.__path__ = []; sys.modules[_pk] = _m
sys.modules["src.env.live_backend"] = live
ns = {"np": np, "__name__": "src.env.vec_live_env", "__package__": "src.env"}
exec(compile(ast.Module(fns, []), "b", "exec"), ns)
B = type("B", (), {k: ns[k] for k in ("push_history", "_robot_hist") if k in ns})
class Backend(B):
    def __init__(s):
        s._hists, s.hist_jump_m, s.live_frames, s._current_scene_id = {}, 0.5, 5, "s"
        s._calib = {"s": types.SimpleNamespace(scale=1.0)}; s._cache = {"s": {}}; s.interp_history = False
        s.hist_resets_jump = 0; s.rendered_hists = []
    def _pose_nav_to_recon(s, P): return P.astype(np.float32), None
    def render_batch(s, items):
        out = []
        for i, P in items:
            h = s._robot_hist(i, P.astype(np.float32)); s.rendered_hists.append([round(float(x[0, 3]), 2) for x in h])
            out.append((np.zeros((2, 2, 3), np.uint8), np.eye(3), np.eye(4), None))
        return out
# _render_and_inject: keep only the part up to render_batch (the rest needs the real env)
body = []
for st in inj.body:
    body.append(st)
    if "render_batch" in ast.unparse(st):
        break
inj.body = body + [ast.parse("return results").body[0]]
ns2 = {"np": np}; exec(compile(ast.Module([inj], []), "v", "exec"), ns2)
class Env: pass
class Vec: _render_and_inject = ns2["_render_and_inject"]
def pose(x): P = np.eye(4); P[0, 3] = x; return P
ok = True
for K in (8, 4):
    be, e, v = Backend(), Env(), Vec(); v.backend, v.envs = be, [e]
    e._robot_pose_world = pose(0.0); v._render_and_inject([0])            # spawn render (cold history)
    x = 0.0
    for d in range(3):                                                     # full-throttle decisions: 0.25 m per move
        e._chunk_pose_mats = []
        for i in range(K):
            x += 0.25; e._robot_pose_world = pose(x); e._chunk_pose_mats.append(pose(x))
        v._render_and_inject([0])
    last = be.rendered_hists[-1]
    want = [round(x - 0.25 * j, 2) for j in range(4, -1, -1)]              # eval: the last 5 moves, 0.25 m apart
    print(f"K={K}: history at the last render {last}  eval would use {want}  jump resets {be.hist_resets_jump}")
    ok &= (last == want and be.hist_resets_jump == 0)
assert ok, "generator history differs from eval"
print("OK")
