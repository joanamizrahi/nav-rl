"""2026-12-27: the batched live path (defer_render) must give the policy the SAME 3-frame stack as evaluation (renders
every sub-move): [t-2, t-1, t] decision views, and an episode must start from its own spawn view. Before the fix the
newest view was one decision old in training. Run: python tests/test_frame_stack_deferred.py"""
import sys, ast, numpy as np
from types import SimpleNamespace
src = open("/Users/joanamizrahi/code/nav-rl/src/env/scene_env.py").read()
tree = ast.parse(src)
fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_obs")
ns = {"np": np}; exec(compile(ast.Module([fn], []), "obs", "exec"), ns)
class SceneEnv: _obs = ns["_obs"]
def run(K, defer):
    e = SceneEnv(); e.cfg = SimpleNamespace(obs_frame_stack=3, obs_frame_stride=K, goal_noise_std=0.0, obs_out_hw=None)
    e._scene_id, e._mirrored = "s", False; e._goal_in_robot_frame = lambda: np.array([5.0, 0, 0], np.float32)
    fr = lambda v: np.full((2, 2, 3), v, np.uint8); seen = lambda o: [int(o["rgb"][0, 0, 3 * i]) for i in range(3)]
    out = []
    for ep in range(2):
        e._rgb_hist, e._rgb_hist_key, e._steps = None, None, 0
        if defer:
            e._last_rgb = fr(99); e._obs()               # reset's _obs with the stale previous frame
            e._last_rgb = fr(100 * ep); o = e._obs()     # injected spawn render, same step
        else:
            e._last_rgb = fr(100 * ep); o = e._obs()
        out.append(("reset", seen(o)))
        for d in range(1, 4):
            for i in range(1, K + 1):
                e._steps += 1
                if not defer:                            # eval path renders every sub-move: frame id = decision + i/K
                    e._last_rgb = fr(100 * ep + 10 * d + i if i < K else 100 * ep + d)
                o = e._obs()
            if defer:
                e._last_rgb = fr(100 * ep + d); o = e._obs()
            out.append((f"dec{d}", seen(o)))
    return out
for K in (8, 4):
    t, v = run(K, True), run(K, False)
    print(f"K={K} TRAIN :", t); print(f"K={K} EVAL  :", v); print("   identical:", [a[1] for a in t] == [a[1] for a in v])
    assert [a[1] for a in t] == [a[1] for a in v], "training stack differs from evaluation stack"
    assert t[1][1] == [0, 0, 1] and t[4][1] == [100, 100, 100], "newest view stale or episode starts from old frame"
print("OK")
