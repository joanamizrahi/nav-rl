#!/usr/bin/env python
"""What does each TRAINING scene ask of the policy? (2026-12-26, before the last GPU hours)

The far lawn corner (quad2_00, goal 55: 8.1 m straight, 13.6 m along the walk) is 0/16 for every 3-frame/8-move
policy, and quad2_00 is itself a training scene. Question: how often does training present a goal whose straight line
is blocked by non-walkable ground (so the policy must first move AWAY from the goal / along the walkway)?

For every scene in configs/arms/scenes_campus10.env, every spawn frame of the arm's spawn list and every later walk
frame whose straight-line distance is 2-10 m (the curriculum range):
  blocked   the straight spawn->goal line crosses a non-walkable cell of the recording's label map
            (same map as eval_overhead.py: white walkable, black non-walkable, grey unknown)
  detour    walkable-path distance / straight distance (Dijkstra on the walkable cells, 0.2 m grid)
Prints per scene and per distance band the share of blocked pairs and of pairs with detour >= 1.3, and draws each map
with the walk and the blocked 6-10 m pairs (red). Login node, no GPU:
    python scripts/check_training_scenes.py ~/wn/outputs/<a run>/env_config.json   -> ~/wn/outputs/pics/training_scenes.png

2026-12-27 (Joana: "not enough grass in the training scenes"): add --all to scan EVERY scene that has a cloud in the
clouds dir, not just the 10 training scenes. Each row is tagged TRAIN / EVAL (used by configs/eval_scenes.env) /
spare, and gets two grass numbers: grass% = share of the mapped ground that is grass, and grassblk% = share of the
5-10 m pairs whose straight line crosses >= 0.6 m of GRASS (a lawn corner). Grass is drawn green in the picture.
    python scripts/check_training_scenes.py ~/wn/outputs/<a run>/env_config.json --all
        -> ~/wn/outputs/pics/all_scenes_grass.png
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.eval.reward_map import build_label_grid          # noqa: E402
from src.eval.traversability import load_traversability   # noqa: E402

ALL = "--all" in sys.argv
_args = [a for a in sys.argv[1:] if a != "--all"]
cfg = json.load(open(Path(_args[0]).expanduser())) if _args else {}
train_scenes = next(l.split("=", 1)[1].strip().strip('"').split() for l in open(REPO / "configs/arms/scenes_campus10.env")
                    if l.startswith("SCENES_LIST="))
# scenes the evals use (first column, or the SCENE= a variant row points at) -- never move these into training
eval_scenes = set()
for l in open(REPO / "configs/eval_scenes.env"):
    t = l.split()
    if not t or t[0].startswith("#") or "=" in t[0] or '"' in t[0]:
        continue
    real = next((x.split("=", 1)[1] for x in t if x.startswith("SCENE=")), None)
    eval_scenes.add(real or t[0])
eval_scenes |= {"quad2_04", "quad1_09", "sequoia1_10", "packard1_15", "packard1_16", "quad2_01", "packard1_11"}
GRASS = 3                                             # class id of grass in config/traversability_v14_walkway.yaml
spawn_map = {}
for part in str(cfg.get("spawn_frames", "")).split(";"):
    if ":" in part:
        s, fr = part.split(":", 1)
        spawn_map[s] = [int(v) for v in fr.split(",") if v.strip()]
clouds = Path(cfg.get("clouds_dir") or Path.home() / "wn/outputs/scene_clouds/clouds")
if ALL:
    scenes = sorted(p.name[:-len("_cloud.npz")] for p in clouds.glob("*_cloud.npz"))
    scenes = [s for s in scenes if s in train_scenes] + [s for s in scenes if s not in train_scenes]
else:
    scenes = train_scenes
tag_of = lambda s: "TRAIN" if s in train_scenes else ("EVAL" if s in eval_scenes else "spare")
trav = cfg.get("trav_path") or "config/traversability_v14_walkway.yaml"
scores = load_traversability(str(REPO / trav) if not Path(trav).is_absolute() else trav)
nontrav = scores <= 0.1
RES = 0.2
BANDS = [(2, 5), (5, 8), (8, 10)]


def graph_of(walkable):
    """8-connected graph over the walkable cells (edge length in metres) + the cell -> node index map."""
    H, W = walkable.shape
    idx = -np.ones((H, W), np.int64); ys, xs = np.nonzero(walkable); idx[ys, xs] = np.arange(len(ys))
    rows, cols, w = [], [], []
    for dy, dx, c in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5)):
        ny, nx = ys + dy, xs + dx
        ok = (ny < H) & (nx >= 0) & (nx < W)
        ok[ok] = walkable[ny[ok], nx[ok]]
        a, b = idx[ys[ok], xs[ok]], idx[ny[ok], nx[ok]]
        rows += [a, b]; cols += [b, a]; w += [np.full(len(a), c * RES)] * 2
    n = len(ys)
    return csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)), idx


panels, total = [], {b: [0, 0, 0] for b in BANDS}
print(f"{'scene':14s} " + "  ".join(f"{a}-{b} m: n / blocked% / detour>=1.3%" for a, b in BANDS)
      + "   tag    grass%  grassblk%(5-10m)")
grass_rows = []
for s in scenes:
    c = np.load(clouds / f"{s}_cloud.npz")
    walk = (np.asarray(c["traj_positions"], np.float32) * np.array([1.0, -1.0, 1.0], np.float32))[:, :2]
    g = build_label_grid(c["points"], c["labels"].astype(int), nontrav, res=RES, inflate_m=0.1,
                         inflate_classes=(10, 11, 13), walk_xy=walk)
    L = g.labels; known = L >= 0
    nt = known & nontrav[np.clip(L, 0, len(nontrav) - 1)]
    walkable = known & ~nt
    grass = known & (L == GRASS)
    grass_pct = 100.0 * grass.sum() / max(1, known.sum())
    gb = [0, 0]                                       # 5-10 m pairs: [n, straight line crosses >= 0.6 m of grass]
    G, idx = graph_of(walkable)
    cell = lambda p: (int((p[1] - g.y0) / RES), int((p[0] - g.x0) / RES))
    spawns = [f for f in spawn_map.get(s, range(5, 61)) if f < len(walk)]
    goals = list(range(len(walk)))
    gcells = []
    for f in goals:
        r, q = cell(walk[f]); gcells.append(idx[r, q] if 0 <= r < L.shape[0] and 0 <= q < L.shape[1] else -1)
    valid = [i for i, v in enumerate(gcells) if v >= 0]
    D = dijkstra(G, indices=[gcells[i] for i in valid]) if valid else None
    row = {b: [0, 0, 0] for b in BANDS}; blocked_lines = []
    for sf in spawns:
        rs, qs = cell(walk[sf])
        if not (0 <= rs < L.shape[0] and 0 <= qs < L.shape[1]) or idx[rs, qs] < 0:
            continue
        for k, gf in enumerate(valid):
            if gf <= sf:
                continue
            d = float(np.linalg.norm(walk[gf] - walk[sf]))
            band = next((b for b in BANDS if b[0] <= d < b[1]), None)
            if band is None:
                continue
            t = np.linspace(0, 1, max(2, int(d / 0.05)))
            pts = walk[sf][None] + t[:, None] * (walk[gf] - walk[sf])[None]
            rr = ((pts[:, 1] - g.y0) / RES).astype(int).clip(0, L.shape[0] - 1)
            qq = ((pts[:, 0] - g.x0) / RES).astype(int).clip(0, L.shape[1] - 1)
            # blocked = the line runs through >= 0.6 m of non-walkable ground (single noise specks do not count)
            blk = float(nt[rr, qq].sum()) * 0.05 >= 0.6
            geo = D[k, idx[rs, qs]] if D is not None else np.inf
            det = geo / d if np.isfinite(geo) else np.inf
            row[band][0] += 1; row[band][1] += blk; row[band][2] += det >= 1.3
            if d >= 5:
                gb[0] += 1; gb[1] += float(grass[rr, qq].sum()) * 0.05 >= 0.6
            if s == "quad2_00" and sf == 8 and gf == 55:     # the far-corner eval pair: known answer (8.1 m / 13.6 m walk)
                print(f"  CHECK quad2_00 spawn 8 -> goal 55: straight {d:.2f} m, walkable path {geo:.2f} m, ratio {det:.2f}, "
                      f"non-walkable along the line {nt[rr, qq].sum() * 0.05:.2f} m, spawn cell walkable "
                      f"{bool(walkable[rs, qs])}, goal cell walkable {bool(walkable[cell(walk[gf])])}")
            if blk and d >= 6:
                blocked_lines.append((walk[sf], walk[gf]))
    for b in BANDS:
        for i in range(3):
            total[b][i] += row[b][i]
    print(f"{s:14s} " + "  ".join(f"{row[b][0]:5d} / {100 * row[b][1] / max(1, row[b][0]):5.1f}% / "
                                 f"{100 * row[b][2] / max(1, row[b][0]):5.1f}%       " for b in BANDS)
          + f"   {tag_of(s):5s}  {grass_pct:5.1f}   {100 * gb[1] / max(1, gb[0]):5.1f}")
    grass_rows.append((s, tag_of(s), grass_pct, 100 * gb[1] / max(1, gb[0]), gb[0]))
    # picture
    PPM = 12
    base = np.full(L.shape + (3,), 128, np.uint8); base[walkable] = 255; base[nt] = 0; base[grass] = (60, 170, 60)
    img = cv2.resize(base[::-1].copy(), None, fx=PPM * RES, fy=PPM * RES, interpolation=cv2.INTER_NEAREST)
    H = img.shape[0]
    px = lambda p: (int((p[0] - g.x0) * PPM), int(H - (p[1] - g.y0) * PPM))
    for a, b in blocked_lines[::max(1, len(blocked_lines) // 150)]:
        cv2.line(img, px(a), px(b), (60, 60, 255), 1, cv2.LINE_AA)
    cv2.polylines(img, [np.array([px(w) for w in walk], np.int32)], False, (0, 120, 255), 2, cv2.LINE_AA)
    for f in range(0, len(walk), 10):
        cv2.putText(img, str(f), px(walk[f]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 0, 0), 1, cv2.LINE_AA)
    pts = np.array([px(w) for w in walk]); x0, y0 = np.maximum(pts.min(0) - 80, 0)
    x1, y1 = np.minimum(pts.max(0) + 80, [img.shape[1], img.shape[0]])
    img = np.ascontiguousarray(img[y0:y1, x0:x1])
    n8 = row[(8, 10)][0]
    txt = (f"{s} [{tag_of(s)}]  grass {grass_pct:.0f}%  lawn-blocked 5-10m {100 * gb[1] / max(1, gb[0]):.0f}%" if ALL
           else f"{s}  blocked 8-10m: {100 * row[(8, 10)][1] / max(1, n8):.0f}% of {n8}")
    cv2.putText(img, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    panels.append(img)

print(f"{'ALL':14s} " + "  ".join(f"{total[b][0]:5d} / {100 * total[b][1] / max(1, total[b][0]):5.1f}% / "
                                 f"{100 * total[b][2] / max(1, total[b][0]):5.1f}%       " for b in BANDS))
h = max(p.shape[0] for p in panels); w = max(p.shape[1] for p in panels)
pad = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, w - p.shape[1], cv2.BORDER_CONSTANT, value=(90, 90, 90)) for p in panels]
while len(pad) % 5:
    pad.append(np.full_like(pad[0], 90))
if ALL:
    print("\nLAWN-CORNER CANDIDATES (spare scenes, sorted by lawn-blocked 5-10 m pairs; EVAL scenes must stay out):")
    for s, t, gp, gbp, n in sorted([r for r in grass_rows if r[1] == "spare"], key=lambda r: -r[3]):
        print(f"  {s:14s} grass {gp:5.1f}%   lawn-blocked {gbp:5.1f}% of {n} pairs")
    print("for comparison, TRAIN:", "  ".join(f"{s} {gbp:.0f}%" for s, t, gp, gbp, n in grass_rows if t == "TRAIN"))
out = Path.home() / ("wn/outputs/pics/all_scenes_grass.png" if ALL else "wn/outputs/pics/training_scenes.png"); out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out), np.concatenate([np.concatenate(pad[i:i + 5], 1) for i in range(0, len(pad), 5)], 0))
print(f"picture -> {out}   (orange = recorded walk, frame numbers every 10; red = spawn->goal lines 6-10 m that cross "
      f"non-walkable ground, a sample)")
