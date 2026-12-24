#!/usr/bin/env python
"""Where does the offline dataset's terrain penalty come from? (2026-12-24)

check_offline_dataset.py reported rc_semantic != 0 on 44% of samples although the robot follows the recorded
walk. This draws every scene's label map (white walkable, black not, grey unknown, as eval_overhead.py) with the
driven sub-step positions coloured by that decision's terrain cost (green 0 -> red worst), and prints how big the
costs are, so we can tell "the box ahead grazes a lawn edge now and then" from "the map calls the path grass".
Login node, no GPU:
    python scripts/offline/plot_dataset_terrain.py ~/wn/outputs/offline/cql_dataset_v1.npz
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.eval.reward_map import build_label_grid          # noqa: E402
from src.eval.traversability import load_traversability   # noqa: E402

ds = Path(sys.argv[1]).expanduser()
d = np.load(ds, allow_pickle=False)
meta = json.loads(str(d["meta"]))
scenes = meta["scenes"]
cfg = meta["cfg"]
clouds = Path(cfg.get("clouds_dir") or (REPO.parent / "outputs/scene_clouds/clouds"))
trav = cfg.get("trav_path") or "config/traversability_v14_walkway.yaml"
scores = load_traversability(str(REPO / trav) if not Path(trav).is_absolute() else trav)
nontrav = scores <= 0.1
sem = d["rc_semantic"]          # per decision, env units, summed over the 8 sub-steps (semantic_weight x (score-1) ...)
sub = d["dbg_sub_xy"]           # (N, chunk, 2) driven positions
sc = d["scene"]

print(f"rc_semantic per decision: nonzero {100 * (sem < 0).mean():.1f}%   "
      f"p50 {np.percentile(sem, 50):.2f}  p75 {np.percentile(sem, 25):.2f}  p90 {np.percentile(sem, 10):.2f}  "
      f"p99 {np.percentile(sem, 1):.2f}  min {sem.min():.2f}   (0 = perfect ground; -5 per sub-step = all grass)")
print(f"decisions costing more than one full sub-step of grass (< -5): {100 * (sem < -5).mean():.1f}%")

panels = []
PPM = 18
for si, s in enumerate(scenes):
    m = sc == si
    if not m.any():
        continue
    c = np.load(clouds / f"{s}_cloud.npz")
    walk = (np.asarray(c["traj_positions"], np.float32) * np.array([1.0, -1.0, 1.0], np.float32))[:, :2]
    g = build_label_grid(c["points"], c["labels"].astype(int), nontrav, res=0.1, inflate_m=0.1,
                         inflate_classes=(10, 11, 13), walk_xy=walk)
    L = g.labels
    known = L >= 0
    nt = known & nontrav[np.clip(L, 0, len(nontrav) - 1)]
    base = np.full(L.shape + (3,), 128, np.uint8)
    base[known & ~nt] = 255
    base[nt] = 0
    img = cv2.resize(base[::-1].copy(), None, fx=PPM * g.res, fy=PPM * g.res, interpolation=cv2.INTER_NEAREST)
    H = img.shape[0]
    px = lambda xy: (int((xy[0] - g.x0) * PPM), int(H - (xy[1] - g.y0) * PPM))
    cv2.polylines(img, [np.array([px(w) for w in walk], np.int32)], False, (0, 90, 230), 1, cv2.LINE_AA)
    worst = max(1e-6, -float(np.percentile(sem[m], 1)))
    for k in np.where(m)[0]:
        t = min(1.0, -float(sem[k]) / worst)
        col = (0, int(200 * (1 - t)), int(255 * t))          # BGR: green -> red
        for p in sub[k]:
            if np.isfinite(p).all():
                cv2.circle(img, px(p), 2, col, -1)
    # crop to the walk
    pts = np.array([px(w) for w in walk])
    x0, y0 = np.maximum(pts.min(0) - 60, 0)
    x1, y1 = np.minimum(pts.max(0) + 60, [img.shape[1], img.shape[0]])
    img = np.ascontiguousarray(img[y0:y1, x0:x1])
    txt = f"{s}  nonzero {100 * (sem[m] < 0).mean():.0f}%  >1 grass step {100 * (sem[m] < -5).mean():.0f}%"
    cv2.putText(img, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    panels.append(img)

# grid of panels, 5 per row, padded to the tallest/widest
h = max(p.shape[0] for p in panels); w = max(p.shape[1] for p in panels)
pad = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, w - p.shape[1], cv2.BORDER_CONSTANT, value=(90, 90, 90)) for p in panels]
while len(pad) % 5:
    pad.append(np.full_like(pad[0], 90))
rows = [np.concatenate(pad[i:i + 5], axis=1) for i in range(0, len(pad), 5)]
out = ds.with_name(ds.stem + "_terrain.png")
cv2.imwrite(str(out), np.concatenate(rows, axis=0))
print(f"picture -> {out}  (green = no terrain cost, red = this scene's worst 1%; blue line = recorded walk)")
