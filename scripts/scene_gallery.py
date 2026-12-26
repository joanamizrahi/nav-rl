#!/usr/bin/env python
"""What do the scenes LOOK like? (2026-12-26) One row per scene: recording frames 0, 20, 40, 60, 80 with the frame
number burned in -- the same numbers as on the overhead maps (scripts/check_training_scenes.py, eval_overhead.py), so a
map position can be matched to the camera view. Training scenes first, then the held-out evaluation scenes.

Login node, no GPU:
    python scripts/scene_gallery.py            -> ~/wn/outputs/pics/scene_gallery.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLIPS = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "wn/data/campus_clips"
train = next(l.split("=", 1)[1].strip().strip('"').split() for l in open(REPO / "configs/arms/scenes_campus10.env")
             if l.startswith("SCENES_LIST="))
held_out = ["quad2_04", "quad1_09"]
FRAMES = [0, 20, 40, 60, 80]
W, H = 336, 200                                    # per-frame thumbnail (keeps the 560x336 aspect roughly)

rows = []
for s in train + held_out:
    p = CLIPS / f"{s}.mp4"
    if not p.exists():
        print(f"missing clip: {p}"); continue
    cap = cv2.VideoCapture(str(p)); fr = []
    while True:
        ok, x = cap.read()
        if not ok:
            break
        fr.append(x)
    tiles = []
    for f in FRAMES:
        t = cv2.resize(fr[min(f, len(fr) - 1)], (W, H), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"frame {f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, f"frame {f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    lab = np.full((H, 190, 3), 245, np.uint8)
    tag = "TRAINING" if s in train else "HELD OUT (eval)"
    cv2.putText(lab, s, (8, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(lab, tag, (8, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200) if s in held_out else (0, 120, 0), 1,
                cv2.LINE_AA)
    cv2.putText(lab, f"{len(fr)} frames", (8, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1, cv2.LINE_AA)
    rows.append(np.hstack([lab] + tiles))
    rows.append(np.full((6, rows[-1].shape[1], 3), 255, np.uint8))
out = Path.home() / "wn/outputs/pics/scene_gallery.png"; out.parent.mkdir(parents=True, exist_ok=True)
ok = cv2.imwrite(str(out), np.vstack(rows))
print(("wrote " if ok else "FAILED to write ") + str(out))
