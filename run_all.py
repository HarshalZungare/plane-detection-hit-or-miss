"""
run_all.py - produces every result for the report in one go.

    python run_all.py

Outputs (in results/):
    1_edges.png          original, edge magnitude, binary at several T
    2_template.png       plane window, its binary version, B1 / B2
    3_sweep.png          true / false detections and precision / recall / F1 vs T
    4_best_detection.png detections at the best threshold
    sweep.csv            the numbers behind 3_sweep.png
"""
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import hmt

HERE = Path(__file__).parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

img = cv2.imread(str(HERE / "data" / "airport.jpg"))
crop = cv2.imread(str(HERE / "data" / "template_crop.png"))
gt_full = hmt.load_gt(HERE / "data" / "ground_truth.csv")
SCALE = 0.345
gt = gt_full * SCALE
rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

# ---------- 1. edge detection + thresholding of the full image
small = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
fig, ax = plt.subplots(2, 3, figsize=(15, 10))
ax = ax.ravel()
ax[0].imshow(rgb(small)); ax[0].set_title("Original")
ax[1].imshow(hmt.edge_magnitude(small), cmap="gray"); ax[1].set_title("Sobel edge magnitude")
for a, T in zip(ax[2:], [10, 22, 36, 50]):
    a.imshow(hmt.edge_binary(small, T), cmap="gray"); a.set_title(f"Binary, T = {T}")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "1_edges.png", dpi=120); plt.close()

# ---------- 2. same procedure on the plane window
crop_s = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
outline, B1, B2 = hmt.make_template(crop_s, 22)
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(rgb(crop)); ax[0].set_title("Plane window")
ax[1].imshow(hmt.edge_binary(crop_s, 22), cmap="gray"); ax[1].set_title("Binary window, T = 22")
ax[2].imshow(hmt.template_picture(outline, B1, B2)); ax[2].set_title("B1 hit (white), B2 miss (red)")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "2_template.png", dpi=120); plt.close()

# ---------- 3. vary the threshold
rows = []
print(" T   detections  TP  FP  missed  precision  recall    F1")
for T in range(10, 62, 2):
    res = hmt.find_planes(img, crop, T, SCALE)
    if res is None:
        rows.append([T, 0, 0, 0, len(gt), 0, 0, 0])
        print(f"{T:2d}   template unusable (too few edge pixels)")
        continue
    ev = hmt.evaluate(res["dets"], gt)
    rows.append([T, len(res["dets"]), len(ev["tp"]), len(ev["fp"]), len(ev["missed"]),
                 ev["precision"], ev["recall"], ev["f1"]])
    print(f"{T:2d}   {len(res['dets']):10d} {len(ev['tp']):3d} {len(ev['fp']):3d} "
          f"{len(ev['missed']):6d}   {ev['precision']:8.2f} {ev['recall']:7.2f} {ev['f1']:5.2f}")

best = max(rows, key=lambda r: (round(r[7], 6), -r[3]))
best_T = best[0]
print(f"\nBest threshold T = {best_T}: F1 = {best[7]:.3f}, "
      f"precision = {best[5]:.2f}, recall = {best[6]:.2f}")

with open(OUT / "sweep.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["T", "detections", "TP", "FP", "missed", "precision", "recall", "F1"])
    w.writerows([r[:5] + [f"{v:.3f}" for v in r[5:]] for r in rows])

Ts = [r[0] for r in rows]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(Ts, [r[2] for r in rows], "g-o", ms=4, label="correct")
ax[0].plot(Ts, [r[3] for r in rows], "r-o", ms=4, label="false")
ax[0].axhline(len(gt), color="gray", ls="--", label=f"planes in image ({len(gt)})")
ax[0].set_ylabel("count")
for i, name in [(5, "precision"), (6, "recall"), (7, "F1")]:
    ax[1].plot(Ts, [r[i] for r in rows], "-o", ms=4, label=name)
for a in ax:
    a.axvline(best_T, color="k", ls=":")
    a.set_xlabel("edge-magnitude threshold T"); a.grid(alpha=0.3); a.legend()
ax[1].set_title(f"Best T = {best_T}")
plt.tight_layout(); plt.savefig(OUT / "3_sweep.png", dpi=120); plt.close()

# ---------- 4. detections at the best threshold
res = hmt.find_planes(img, crop, best_T, SCALE)
ev = hmt.evaluate(res["dets"], gt)
plt.figure(figsize=(9, 9))
plt.imshow(hmt.draw(res, gt, ev))
plt.title(f"T = {best_T}: {len(ev['tp'])} correct (green), {len(ev['fp'])} false (red), "
          f"{len(ev['missed'])} missed (yellow)")
plt.axis("off"); plt.tight_layout()
plt.savefig(OUT / "4_best_detection.png", dpi=120); plt.close()
print("Figures saved in", OUT)
