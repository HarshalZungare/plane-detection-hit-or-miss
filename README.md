# Plane Detection in a Satellite Image using the Hit-or-Miss Transform (V7)

**Course:** GNR607 – Principles of Satellite Image Processing  
**Student:** Harshal Zungare (26M0306),
             Saket Singh (26M0309),
             Priyesh Ranjan Singh (26M0311),
             Mohit Govli (26M0334)

## 1. Task
1. Download a satellite image that contains airplanes.
2. Use edge detection and thresholding to make a binary version of the image.
3. Take a small window from the original image that contains one plane, and make a binary version of it **with the same procedure**.
4. Use the **Hit-or-Miss transform** to find every instance of the plane in the thresholded image.
5. Vary the threshold on the edge magnitude and note when the best result is obtained.

## 2. Files

| File | What it does |
|---|---|
| `hmt.py` | All the image processing: edges, template, Hit-or-Miss, evaluation |
| `run_all.py` | Makes every figure and the results table in `results/` |
| `gui.py` | Graphical interface |
| `output/` | Created by the GUI: all results, saved automatically |
| `Start_GUI.bat` | Double-click to open the GUI (installs libraries on first run) |
| `Make_Results.bat` | Double-click to regenerate all results |
| `data/airport.jpg` | Satellite image of an airport apron (2560 × 2560 px) |
| `data/template_crop.png` | Plane window used by `run_all.py` for the report figures |
| `data/ground_truth.csv` | Centres of the 28 planes, marked by hand (used only to score the results) |

## 3. How to run

**Easiest (Windows):** double-click **`Start_GUI.bat`**. The first time, it installs the libraries automatically, then opens the GUI. Double-click **`Make_Results.bat`** to regenerate every figure in `results/`.

**From the command line:**

```
pip install -r requirements.txt
python run_all.py      # produces all results and figures in results/
python gui.py          # opens the graphical interface
```

**Using the GUI**

The GUI always starts empty. Follow the numbered steps:

1. **Open satellite image…** – choose `data/airport.jpg` (or any other image).
2. **Select plane window (drag a box)** – zoom in with the toolbar if needed, then drag a rectangle around one plane. Detection runs automatically.
3. *(Optional)* **Open ground truth (.csv)…** – choose `data/ground_truth.csv` (only for `airport.jpg`) to get precision, recall and F1.
4. Move the **Edge threshold T** slider. The detections, binary image and template update live, and the result strip at the top shows the numbers.
5. **Vary threshold (find best T)** – tests T = 10, 12, …, 60, plots precision, recall and F1, fills the table and jumps to the best T. Needs the ground truth. Double-click a table row to view that threshold.
6. **Everything is saved automatically.** When you select a plane window, a new folder `output/<image name>_<date>_<time>/` is created. It holds:
   - `0_selected_window.png`: the plane window you selected, plus `window_position.txt` with its position in the image;
   - `1_detections_T22.png`, `2_edge_magnitude.png`, `3_binary_image_T22.png`, `4_plane_template_T22.png`: every tab, saved after each detection (one file per threshold tried);
   - `5_threshold_sweep.png` and `5_threshold_sweep.csv`: the sweep chart and table, after **Vary threshold**.

   Click **Open output folder** to open it. **Save image as…** still saves the detection picture anywhere you choose.

Colours: **green** = correct detection, **red** = false detection, **yellow circle** = plane that was missed.

## 4. Method

### 4.1 Binary image (edge detection + thresholding)
1. Convert to grayscale and apply a 5 × 5 Gaussian blur (σ = 1) to suppress noise.
2. Sobel gradients G<sub>x</sub>, G<sub>y</sub>, then edge magnitude M = √(G<sub>x</sub>² + G<sub>y</sub>²) / 4, which keeps M on a 0–255 scale.
3. Binary image: A(x, y) = 1 if M(x, y) > T, otherwise 0.

The image is first reduced by a factor of 0.345, so a plane is about 60 px wide. This keeps the computation fast, and the blur makes small details less important.

### 4.2 Plane template (same procedure)
The plane window goes through **exactly the same steps** (scale, blur, Sobel, threshold T). Then:
- A **morphological closing** (dilation then erosion, 5 × 5 disc) bridges small gaps, so pieces of the outline that the threshold broke apart (for example a wing separated from the body) join into one blob.
- The **largest connected blob** is kept. This is the plane outline; bits of tarmac and markings are dropped. Only the original edge pixels inside that blob are used, so the outline does not get thicker.
- **B1 (hit set)** is the **skeleton** of the outline: pixels that must lie on edges.
- **B2 (miss set)** is a **ring 5–8 px outside** the outline: background pixels that must *not* lie on edges.

### 4.3 Hit-or-Miss transform
The classical transform is

  A ⊛ (B1, B2) = (A ⊖ B1) ∩ (Aᶜ ⊖ B2)

so a position matches only if **every** B1 pixel is on an edge **and every** B2 pixel is on background.

**The strict version found 0 planes at every threshold** (checked with OpenCV's `MORPH_HITMISS`). Real planes differ slightly from the template in shape, shadow, size and orientation, and one wrong pixel is enough to reject a match. A **relaxed Hit-or-Miss** was therefore used:
- Hit part: at least 88% of B1 must fall on edges, with each B1 pixel allowed to be up to 2 px from an edge (hit tolerance 0.12).
- Miss part: at most 15% of B2 may fall on edges (miss tolerance 0.15).

Both counts are calculated for every pixel position at once by correlating A with B1 and with B2. With both tolerances set to 0, this is exactly the classical transform.

Planes face both left and right, so the **mirrored template** is also applied. Detections closer than 25 px are merged, keeping the one with the best score.

### 4.4 Evaluation
A detection counts as **correct** if it lies within 20 px of a hand-marked plane centre that has not already been matched.

- Precision = correct ÷ all detections
- Recall = correct ÷ 28 planes
- F1 = 2 · precision · recall ÷ (precision + recall)

## 5. Results — varying the threshold

Hit tolerance 0.12, miss tolerance 0.15. The full table is in `results/sweep.csv`.

| T | Detections | Correct | False | Missed | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 10 | 0 | 0 | 0 | 28 | – | 0.00 | 0.00 |
| 14 | 1 | 1 | 0 | 27 | 1.00 | 0.04 | 0.07 |
| 18 | 21 | 21 | 0 | 7 | 1.00 | 0.75 | 0.86 |
| **22** | **24** | **24** | **0** | **4** | **1.00** | **0.86** | **0.92** |
| 26 | 23 | 21 | 2 | 7 | 0.91 | 0.75 | 0.82 |
| 30 | 21 | 21 | 0 | 7 | 1.00 | 0.75 | 0.86 |
| 36 | 17 | 17 | 0 | 11 | 1.00 | 0.61 | 0.76 |
| 42 | 13 | 13 | 0 | 15 | 1.00 | 0.46 | 0.63 |
| 46 | 7 | 7 | 0 | 21 | 1.00 | 0.25 | 0.40 |
| 50 | 6 | 6 | 0 | 22 | 1.00 | 0.21 | 0.35 |
| 60 | 4 | 4 | 0 | 24 | 1.00 | 0.14 | 0.25 |

### ➜ The best result is at **T = 22**: 24 of the 28 planes found, no false detections (precision 1.00, recall 0.86, F1 0.92).

Note: these numbers come from `run_all.py`, which uses the saved window `data/template_crop.png`. In the GUI you drag your own window, so the exact counts and the best T can differ slightly depending on the box you draw.

Figures: `results/1_edges.png`, `2_template.png`, `3_sweep.png`, `4_best_detection.png`.

## 6. Discussion

**Three regimes of T**

| Range | What happens | Why |
|---|---|---|
| **T < 18** (too low) | Almost nothing found | Weak texture edges (tarmac, markings) become 1s. The background ring B2 fills with edges, so the *miss* condition fails. The closing also glues tarmac clutter onto the template, making it unlike any real plane. |
| **18 ≤ T ≤ 30** (good) | 21–24 planes, almost no false detections | Plane outlines are strong edges and the background is mostly clean, so both conditions hold. |
| **T > 30** (too high) | Fewer and fewer planes, but **no false detections** | The closing keeps the template complete, so it still describes a whole plane. In the big image, though, the outlines of other planes break up at high T, and a full template no longer fits them. Recall drops; precision stays 1.00. |

**Effect of the closing step (V6 vs V5).** Without closing (V5), the template at high T kept only the largest fragment, for example the body without the lower wing. That "half plane" was a weak shape that matched many non-planes, giving up to 26 false detections at T = 46. With closing, the template stays a complete plane at every T: high thresholds now fail safely (missed planes) instead of producing false alarms. The best result is unchanged: **T = 22, F1 = 0.92**.

**Why 4 planes are missed at T = 22**
- **Two planes next to the terminal pier:** the jet bridges and the building's edges fall inside the B2 ring, so the miss condition is violated. Hit-or-Miss is sensitive to clutter around the object.
- **One plane in the right-hand apron area:** a smaller aircraft in a cluttered service area; the template only handles one size.
- **One plane on the far right, on the taxiway:** it points in a different direction. Only the original and mirrored templates are used, so the method has no general rotation invariance.

**Limitations and possible improvements**
- Add rotated templates (for example every 15°) and several scales to find the missed planes.
- The tolerances were tuned on the same image, so the scores are somewhat optimistic. A second airport image would give a fairer test.
- The window plane is one of the 28 planes, so it is always found.

## 7. Conclusion
A Sobel edge map, thresholded and matched with a relaxed Hit-or-Miss transform (skeleton as the hit set, background ring as the miss set), detects the planes reliably. The best threshold on the edge magnitude is **T = 22** (F1 = 0.92, no false detections), and good results hold for any T between about 18 and 30. Thresholds that are too low fill the background with edges; thresholds that are too high break up the plane outlines in the image, so planes are missed.
