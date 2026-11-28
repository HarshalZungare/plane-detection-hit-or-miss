"""
hmt.py - all the image-processing steps of the project in one place.

    1. edge_binary()    : grayscale -> blur -> Sobel edge magnitude -> threshold T
    2. make_template()  : same procedure on the plane window -> B1 (hit) and B2 (miss)
    3. hit_or_miss()    : relaxed Hit-or-Miss transform -> plane positions
    4. find_planes()    : steps 1-3 together (+ mirrored template, duplicate removal)
    5. evaluate()       : compare detections with hand-marked planes
"""
import cv2
import numpy as np
from skimage.morphology import skeletonize


# ---------------------------------------------------------------- 1. edges
def edge_magnitude(img):
    """Colour image -> Sobel gradient magnitude on a 0-255 scale."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.0)          # remove noise first
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return np.clip(np.hypot(gx, gy) / 4, 0, 255)


def edge_binary(img, T):
    """Binary edge image: 1 where edge magnitude > T, else 0."""
    return (edge_magnitude(img) > T).astype(np.uint8)


# ---------------------------------------------------------------- 2. template
def make_template(crop, T, ring_in=5, ring_out=8, close_size=5):
    """
    Binary plane window -> structuring elements for Hit-or-Miss.
    Small gaps in the outline are first closed so the whole plane is kept.
      B1 (hit)  : skeleton of the plane outline  -> must lie on edges
      B2 (miss) : ring of background around it   -> must NOT lie on edges
    Returns (outline, B1, B2) or None if the threshold leaves no plane.
    """
    binary = edge_binary(crop, T)

    # At high T the plane outline breaks into pieces (e.g. a wing separates from
    # the body). A morphological CLOSING (dilate then erode) bridges these small
    # gaps, so all the pieces of the plane form one blob.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    joined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    if n < 2:
        return None
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])   # the plane = largest blob
    # keep the ORIGINAL edge pixels that belong to the plane blob
    outline = (binary * (labels == biggest)).astype(np.uint8)

    x, y, w, h = cv2.boundingRect(outline)                  # cut to the plane, then
    outline = outline[y:y + h, x:x + w]                     # pad so the ring fits
    outline = cv2.copyMakeBorder(outline, ring_out, ring_out, ring_out, ring_out,
                                 cv2.BORDER_CONSTANT, value=0)

    B1 = skeletonize(outline > 0)
    dist = cv2.distanceTransform((outline == 0).astype(np.uint8), cv2.DIST_L2, 3)
    B2 = (dist >= ring_in) & (dist <= ring_out)
    if B1.sum() < 30 or B2.sum() < 30:
        return None
    return outline, B1, B2


# ---------------------------------------------------------------- 3. hit-or-miss
def hit_or_miss(A, B1, B2, hit_tol=0.12, miss_tol=0.15, slack=2):
    """
    Relaxed Hit-or-Miss transform.
    The classic HMT needs ALL of B1 on edges and NONE of B2 on edges. Real images
    are never that clean, so we allow:
        - up to hit_tol  of the B1 pixels to miss an edge
        - up to miss_tol of the B2 pixels to touch an edge
        - each B1 pixel may be up to `slack` px away from an edge
    Returns a list of (x, y, score), one per detected plane.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * slack + 1, 2 * slack + 1))
    A_near = cv2.dilate(A, k).astype(np.float32)
    A = A.astype(np.float32)

    # count, for every position, how many B1 / B2 pixels fall on edges
    hits = cv2.filter2D(A_near, -1, B1.astype(np.float32), borderType=cv2.BORDER_CONSTANT)
    bad = cv2.filter2D(A, -1, B2.astype(np.float32), borderType=cv2.BORDER_CONSTANT)
    hit_frac, bad_frac = hits / B1.sum(), bad / B2.sum()

    match = (hit_frac >= 1 - hit_tol - 1e-6) & (bad_frac <= miss_tol + 1e-6)
    score = hit_frac - bad_frac

    # each connected group of matching pixels = one plane; keep its best pixel
    n, labels = cv2.connectedComponents(match.astype(np.uint8), connectivity=8)
    found = []
    for i in range(1, n):
        ys, xs = np.nonzero(labels == i)
        j = np.argmax(score[ys, xs])
        found.append((int(xs[j]), int(ys[j]), float(score[ys[j], xs[j]])))
    return found


def remove_duplicates(dets, radius=25):
    """Keep only the best detection within `radius` pixels."""
    kept = []
    for d in sorted(dets, key=lambda d: -d[2]):
        if all((d[0] - k[0]) ** 2 + (d[1] - k[1]) ** 2 > radius ** 2 for k in kept):
            kept.append(d)
    return kept


# ---------------------------------------------------------------- 4. full pipeline
def find_planes(img, crop, T, scale=0.345, hit_tol=0.12, miss_tol=0.15, mirror=True):
    """
    Downscale image and window (plane ~60 px wide), threshold both with the same T,
    run Hit-or-Miss. Returns dict, or None if the template is unusable at this T.
    """
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    crop_s = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    A = edge_binary(small, T)
    tmpl = make_template(crop_s, T)
    if tmpl is None:
        return None
    outline, B1, B2 = tmpl

    dets = hit_or_miss(A, B1, B2, hit_tol, miss_tol)
    if mirror:   # planes parked facing the other way
        dets += hit_or_miss(A, B1[:, ::-1].copy(), B2[:, ::-1].copy(), hit_tol, miss_tol)

    return dict(small=small, A=A, outline=outline, B1=B1, B2=B2,
                dets=remove_duplicates(dets), scale=scale)


# ---------------------------------------------------------------- 5. evaluation
def evaluate(dets, gt, radius=20):
    """
    gt: (N, 2) plane centres in the SAME (downscaled) coordinates as dets.
    Returns dict with TP/FP lists, missed indices, precision, recall, F1.
    """
    used, tp, fp = set(), [], []
    for x, y, _ in dets:
        d = np.hypot(gt[:, 0] - x, gt[:, 1] - y)
        j = int(np.argmin(d))
        if d[j] <= radius and j not in used:
            used.add(j); tp.append((x, y))
        else:
            fp.append((x, y))
    p = len(tp) / len(dets) if dets else 0.0
    r = len(tp) / len(gt)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    missed = [i for i in range(len(gt)) if i not in used]
    return dict(tp=tp, fp=fp, missed=missed, precision=p, recall=r, f1=f1)


def draw(res, gt=None, ev=None):
    """RGB picture with boxes: green = correct, red = false, yellow = missed."""
    vis = cv2.cvtColor(res["small"], cv2.COLOR_BGR2RGB)
    h, w = res["outline"].shape
    if ev is None:
        boxes = [((x, y), (0, 150, 255)) for x, y, _ in res["dets"]]
    else:
        boxes = [(p, (0, 200, 0)) for p in ev["tp"]] + [(p, (255, 0, 0)) for p in ev["fp"]]
        for i in ev["missed"]:
            cv2.circle(vis, (int(gt[i, 0]), int(gt[i, 1])), 14, (255, 200, 0), 3)
    for (x, y), c in boxes:
        cv2.rectangle(vis, (x - w // 2, y - h // 2), (x + w // 2, y + h // 2), c, 2)
    return vis


def template_picture(outline, B1, B2):
    """Grey = outline, white = B1 (hit), red = B2 (miss)."""
    vis = np.zeros((*outline.shape, 3), np.uint8)
    vis[outline > 0] = (90, 90, 90)
    vis[B2] = (220, 60, 60)
    vis[B1] = (255, 255, 255)
    return vis


def load_gt(path):
    """Hand-marked plane centres (original-image pixels) from a CSV with x,y."""
    return np.loadtxt(path, delimiter=",", skiprows=1).reshape(-1, 2)
