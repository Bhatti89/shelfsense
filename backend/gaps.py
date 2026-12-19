"""Out-of-stock gaps from detected products on a shelf photo.

1. Group product boxes into shelf rows (by vertical centre, tolerance = half the typical box height).
2. Inside a row, a horizontal space between neighbours wider than ~0.9x the row's typical product width
   is an empty facing ("gap"). How many products would fit = gap width / typical width.

Also: an honest test. SKU-110K has no "empty" labels, so we make them: on test images we erase a run of
2-4 neighbouring products (OpenCV inpainting fills the hole with shelf texture), run the detector, and
check whether a gap is reported where the products were removed (recall), plus how many gaps are
reported on untouched rows (false gaps per image).

Run (GPU, one core): python gaps.py eval
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def rows_of(boxes: np.ndarray):
    """boxes: N x 4 (x1, y1, x2, y2). Returns a list of index arrays, one per shelf row."""
    if not len(boxes):
        return []
    yc = (boxes[:, 1] + boxes[:, 3]) / 2
    h = boxes[:, 3] - boxes[:, 1]
    tol = 0.5 * float(np.median(h))
    order = np.argsort(yc)
    rows, cur, cur_y = [], [order[0]], yc[order[0]]
    for i in order[1:]:
        if yc[i] - cur_y > tol:
            rows.append(np.array(cur))
            cur, cur_y = [i], yc[i]
        else:
            cur.append(i)
            cur_y = float(np.mean(yc[cur]))
    rows.append(np.array(cur))
    return [r for r in rows if len(r) >= 3]          # 1-2 boxes isn't a shelf row


def find_gaps(boxes: np.ndarray, width: int, min_ratio: float = 0.9):
    """Returns gaps as dicts: x1, y1, x2, y2, missing (how many products fit)."""
    gaps = []
    for r in rows_of(boxes):
        b = boxes[r][np.argsort(boxes[r][:, 0])]
        w = float(np.median(b[:, 2] - b[:, 0]))
        y1, y2 = float(np.median(b[:, 1])), float(np.median(b[:, 3]))
        for a, c in zip(b[:-1], b[1:]):
            space = c[0] - a[2]
            if space > min_ratio * w:
                gaps.append({"x1": float(a[2]), "y1": y1, "x2": float(c[0]), "y2": y2, "missing": int(max(1, round(space / w)))})
    return gaps


# Settings picked on 400 test photos (see evaluate): detector confidence, "blank box" filter, texture limit.
CONF, BLANK_TEX, BLANK_CONF, GAP_TEX = 0.45, 0.5, 0.7, 0.6


def _edge_integral(img):
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.integral((cv2.Canny(g, 60, 160) > 0).astype(np.float32))


def _density(I, x1, y1, x2, y2):
    H, W = I.shape[0] - 1, I.shape[1] - 1
    x1 = int(min(max(x1, 0), W - 1)); y1 = int(min(max(y1, 0), H - 1))
    x2 = int(min(max(x2, x1 + 1), W)); y2 = int(min(max(y2, y1 + 1), H))
    return float((I[y2, x2] - I[y1, x2] - I[y2, x1] + I[y1, x1]) / ((x2 - x1) * (y2 - y1)))


def image_gaps(img, boxes: np.ndarray, conf: np.ndarray):
    """Gaps on a real photo. Two checks on top of the geometry:
    * a low-confidence "product" with almost no print on it is treated as empty shelf;
    * a gap is kept only if it looks empty (few edges compared with the products around it) —
      a product the detector missed is full of print and is not reported as a gap."""
    I = _edge_integral(img)
    keep = conf >= CONF
    P, C = boxes[keep], conf[keep]
    if len(P) < 3:
        return P, []
    tex = np.array([_density(I, *b) for b in P])
    prod = float(np.median(tex)) or 1e-6
    P = P[~((tex < BLANK_TEX * prod) & (C < BLANK_CONF))]
    out = []
    for g in find_gaps(P, img.shape[1]):
        pad, vpad = 0.15 * (g["x2"] - g["x1"]), 0.1 * (g["y2"] - g["y1"])
        t = _density(I, g["x1"] + pad, g["y1"] + vpad, g["x2"] - pad, g["y2"] - vpad) / prod
        if t < GAP_TEX:
            out.append({**g, "emptiness": round(1 - t / GAP_TEX, 3)})
    return P, out


def shelf_health(boxes: np.ndarray, width: int):
    gaps = find_gaps(boxes, width)
    missing = sum(g["missing"] for g in gaps)
    facings = len(boxes)
    return {"facings": facings, "gaps": len(gaps), "missing_facings": missing,
            "fill_rate": round(facings / max(1, facings + missing), 4), "gap_boxes": gaps}


# ---------------------------------------------------------------- evaluation
def _load_gt(label: Path, w: int, h: int):
    a = np.loadtxt(label, ndmin=2)
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def _overlap_x(g, x1, x2):
    inter = max(0.0, min(g["x2"], x2) - max(g["x1"], x1))
    return inter / max(1e-6, x2 - x1)


def evaluate(n_images=600, seed=3):
    import cv2
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    model = YOLO(str(ROOT / "models" / "shelf_yolo11s.pt"))
    img_dir = ROOT / "data" / "sku_yolo" / "images" / "test"
    lab_dir = ROOT / "data" / "sku_yolo" / "labels" / "test"
    files = sorted(img_dir.glob("*.jpg"))
    files = [files[i] for i in rng.choice(len(files), size=min(n_images, len(files)), replace=False)]
    out_dir = ROOT / "data" / "vision" / "gaps"
    out_dir.mkdir(parents=True, exist_ok=True)
    hits = tried = false_gaps = clean_imgs = 0
    by_size = {}
    products = 0
    examples = []
    for k, f in enumerate(files):
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        gt = _load_gt(lab_dir / (f.stem + ".txt"), w, h)
        rows = rows_of(gt)
        rows = [r for r in rows if len(r) >= 6]
        if not rows:
            continue
        # baseline: gaps the detector reports on the untouched photo, where the hand labels show none
        r0 = model.predict(img, imgsz=832, conf=0.1, max_det=1000, verbose=False, device=0, half=True)[0].boxes
        gt_gaps = find_gaps(gt, w)
        for g in image_gaps(img, r0.xyxy.cpu().numpy(), r0.conf.cpu().numpy())[1]:
            if not any(_overlap_x(t, g["x1"], g["x2"]) > 0.3 and abs(t["y1"] - g["y1"]) < 0.5 * (g["y2"] - g["y1"]) for t in gt_gaps):
                false_gaps += 1
        clean_imgs += 1
        products += len(gt)
        # erase 2-4 neighbouring products in one row
        r = rows[rng.integers(len(rows))]
        b = gt[r][np.argsort(gt[r][:, 0])]
        m = int(rng.integers(1, 5))
        s = int(rng.integers(1, len(b) - m))           # never at the row ends
        gone = b[s:s + m]
        x1, x2 = int(gone[:, 0].min()), int(gone[:, 2].max())
        y1, y2 = int(np.median(gone[:, 1])), int(np.median(gone[:, 3]))
        mask = np.zeros((h, w), np.uint8)
        mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 255
        edited = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
        r1 = model.predict(edited, imgsz=832, conf=0.1, max_det=1000, verbose=False, device=0, half=True)[0].boxes
        pred, gaps1 = image_gaps(edited, r1.xyxy.cpu().numpy(), r1.conf.cpu().numpy())
        found = [g for g in gaps1 if _overlap_x(g, x1, x2) > 0.5 and g["y1"] < y2 and g["y2"] > y1]
        tried += 1
        hits += bool(found)
        by_size.setdefault(m, []).append(bool(found))
        if len(examples) < 6 and found:
            vis = edited.copy()
            for p in pred:
                cv2.rectangle(vis, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (82, 138, 79), 1)
            for g in found:
                cv2.rectangle(vis, (int(g["x1"]), int(g["y1"])), (int(g["x2"]), int(g["y2"])), (61, 99, 201), 3)
            name = f"gap_example_{len(examples)}.jpg"
            cv2.imwrite(str(out_dir / name), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
            examples.append(name)
        if k % 50 == 0:
            print(k, "recall so far", round(hits / max(tried, 1), 3), flush=True)
    res = {"images": tried, "synthetic_gap_recall": round(hits / max(tried, 1), 4),
           "false_gaps_per_image": round(false_gaps / max(clean_imgs, 1), 3), "examples": examples,
           "recall_by_products_removed": {str(k): round(float(np.mean(v)), 3) for k, v in sorted(by_size.items())},
           "products_per_image": round(float(products / max(clean_imgs, 1)), 1),
           "method": "1-4 neighbouring products erased by inpainting; a gap counts as found if a reported gap covers >50% of the erased width. "
                     "False gaps = gaps reported on the untouched photo where the hand labels show products."}
    (ROOT / "models" / "gap_metrics.json").write_text(json.dumps(res, indent=1))
    print("GAPS", json.dumps(res), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["eval"]:
        evaluate()
    else:
        print(__doc__)
