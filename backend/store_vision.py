"""Store camera analytics on the CAVIAR shopping-centre videos (Lisbon, EC project IST 2001 37540).

For each sequence: YOLO person detection + ByteTrack tracking on the GPU, then
  * accuracy against the hand-marked ground truth (MOTA, IDF1, precision, recall, count error)
  * visitor analytics: unique people, dwell time, a floor heatmap, and shop entries
  * an annotated H.264 clip (encoded on the GPU with NVENC) for the dashboard

Run: systemd-run --user -p Nice=19 -p CPUQuota=100% ... python store_vision.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from pathlib import Path

import cv2
import motmetrics as mm
import numpy as np
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
CAVIAR = ROOT / "data" / "caviar"
OUT = Path(os.environ.get("SV_OUT", ROOT / "data" / "vision"))
WEIGHTS = ROOT / "weights"
FPS = 25
SCALE = 2           # clips are upscaled 2x (384x288 -> 768x576) for display
GRID = (32, 24)     # heatmap cells (w, h)


def parse_gt(path: Path):
    frames = {}
    root = ET.parse(path).getroot()
    for fr in root.iter("frame"):
        n = int(fr.get("number"))
        objs = []
        for ob in fr.iter("object"):
            b = ob.find("box")
            if b is None:
                continue
            w, h, xc, yc = (float(b.get(k)) for k in ("w", "h", "xc", "yc"))
            ctx = ob.findtext(".//context") or ""
            sit = ob.findtext(".//situation") or ""
            objs.append((int(ob.get("id")), xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2, ctx.strip(), sit.strip()))
        frames[n] = objs
    return frames


def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.empty((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    ix = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    iy = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def colour(i):
    rng = np.random.default_rng(i * 7919)
    h = int(rng.integers(0, 180))
    c = cv2.cvtColor(np.uint8([[[h, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(x) for x in c)


def encoder(path: Path, w, h):
    # GPU (NVENC) encode; fall back to 1-thread x264 if NVENC is busy
    for codec in (["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "26"], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-threads", "1"]):
        p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS),
                              "-i", "-", *codec, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        try:
            p.stdin.write(np.zeros((h, w, 3), np.uint8).tobytes())   # probe
            return p, codec[1]
        except BrokenPipeError:
            p.wait()
    raise RuntimeError("no encoder")


def frames(video: Path, w: int, h: int):
    """Decode with ffmpeg (one thread): OpenCV stops after a few frames on these old MPEG-1 files."""
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-threads", "1", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE)
    size = w * h * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
    finally:
        p.stdout.close()
        p.wait()


def process(model, seq_dir: Path):
    name = seq_dir.name
    video = next(seq_dir.glob("*.mpg"))
    gt_file = next((p for p in seq_dir.glob("*gt.xml")), None)
    try:
        gt = parse_gt(gt_file) if gt_file else {}
    except ET.ParseError:
        print(name, "ground truth unreadable, analytics only", flush=True)
        gt = {}
    acc = mm.MOTAccumulator(auto_id=True)
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(3)), int(cap.get(4))
    cap.release()
    enc, codec = encoder(OUT / f"{name}.mp4", W * SCALE, H * SCALE)
    heat = np.zeros((GRID[1], GRID[0]), np.float32)
    trails = defaultdict(lambda: deque(maxlen=30))
    first, last = {}, {}
    per_second = []
    count_err, gt_counts, det_counts = [], [], []
    tp = fp = fn = 0
    frame_no = -1
    for img in frames(video, W, H):
        frame_no += 1
        res = model.track(img, persist=True, classes=[0], conf=float(os.environ.get("SV_CONF", 0.25)), iou=0.5, imgsz=int(os.environ.get("SV_IMGSZ", 960)),
                          half=True, device=0, tracker="bytetrack.yaml", verbose=False)[0]
        boxes = res.boxes
        dets, ids = [], []
        if boxes is not None and boxes.id is not None:
            dets = boxes.xyxy.cpu().numpy().tolist()
            ids = boxes.id.int().cpu().numpy().tolist()
        # ground truth comparison (only frames that were marked)
        if frame_no in gt:
            g = gt[frame_no]
            gboxes = [o[1:5] for o in g]
            d = 1 - iou_matrix(gboxes, dets)
            d[d > 0.5] = np.nan
            acc.update([o[0] for o in g], ids, d)
            m = iou_matrix(gboxes, dets) >= 0.5 if len(g) and len(dets) else np.zeros((len(g), len(dets)), bool)
            matched = 0
            used = set()
            for i in range(len(g)):
                j = next((j for j in np.argsort(-iou_matrix([gboxes[i]], dets)[0]) if m[i, j] and j not in used), None) if len(dets) else None
                if j is not None:
                    used.add(j)
                    matched += 1
            tp += matched
            fn += len(g) - matched
            fp += len(dets) - matched
            count_err.append(abs(len(g) - len(dets)))
            gt_counts.append(len(g))
            det_counts.append(len(dets))
        # analytics
        for (x1, y1, x2, y2), tid in zip(dets, ids):
            fx, fy = (x1 + x2) / 2, y2                     # foot point
            gx = min(GRID[0] - 1, max(0, int(fx / W * GRID[0])))
            gy = min(GRID[1] - 1, max(0, int(fy / H * GRID[1])))
            heat[gy, gx] += 1
            trails[tid].append((fx, fy))
            first.setdefault(tid, frame_no)
            last[tid] = frame_no
        if frame_no % FPS == 0:
            per_second.append(len(dets))
        # draw
        canvas = cv2.resize(img, (W * SCALE, H * SCALE), interpolation=cv2.INTER_LINEAR)
        for (x1, y1, x2, y2), tid in zip(dets, ids):
            c = colour(tid)
            p1, p2 = (int(x1 * SCALE), int(y1 * SCALE)), (int(x2 * SCALE), int(y2 * SCALE))
            cv2.rectangle(canvas, p1, p2, c, 2)
            cv2.putText(canvas, f"#{tid}", (p1[0], max(14, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2, cv2.LINE_AA)
            pts = [(int(x * SCALE), int(y * SCALE)) for x, y in trails[tid]]
            for p0, p1 in zip(pts, pts[1:]):
                if abs(p0[0] - p1[0]) + abs(p0[1] - p1[1]) < 60:      # skip jumps when an id is reused
                    cv2.line(canvas, p0, p1, c, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (8, 8), (230, 38), (20, 20, 20), -1)
        cv2.putText(canvas, f"people in view: {len(dets)}", (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        enc.stdin.write(canvas.tobytes())
    enc.stdin.close()
    enc.wait()

    n_frames = frame_no + 1
    dwell = {tid: (last[tid] - first[tid] + 1) / FPS for tid in first}
    visitors = [t for t, s in dwell.items() if s >= 1.0]             # ignore flicker tracks under 1 s
    summary = mm.metrics.create().compute(acc, metrics=["mota", "idf1", "num_switches", "precision", "recall"], name=name) if gt else None
    out = {
        "sequence": name, "view": "corridor" if name.endswith("cor") else "shop front", "frames": n_frames,
        "seconds": round(n_frames / FPS, 1), "codec": codec,
        "visitors": len(visitors), "avg_dwell_s": round(float(np.mean([dwell[t] for t in visitors])), 1) if visitors else 0,
        "max_in_view": int(max(det_counts or per_second or [0])), "per_second": per_second,
        "heatmap": (heat / max(heat.max(), 1)).round(3).tolist(),
        "gt_people": len({o[0] for f in gt.values() for o in f}) if gt else None,
    }
    if summary is not None:
        r = summary.iloc[0]
        out["eval"] = {"mota": round(float(r.mota), 4), "idf1": round(float(r.idf1), 4), "id_switches": int(r.num_switches),
                       "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4),
                       "count_mae": round(float(np.mean(count_err)), 3), "gt_frames": len(gt_counts)}
    (OUT / f"{name}.json").write_text(json.dumps(out))
    print(name, json.dumps({k: v for k, v in out.items() if k not in ("heatmap", "per_second")}), flush=True)
    return out


def main():
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)
    os.chdir(WEIGHTS)                                   # ultralytics downloads weights into the cwd
    only = [a for a in sys.argv[1:] if not a.startswith('--')]
    results = []
    for seq in sorted(p for p in CAVIAR.iterdir() if p.is_dir()):
        if only and seq.name not in only:
            continue
        if not any(seq.glob("*.mpg")):
            continue
        done = OUT / f"{seq.name}.json"
        if done.exists() and (OUT / f"{seq.name}.mp4").exists() and "--redo" not in sys.argv:
            results.append(json.loads(done.read_text()))
            continue
        model = YOLO(os.environ.get("SV_MODEL", "yolo11m.pt"))                      # fresh tracker state per video
        results.append(process(model, seq))
        del model
        torch.cuda.empty_cache()
    ev = [r["eval"] for r in results if "eval" in r]
    if ev:
        overall = {k: round(float(np.mean([e[k] for e in ev])), 4) for k in ("mota", "idf1", "precision", "recall", "count_mae")}
        overall["sequences"] = len(ev)
        (OUT / "summary.json").write_text(json.dumps({"overall": overall, "sequences": [
            {k: v for k, v in r.items() if k not in ("heatmap", "per_second")} for r in results]}, indent=1))
        print("OVERALL", json.dumps(overall), flush=True)


if __name__ == "__main__":
    main()
