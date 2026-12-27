#!/usr/bin/env python3
"""Compare ball detectors against hand-marked ball edges.

Step 1 of the detector test plan (project_notes.md, section 14): run YOLO11n,
YOLOX-S and RF-DETR Nano on the same images and score each one against the
ball you marked by hand.

    mark    click the edge of the ball in each image
    run     run the detectors on the marked images and print the scores

Scope: the ball only. Players are not scored yet.

Reading the sizing error: hand marking is itself uncertain by about a pixel,
and where you choose to click a soft edge shifts every mark the same way. That
shift is identical for all three detectors, so the DIFFERENCE between them is
more trustworthy than any one detector's absolute error.

Times printed here are Mac times. The pass mark in the plan is for the iPad or
iPhone and cannot be judged from them.

Setup and commands are in SETUP below, or run with --help.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("OpenCV is missing. See the setup notes in --help.")

SETUP = """
setup (once, from the project root):
  /Library/Frameworks/Python.framework/Versions/3.14/bin/python3 -m venv tools/.venv-compare
  ./tools/.venv-compare/bin/python -m pip install numpy opencv-python ultralytics onnxruntime rfdetr
  mkdir -p tools/frames/models
  curl -L -o tools/frames/models/yolox_s.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx

use:
  ./tools/.venv-compare/bin/python tools/compare_detectors.py mark SoccerCoach/*.pngraw
  ./tools/.venv-compare/bin/python tools/compare_detectors.py run
"""

TOOLS = Path(__file__).resolve().parent
# Everything under tools/frames/ except the track CSVs is gitignored, so model
# weights and results written here stay out of the repository.
MODELS = TOOLS / "frames" / "models"
MARKS = TOOLS / "frames" / "compare-marks.csv"
RESULTS = TOOLS / "frames" / "compare-results.csv"

YOLO_BALL = 32       # 0-based, 80-class COCO
RFDETR_BALL = 37     # original COCO category id; RF-DETR does not renumber
SIZE_BINS = [(0, 15), (15, 20), (20, 30), (30, 45), (45, math.inf)]


# --- Marking -----------------------------------------------------------------

def fit_circle(points: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Least-squares circle through three or more points: (cx, cy, diameter).

    A circle is x^2 + y^2 = 2*cx*x + 2*cy*y + c, which is linear in the three
    unknowns, so no iteration is needed.
    """
    p = np.array(points, dtype=float)
    a = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
    b = (p ** 2).sum(axis=1)
    cx, cy, c = np.linalg.lstsq(a, b, rcond=None)[0]
    return float(cx), float(cy), 2 * math.sqrt(c + cx * cx + cy * cy)


def click_window(title: str, picture: np.ndarray, clicks: list) -> None:
    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    cv2.imshow(title, picture)
    cv2.setMouseCallback(title, on_mouse)


def mark_one(image: np.ndarray, name: str):
    """Returns (cx, cy, d), "none", "skip" or "quit"."""
    fit = min(1.0, 1400 / image.shape[1], 850 / image.shape[0])
    overview = cv2.resize(image, None, fx=fit, fy=fit)
    title = "mark"

    # First pass: one click near the ball, to choose what to magnify.
    clicks: list = []
    click_window(title, overview, clicks)
    print(f"{name}: click the ball | n = no ball, s = skip, q = quit")
    while not clicks:
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("n"), ord("s"), ord("q")):
            return {ord("n"): "none", ord("s"): "skip", ord("q"): "quit"}[key]
    gx, gy = clicks[0][0] / fit, clicks[0][1] / fit

    # Second pass: magnified, so an edge can be placed within a pixel.
    half = 50
    x0 = int(max(0, min(gx - half, image.shape[1] - 2 * half)))
    y0 = int(max(0, min(gy - half, image.shape[0] - 2 * half)))
    patch = image[y0:y0 + 2 * half, x0:x0 + 2 * half]
    zoom = 8
    big = cv2.resize(patch, None, fx=zoom, fy=zoom,
                     interpolation=cv2.INTER_NEAREST)

    print("  click 4 or more points on the edge (if blurred, use the edges "
          "that run along the motion) | u = undo, Enter = accept, r = restart")
    points: list = []
    while True:
        view = big.copy()
        for x, y in points:
            cv2.circle(view, (x, y), 3, (0, 0, 255), -1)
        if len(points) >= 3:
            cx, cy, d = fit_circle(points)
            cv2.circle(view, (int(cx), int(cy)), int(d / 2), (0, 255, 255), 1)
        click_window(title, view, points)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("u") and points:
            points.pop()
        elif key == ord("r"):
            return mark_one(image, name)
        elif key == ord("q"):
            return "quit"
        elif key == 13 and len(points) >= 3:
            cx, cy, d = fit_circle(points)
            # Click coordinates are pixel corners of the magnified view, so
            # dividing by the zoom gives image coordinates directly.
            return x0 + cx / zoom, y0 + cy / zoom, d / zoom


def read_marks(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        return {row["image"]: row for row in csv.DictReader(handle)}


def write_marks(path: Path, marks: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["image", "cx", "cy", "diameter"])
        writer.writeheader()
        writer.writerows(marks[key] for key in sorted(marks))


def run_mark(args) -> None:
    marks = read_marks(args.marks)
    for path in args.images:
        key = str(path.resolve())
        if key in marks and not args.redo:
            continue
        image = cv2.imread(str(path))
        if image is None:
            print(f"Cannot read {path}, skipped.")
            continue
        result = mark_one(image, path.name)
        if result == "quit":
            break
        if result == "skip":
            continue
        cx, cy, d = ("", "", "") if result == "none" else (
            f"{value:.2f}" for value in result)
        marks[key] = {"image": key, "cx": cx, "cy": cy, "diameter": d}
        write_marks(args.marks, marks)  # saved after every image
    cv2.destroyAllWindows()
    print(f"{len(marks)} images marked in {args.marks}")


# --- Detectors ---------------------------------------------------------------
# Each takes a BGR image and returns ball candidates as
# (x1, y1, x2, y2, confidence) in that image's pixels.

def make_yolo11(conf: float):
    from ultralytics import YOLO
    model = YOLO(str(MODELS / "yolo11n.pt"))  # downloads on first run

    def detect(image):
        result = model.predict(image, imgsz=640, conf=conf,
                               classes=[YOLO_BALL], verbose=False)[0]
        return [(*box.xyxy[0].tolist(), float(box.conf[0]))
                for box in result.boxes]

    return detect


def make_yolox(conf: float):
    """YOLOX-S through ONNX, following the project's own ONNXRuntime demo."""
    import onnxruntime

    path = MODELS / "yolox_s.onnx"
    if not path.exists():
        sys.exit(f"Missing {path}. See the setup notes in --help.")
    session = onnxruntime.InferenceSession(
        str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    size = 640

    # Each output row belongs to one cell of one of three grids.
    grids, strides = [], []
    for stride in (8, 16, 32):
        n = size // stride
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), stride))
    grid, stride = np.concatenate(grids), np.concatenate(strides)

    def detect(image):
        # Letterbox top-left with grey 114; BGR, 0-255, no normalisation.
        ratio = min(size / image.shape[0], size / image.shape[1])
        small = cv2.resize(
            image,
            (int(image.shape[1] * ratio), int(image.shape[0] * ratio)),
            interpolation=cv2.INTER_LINEAR)
        padded = np.full((size, size, 3), 114, dtype=np.uint8)
        padded[:small.shape[0], :small.shape[1]] = small
        tensor = padded.transpose(2, 0, 1)[None].astype(np.float32)

        raw = session.run(None, {input_name: tensor})[0][0]
        xy = (raw[:, :2] + grid) * stride
        wh = np.exp(raw[:, 2:4]) * stride
        score = raw[:, 4] * raw[:, 5 + YOLO_BALL]

        keep = score >= conf
        xy, wh, score = xy[keep] / ratio, wh[keep] / ratio, score[keep]
        if not len(score):
            return []
        corner = xy - wh / 2
        boxes = np.concatenate([corner, wh], axis=1)
        chosen = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), conf, 0.45)
        return [(float(corner[i, 0]), float(corner[i, 1]),
                 float(corner[i, 0] + wh[i, 0]),
                 float(corner[i, 1] + wh[i, 1]), float(score[i]))
                for i in np.array(chosen).flatten()]

    return detect


def make_rfdetr(conf: float):
    from PIL import Image
    from rfdetr import RFDETRNano

    model = RFDETRNano()  # downloads weights into the current folder

    def detect(image):
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        found = model.predict(rgb, threshold=conf)
        return [(*(float(v) for v in box), float(score))
                for box, score, label in zip(
                    found.xyxy, found.confidence, found.class_id)
                if int(label) == RFDETR_BALL]

    return detect


# name -> (builder, native input size)
DETECTORS = {
    "yolo11n": (make_yolo11, 640),
    "yolox_s": (make_yolox, 640),
    "rfdetr_nano": (make_rfdetr, 384),
}


# --- Scoring -----------------------------------------------------------------

def crop_around(image, row, size: int, jitter: int):
    """A size x size crop holding the marked ball, deliberately off centre.

    The app would crop around a predicted position, which is never exact. The
    offset depends only on the image name, so all detectors and all reruns get
    the same one.
    """
    height, width = image.shape[:2]
    if row["diameter"]:
        cx, cy = float(row["cx"]), float(row["cy"])
    else:
        cx, cy = width / 2, height / 2
    rng = np.random.default_rng(
        sum(Path(row["image"]).name.encode()))
    cx += rng.integers(-jitter, jitter + 1)
    cy += rng.integers(-jitter, jitter + 1)
    x0 = int(max(0, min(cx - size / 2, width - size)))
    y0 = int(max(0, min(cy - size / 2, height - size)))
    return image[y0:y0 + size, x0:x0 + size], x0, y0


def score_one(row: dict, boxes: list, x0: int, y0: int) -> dict:
    """Match detections to the mark. A match is centred within half a ball."""
    out = {"found": "", "diameter": "", "error_pct": "",
           "confidence": "", "false_boxes": len(boxes), "largest_is_ball": ""}
    if not row["diameter"]:
        return out

    cx, cy, d = (float(row[k]) for k in ("cx", "cy", "diameter"))
    matches = []
    for box in boxes:
        x1, y1, x2, y2, _ = box
        offset = math.hypot((x1 + x2) / 2 + x0 - cx, (y1 + y2) / 2 + y0 - cy)
        if offset <= d / 2:
            matches.append(box)

    out["found"] = int(bool(matches))
    out["false_boxes"] = len(boxes) - len(matches)
    if matches:
        best = max(matches, key=lambda b: b[4])
        measured = ((best[2] - best[0]) + (best[3] - best[1])) / 2
        largest = max(boxes, key=lambda b: (b[2] - b[0]) + (b[3] - b[1]))
        out.update(diameter=f"{measured:.2f}",
                   error_pct=f"{100 * (measured - d) / d:.2f}",
                   confidence=f"{best[4]:.3f}",
                   largest_is_ball=int(largest in matches))
    return out


def summarise(name: str, rows: list) -> None:
    balls = [r for r in rows if r["true_diameter"]]
    print(f"\n{name}")
    print("  ball size      images   found   median error")
    bin_errors, smallest = [], None
    for low, high in SIZE_BINS:
        group = [r for r in balls if low <= float(r["true_diameter"]) < high]
        if not group:
            continue
        found = sum(r["found"] for r in group) / len(group)
        errors = [float(r["error_pct"]) for r in group if r["found"]]
        median = statistics.median(errors) if errors else None
        label = f"{low}+ px" if high == math.inf else f"{low}-{high} px"
        text = f"{median:+.2f}%" if median is not None else "-"
        print(f"  {label:<13}{len(group):>7}{found:>8.0%}{text:>15}")
        if low >= 20 and median is not None:
            bin_errors.append(median)
        if found >= 0.95 and smallest is None:
            smallest = label

    large = [r for r in balls if float(r["true_diameter"]) >= 20]
    errors = [float(r["error_pct"]) for r in large if r["found"]]
    if large:
        found = sum(r["found"] for r in large) / len(large)
        print(f"  found at 20 px or larger: {found:.1%}  (pass: 95%)")
    if errors:
        print(f"  consistent sizing error: {statistics.median(errors):+.2f}%"
              "  (pass: within 2%)")
    if len(bin_errors) > 1:
        print(f"  change across sizes from 20 px: "
              f"{max(bin_errors) - min(bin_errors):.2f} points  (pass: 2)")
    print(f"  smallest size group found 95% of the time: {smallest or 'none'}")
    hits = [r for r in balls if r["found"]]
    if hits:
        right = sum(r["largest_is_ball"] for r in hits) / len(hits)
        print(f"  largest detection is the marked ball: {right:.0%}")
    print(f"  other detections: {sum(r['false_boxes'] for r in rows)}")
    print(f"  Mac time per image (median): "
          f"{statistics.median(r['ms'] for r in rows):.1f} ms")


def run_compare(args) -> None:
    marks = read_marks(args.marks)
    if not marks:
        sys.exit("No marks yet. Run the mark command first.")

    images = {}
    for key in sorted(marks):
        image = cv2.imread(key)
        if image is None:
            print(f"Cannot read {key}, left out for every detector.")
            continue
        images[key] = image

    MODELS.mkdir(parents=True, exist_ok=True)
    args.results = args.results.resolve()
    os.chdir(MODELS)  # so downloaded weights land in the ignored folder

    everything = []
    for name in args.detectors:
        build, native = DETECTORS[name]
        size = native if args.crop == "native" else 640
        detect = build(args.conf)
        detect(np.zeros((size, size, 3), dtype=np.uint8))  # warm-up, untimed

        rows = []
        for key, image in images.items():
            crop, x0, y0 = crop_around(image, marks[key], size, args.jitter)
            start = time.perf_counter()
            boxes = detect(crop)
            ms = 1000 * (time.perf_counter() - start)
            rows.append({"detector": name, "image": key,
                         "true_diameter": marks[key]["diameter"],
                         **score_one(marks[key], boxes, x0, y0), "ms": ms})
        summarise(f"{name}  ({size} px crop)", rows)
        everything += rows

    if not everything:
        sys.exit("None of the marked images could be read.")
    args.results.parent.mkdir(parents=True, exist_ok=True)
    with args.results.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(everything[0]))
        writer.writeheader()
        writer.writerows(everything)
    print(f"\nPer-image results: {args.results}")


# --- Command line ------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare ball detectors against hand-marked balls.",
        epilog=SETUP, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)

    mark = commands.add_parser("mark", help="mark the ball in images")
    mark.add_argument("images", nargs="+", type=Path)
    mark.add_argument("--marks", type=Path, default=MARKS)
    mark.add_argument("--redo", action="store_true",
                      help="mark images again even if already marked")
    mark.set_defaults(func=run_mark)

    run = commands.add_parser("run", help="run and score the detectors")
    run.add_argument("--marks", type=Path, default=MARKS)
    run.add_argument("--results", type=Path, default=RESULTS)
    run.add_argument("--detectors", nargs="+", choices=list(DETECTORS),
                     default=list(DETECTORS))
    run.add_argument("--crop", choices=["native", "640"], default="native",
                     help="native: each detector's own input size at full "
                          "resolution. 640: identical 640 px crop for all")
    run.add_argument("--conf", type=float, default=0.25,
                     help="confidence threshold (default 0.25). Scores are "
                          "not calibrated alike between detectors")
    run.add_argument("--jitter", type=int, default=50,
                     help="how far off centre the ball may be in the crop")
    run.set_defaults(func=run_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
