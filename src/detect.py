"""Object detection with a pretrained YOLOv8n model.

Usage:  py src/detect.py path/to/image.jpg [--conf 0.25] [--out outputs]
Prints what was found, counts per class, and saves an image with boxes drawn.
"""
import argparse
from collections import Counter
from pathlib import Path

WEIGHTS = "yolov8n.pt"  # downloaded automatically on first use (public Ultralytics release)


def load_model(weights=WEIGHTS):
    from ultralytics import YOLO

    return YOLO(weights)


def detect(model, image_path, conf=0.25):
    """Run the model on one image and return a plain list of detections."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")
    if not 0 < conf < 1:
        raise ValueError("conf must be between 0 and 1")
    result = model.predict(str(image_path), conf=conf, verbose=False)[0]
    found = []
    for box in result.boxes:
        x1, y1, x2, y2 = (round(float(v), 1) for v in box.xyxy[0])
        found.append({
            "label": result.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 3),
            "box": [x1, y1, x2, y2],
        })
    found.sort(key=lambda d: -d["confidence"])
    return found


def count_by_label(detections):
    return dict(Counter(d["label"] for d in detections).most_common())


def save_annotated(model, image_path, out_dir, conf=0.25):
    """Save a copy of the image with the boxes drawn on it; returns the new path."""
    import cv2

    result = model.predict(str(image_path), conf=conf, verbose=False)[0]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(image_path).stem}_detected.jpg"
    cv2.imwrite(str(out_path), result.plot())
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--conf", type=float, default=0.25, help="minimum confidence (default 0.25)")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    model = load_model()
    dets = detect(model, args.image, args.conf)
    print(f"{len(dets)} objects found in {args.image}")
    for d in dets:
        print(f"  {d['label']:<14} {d['confidence']:.2f}  box={d['box']}")
    print("counts:", count_by_label(dets))
    print("saved:", save_annotated(model, args.image, args.out, args.conf))


if __name__ == "__main__":
    main()
