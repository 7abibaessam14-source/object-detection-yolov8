"""Measure the detector on the public COCO128 set (128 labeled images, downloaded automatically).

Writes outputs/metrics.json. IMPORTANT: COCO128 is a small sample taken from COCO train2017,
and the pretrained YOLOv8n weights were trained on COCO train2017. So these numbers are
optimistic and are NOT a fair test on unseen data.
"""
import json
from pathlib import Path

from detect import load_model


def main(out_dir="outputs"):
    model = load_model()
    m = model.val(data="coco128.yaml", imgsz=640, batch=16, verbose=False, plots=False)
    metrics = {
        "dataset": "COCO128 (128 images, subset of COCO train2017)",
        "model": "YOLOv8n pretrained",
        "images": 128,
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "speed_ms_per_image_cpu": {k: round(float(v), 1) for k, v in m.speed.items()},
        "caveat": "model was trained on COCO train2017, so this is optimistic and not a test on unseen data",
    }
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
