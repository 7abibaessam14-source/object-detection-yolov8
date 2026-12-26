# Object Detection with YOLOv8 (Computer Vision)

Finds objects in a photo (people, vehicles, animals and the other 80 COCO classes), prints what it found with confidence scores, counts per class, and saves a copy of the image with boxes drawn.

![example](outputs/bus_detected.jpg)

## What this project is (and is not)
- It uses the **pretrained** YOLOv8n model from Ultralytics. **I did not train the model.** My work is the wrapper around it: input checks, a confidence threshold, counting, saving annotated images, a measured evaluation, and tests.
- Weights (`yolov8n.pt`, 6 MB) are downloaded automatically the first time you run it.

## Run
```
py -m pip install ultralytics opencv-python-headless pytest
py src/detect.py samples/bus.jpg
py src/detect.py samples/zidane.jpg --conf 0.4
```
Example output for `samples/bus.jpg`:
```
6 objects found
  bus 0.87 | person 0.87 | person 0.85 | person 0.82 | person 0.26 | stop sign 0.26
counts: {'person': 4, 'bus': 1, 'stop sign': 1}
```
The two weak detections (0.26) are the left-edge person and a small sign; raising `--conf` to 0.5 removes them.

## Measured accuracy (real run)
`py src/evaluate.py` on **COCO128** (128 labeled images, 929 objects):

| Metric | Value |
|---|---|
| Precision | 0.639 |
| Recall | 0.536 |
| mAP@0.5 | 0.610 |
| mAP@0.5:0.95 | 0.449 |
| Speed (CPU) | about 33 ms per image for the model itself |

**Important:** COCO128 is a sample from COCO train2017, which YOLOv8n was trained on. These numbers are therefore **optimistic**; the official full-COCO validation figure for this model is lower. This is a sanity check that the pipeline works, not a fair test on new data. Saved in `outputs/metrics.json`.

## Tests
```
py -m pytest -q      # 6 tests
```
They check: the bus and at least 3 people are found in the sample image, a higher threshold never returns more detections, the output format and sort order, counting, bad inputs (missing file, confidence outside 0 to 1), and that the annotated image is saved.

## Limits
- Detects only the 80 COCO classes. It will not recognize custom objects without training on your own labeled data (not done here).
- Small or partly hidden objects are often missed (recall 0.54 above).
- Images only; no video or webcam mode.
