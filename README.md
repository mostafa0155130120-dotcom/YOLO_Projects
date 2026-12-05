# YOLO Computer Vision Projects

A collection of four practical computer vision projects built with **Ultralytics YOLO**, **OpenCV** and **Roboflow**. Each project is implemented in its own Google Colab notebook and covers a different real-world use case: safety monitoring, traffic/people counting, viewpoint-based object mapping, and custom dataset training.

> Every notebook contains step-by-step markdown explanations, so it can be read as a tutorial as well as run as code.

---

## What's Inside

This repository contains four models, each one solving a different problem:

- **Model 1: Fire and Smoke Detection.** Detects fire and smoke in images and videos.
- **Model 2: Object Counting in Video.** Tracks vehicles and people and counts those crossing a line.
- **Model 3: VisionEye Object Mapping.** Links every detected object to a chosen viewpoint.
- **Model 4: Neural Ocean Object Detection.** A custom detector trained on the Neural Ocean dataset.

---

## Repository Structure

```
.
├── README.md
├── notebooks/
│   ├── fire_smoke_detection.ipynb        # Model 1
│   ├── object_counting.ipynb             # Model 2
│   ├── visioneye_mapping.ipynb           # Model 3
│   └── neural_ocean_detection.ipynb      # Model 4
├── weights/                              # trained weights (best.pt / last.pt)
└── outputs/                              # result videos and prediction images
```

---

## Model 1 — Fire and Smoke Detection

**Goal:** automatically detect **fire** and **smoke** in images and videos, simulating a real-world safety-monitoring system.

**Dataset:** the *Fire and Smoke Detector* dataset from Roboflow Universe (`gfo-fc1de / fire-and-smoke-detector-yykya`, version 14), exported in YOLO format. It contains two classes: `fire` and `smoke`.

**Approach**
- Start from a small pretrained YOLO11 nano detection model and fine-tune it on the fire/smoke dataset.
- Use the dataset's `data.yaml` to point YOLO to the train / validation / test splits.
- Inspect the training outputs: loss curves, confusion matrix, precision–recall curves, and the saved `best.pt` and `last.pt` weights.
- Run inference on a custom fire video and save the annotated result.

**Output:** a trained detector (`best.pt`, `last.pt`) and an annotated prediction video showing detected fire and smoke with confidence scores.

**Observations:** fire is detected more reliably than smoke. Smoke is semi-transparent and visually similar to fog and clouds, which makes it harder for a small model.

---

## Model 2 — Object Counting in Video

**Goal:** detect, **track** and **count** objects that cross a virtual line in a video — useful for traffic monitoring, people counting and smart-city applications.

**Model:** a pretrained **YOLO11 nano** model trained on COCO. No training is needed because COCO already contains the target classes: person, bicycle, car, motorcycle, bus and truck.

**Approach**
- Open the video with OpenCV and read its width, height and frame rate.
- Define a counting line with two points `(x1, y1)` and `(x2, y2)`; the coordinates can be picked visually with [PolygonZone](https://polygonzone.roboflow.com
