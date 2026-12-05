# YOLO Computer Vision Projects

A collection of four practical computer vision projects built with **Ultralytics YOLO**, **OpenCV** and **Roboflow**. Each project is implemented in its own Google Colab notebook and covers a different real-world use case: safety monitoring, traffic/people counting, viewpoint-based object mapping, and custom dataset training.

> Every notebook contains step-by-step markdown explanations, so it can be read as a tutorial as well as run as code.

---

## Overview

| Model | Project | Type | Training required? |
|---|---|---|---|
| **Model 1** | Fire and Smoke Detection | Custom object detection | Yes (custom dataset) |
| **Model 2** | Object Counting in Video | Detection + tracking + line counting | No (pretrained COCO model) |
| **Model 3** | VisionEye Object Mapping | Detection + viewpoint mapping | No (pretrained COCO model) |
| **Model 4** | Neural Ocean Object Detection | Custom object detection | Yes (custom dataset) |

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
- Define a counting line with two points `(x1, y1)` and `(x2, y2)`; the coordinates can be picked visually with [PolygonZone](https://polygonzone.roboflow.com/).
- Process the video frame by frame using Ultralytics `solutions.ObjectCounter`, which runs YOLO tracking with persistent object IDs so the same object is never counted twice.
- Draw the boxes, tracking trails, the counting line and the IN/OUT counters, then write each frame to an output video.

**Output:** a processed video with detections, tracks, the counting line and the final count per direction and per class.

---

## Model 3 — VisionEye Object Mapping

**Goal:** visualize detected objects from a defined **viewpoint** (the "eye"). VisionEye connects every detected object to a fixed vision point, simulating how a system can focus on objects relative to an observer position.

**Model:** a pretrained **YOLO11 nano** model with **class filtering** (only `person` and `car` are kept), which keeps the visualization clean and reduces unnecessary processing.

**Approach**
- Load a video with OpenCV and extract its frame size and FPS.
- Initialize `solutions.VisionEye` with the model, the selected classes and the vision point.
- Process each frame, draw the mapping between the vision point and the detected objects, and write the result to a video.

**Output:** a video where each detected object is linked to the vision point, making the spatial relationship between the observer and the scene easy to see.

---

## Model 4 — Neural Ocean Object Detection

**Goal:** go through the **complete workflow of training YOLO on a custom Roboflow dataset** and then test the trained model on new, unseen images.

**Dataset:** the *Neural Ocean* dataset from Roboflow Universe (`neural-ocean / neural_ocean`, version 3), exported in YOLO format. The class list is read from the dataset's `data.yaml`.

**Approach**
- Download the dataset with the Roboflow API and inspect its structure and classes.
- Fine-tune a small pretrained YOLO11 model with a suitable setup: SGD optimizer, a low learning rate, a larger input image size and **early stopping** (patience) to avoid overfitting.
- Identify and save the trained weights (`best.pt` and `last.pt`).
- Test the model on several external images (for example face, phone, waste and bottle images) and comment on each prediction.

**Output:** trained weights, training logs/plots and annotated predictions on multiple test images.

**Observations:** objects that do not belong to the dataset classes (such as faces) are correctly not detected, while objects that look different from the training images (angle, lighting, background) may be missed.

---

## Tech Stack

- **Python**
- **Ultralytics YOLO** (training, validation, prediction, tracking and `solutions`)
- **OpenCV** (video reading, writing and drawing)
- **Roboflow** (dataset download)
- **Matplotlib** and **Pandas** (visualization and result tables)
- **Google Colab** with a GPU runtime

---

## How to Run

1. Open any notebook from the `notebooks/` folder in **Google Colab**.
2. Select a GPU runtime: *Runtime → Change runtime type → GPU*.
3. Run the cells from top to bottom. The first cell installs the required packages:
   ```bash
   pip install ultralytics roboflow
   ```
4. For Models 1 and 4, enter your **Roboflow API key** when prompted (the key is never stored in the notebooks).
5. For Models 1, 2 and 3, upload your own test video when asked.

> **Important:** never commit your Roboflow API key to GitHub.

---

## Using the Trained Weights

The weights of the trained models (Models 1 and 4) can be reused without retraining:

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model.predict("your_image_or_video", conf=0.25, save=True)
```

`best.pt` is the checkpoint with the best validation performance and is the recommended file for deployment, while `last.pt` is the final epoch and is mainly useful for resuming training.

---

## Limitations

- The nano and small models are fast but less accurate than larger variants.
- Detection quality depends strongly on video quality, lighting, camera angle and object size.
- Tracking can lose or switch object IDs when objects are occluded, which can affect counting.
- Smoke detection is inherently harder than fire detection because of its appearance.

## Possible Improvements

- Use larger YOLO variants and train for longer.
- Add more diverse data and stronger augmentation.
- Tune the confidence threshold and counting-line position for each scene.

---

## Dataset Credits

- Fire and Smoke Detector — Roboflow Universe, `gfo-fc1de` (CC BY 4.0)
- Neural Ocean — Roboflow Universe, `neural-ocean`

## Acknowledgements

Built with [Ultralytics](https://docs.ultralytics.com/) and [Roboflow](https://roboflow.com/).
