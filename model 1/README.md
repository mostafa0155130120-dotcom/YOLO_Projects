# Fire & Smoke Detection — Model 1

This folder contains:
- `fire_smoke_detection_inference.ipynb`: inference-only Colab notebook. It loads the existing trained checkpoint and does not retrain.
- `best.pt`: trained YOLO11n weights.
- `fire_smoke_prediction.mp4`: previously generated annotated prediction video.

## Validation results (previous run)
- Precision: 0.672
- Recall: 0.534
- mAP@0.50: 0.575
- mAP@0.50:0.95: 0.277

Per class:
- Fire: Precision 0.714, Recall 0.668, mAP50 0.699, mAP50-95 0.350
- Smoke: Precision 0.629, Recall 0.399, mAP50 0.450, mAP50-95 0.204

The notebook runs inference only; it does not repeat training.
