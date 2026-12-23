# Human Activity Classification: Standing vs. Walking

Classifies each detected person in a video as **STANDING** or **WALKING** using a two-stage pipeline:

1. **YOLOv8n** — detects and crops every person in the frame  
2. **MobileNetV3-Small** (fine-tuned, ImageNet pretrained) — classifies the crop  
3. **ByteTrack** — tracks each person across frames with 15-frame probability smoothing

---

## Project Structure

```
├── config.yaml            # All hyperparameters, paths, and thresholds in one place
├── requirements.txt       # Python dependencies
├── yolov8n.pt             # YOLOv8n detector weights
├── models/
│   └── best_model.pth     # Trained MobileNetV3-Small checkpoint
├── data/
│   └── test_videos/       # Held-out test clips (never used in training)
│       ├── standing/
│       └── walking/
├── outputs/               # All generated artifacts
│   ├── sample_grid.png
│   ├── training_curves.png
│   ├── confusion_matrix_val.png
│   ├── confusion_matrix_test.png
│   ├── misclassified_val.png
│   ├── misclassified_test.png
│   ├── demo_mixed_annotated.mp4   ← demo video
│   └── results.json               ← all metrics
└── src/
    ├── extract_frames.py   # Step 1 – sample frames from raw videos
    ├── prepare_data.py     # Step 2 – crop, pad, resize, train/val split
    ├── train.py            # Step 3 – two-phase fine-tuning
    ├── evaluate.py         # Step 4 – val + held-out test evaluation
    └── infer_video.py      # Step 5 – annotated video / webcam inference
```

---

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Tested on: Python 3.12.5, Windows 11, CPU (torch 2.16.0+cpu). Scripts auto-use CUDA when available.

---

## Dataset

**Source:** [Kaggle — maitam/standing-and-walking-images-dataset](https://www.kaggle.com/datasets/maitam/standing-and-walking-images-dataset)  
*(The dataset files have been removed from this submission folder to keep it lightweight; download from the link above to retrain or test.)*

| Split | Standing | Walking | Total |
|-------|----------|---------|-------|
| Train | 400 | 400 | 800 |
| Val | 100 | 100 | 200 |

Images are already tight person crops — no YOLO detection needed at the data-prep step.  
Split is **person-group-stratified** (80/20 via `GroupShuffleSplit`) to prevent identity leakage between train and val.

**To reproduce:**
```powershell
# Download from Kaggle and place images at:
#   data/frames/standing/   and   data/frames/walking/

.\.venv\Scripts\python.exe src\prepare_data.py --already-cropped
.\.venv\Scripts\python.exe src\train.py
.\.venv\Scripts\python.exe src\evaluate.py
```

---

## Running the Pipeline

```powershell
# 1 — Extract frames from your own raw videos (skip if using the Kaggle dataset directly)
.\.venv\Scripts\python.exe src\extract_frames.py

# 2 — Build train/val splits (use --already-cropped for the Kaggle dataset)
.\.venv\Scripts\python.exe src\prepare_data.py --already-cropped

# 3 — Train
.\.venv\Scripts\python.exe src\train.py

# 4 — Evaluate (validation split + held-out test videos)
.\.venv\Scripts\python.exe src\evaluate.py

# 5 — Run inference on a video file
.\.venv\Scripts\python.exe src\infer_video.py --source path\to\video.mp4

# 5b — Run inference on webcam (live window)
.\.venv\Scripts\python.exe src\infer_video.py --source 0 --show
```

---

## Results

### Training (25 epochs, two-phase fine-tuning)

| Phase | Epochs | LR | What's trained |
|-------|--------|----|----------------|
| 1 | 10 | 1e-3 | Classifier head only (backbone frozen) |
| 2 | 15 | 1e-4 | Head + last 3 backbone blocks (early-stopped at epoch 15) |

Best checkpoint: `models/best_model.pth` — val loss **0.2101**, val acc **92.5%**

### Validation (200 images, never seen during training)

| Metric | Value |
|--------|-------|
| Accuracy | **92.5%** |
| Precision (macro) | 0.9254 |
| Recall (macro) | 0.9250 |
| F1-score (macro) | 0.9250 |

Confusion matrix:

| | Pred: Standing | Pred: Walking |
|--|--------------|--------------|
| **True: Standing** | 94 | 6 |
| **True: Walking** | 9 | 91 |

### Held-Out Test Videos (never used anywhere in training)

| Video | True class | Frames | Frame Acc | Majority vote |
|-------|-----------|--------|-----------|---------------|
| `vtest_walking_test.mp4` (OpenCV sample) | Walking | 25 | **96.0%** | ✓ Walking |
| `speech_standing_test.mp4` (Wikimedia CC) | Standing | 50 | 20.0% | ✗ Walking |

The standing clip scores low because it is a close-up talking-head recording — YOLOv8n produces a partial upper-body crop that is out-of-distribution for a model trained on full-body pedestrian images. See §Limitations.

---

## Demo Video

`outputs/demo_mixed_annotated.mp4` — 36 seconds, 900 frames.

Segments: 0–12 s walking (OpenCV `vtest.avi` overhead pedestrians) → 12–36 s standing (Wikimedia podium clip).

Each person gets a **color-coded box** (🟢 Walking · 🔵 Standing · 🟠 Uncertain < 0.60), **track ID**, and **smoothed confidence**. FPS shown top-left.

---

## Limitations

1. **Single-frame ambiguity** — a mid-stride walker and a wide-stance standee look identical in one frame. The 15-frame temporal smoother reduces flicker but cannot infer true motion.
2. **Crop dependency** — model expects a full-body pedestrian crop. Partial crops (bust-shots, distant figures) shift the prediction distribution.
3. **Background shortcuts** — if standing and walking were recorded in different locations, the model may learn background rather than posture cues.
4. **Detector dependency** — frames where YOLOv8n misses the person produce no prediction.

## Future Work

Replace or augment the single-frame classifier with a **pose-sequence model**: extract 2D joint keypoints (YOLOv8n-pose or MediaPipe) over a 16–30 frame window and feed joint trajectories into an LSTM or 1D-CNN. This captures actual limb-swing motion and is invariant to clothing and background.
