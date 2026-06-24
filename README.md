# Apple Detection in Orchard Images: Traditional CV vs. YOLOv8

Detection and counting of apples in orchard images, comparing two approaches:

1. **Traditional image processing** — an unsupervised pipeline (HSV colour
   segmentation, morphology, watershed, contour circle-fitting, LBP texture).
2. **Deep learning** — a **YOLOv8** detector trained on the MinneApple dataset.

This repository accompanies the project report *"Apple Detection Using
Traditional Image Processing Techniques"* and the YOLOv8 detection study.

---

## Results (YOLOv8, validation set)

| Metric        | Value  |
|---------------|--------|
| Precision     | 0.867  |
| Recall        | 0.807  |
| **mAP@0.5**   | **0.877** (peak 0.883) |
| mAP@0.5:0.95  | 0.511  |

The shipped model (`models/best.pt`) is the best checkpoint by validation
fitness. On the held-out test set it produced **23,439 apple detections**
(see `results/detection_results.csv`). Training curves and the confusion
matrix are in `results/training/`.

---

## Repository structure

```
CV_final/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── models/
│   └── best.pt                 # trained YOLOv8 weights (~21 MB, cross-verified)
├── traditional/
│   ├── apple_detection_traditional.ipynb   # original (Colab) notebook
│   └── apple_detection_traditional.py      # runnable, de-Colab'd script
├── yolo/
│   ├── train_yolov8.ipynb      # training / validation pipeline
│   └── detect.py               # inference + CSV export
└── results/
    ├── detection_results.csv   # per-detection boxes on the test set
    └── training/               # results.csv, results.png, PR_curve, confusion_matrix
```

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The trained weights (`models/best.pt`, ~21 MB) are committed directly. If you
later add larger weights, consider tracking `*.pt` with
[Git LFS](https://git-lfs.com/).

---

## Usage

### 1. Traditional pipeline (no training required)

```bash
cd traditional
python apple_detection_traditional.py --source path/to/image_or_dir --out outputs
```

Saves annotated images plus an intermediate-stages panel (HSV masks, watershed,
Canny edges, LBP, final detections). Pass `--no-panel` to skip the panel.

### 2. YOLOv8 inference

```bash
cd yolo
python detect.py --weights ../models/best.pt --source path/to/image_or_dir --out outputs
```

Writes annotated images and `detection_results.csv` (class, bounding box,
confidence, and total apple count).

### 3. Retraining YOLOv8

Open `yolo/train_yolov8.ipynb` (designed for Google Colab with a GPU). It
downloads the dataset from Roboflow and trains YOLOv8.

> **The dataset is pulled from Roboflow using an API key.** The key has been
> removed from the notebook — set it as an environment variable before running:
> ```python
> import os
> os.environ["ROBOFLOW_API_KEY"] = "<your-roboflow-api-key>"
> ```

---

## Dataset

- **MinneApple** apple-detection dataset, accessed via
  [Roboflow Universe](https://universe.roboflow.com/dissertation-bqltf/apple-detection-tg6vd)
  (license: CC BY 4.0). Single class: `apple`.
- The dataset is **not** included in this repository; download it via the
  training notebook.

## Method summary

**Traditional pipeline:** RGB→HSV → dual red-range colour masks → morphological
opening/closing → bilateral filtering → distance transform + watershed (to
split touching apples) → Canny + contour circle-fitting (radius 5–50 px) → LBP
texture descriptor.

**YOLOv8:** transfer-learned from `yolov8n.pt`, image size 720, trained with
mosaic/augmentation on MinneApple, early stopping (patience 20).

---

## Notes & attribution

- The YOLOv8 training workflow was adapted from the open-source
  *Apple-Detection-in-MinneApple-Dataset-with-YOLOv8* project; please consult
  that project's license for reuse of the training code.
- Trained with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).

## License

Released under the [MIT License](LICENSE). Note that the dataset (CC BY 4.0) and
any third-party training code retain their own licenses.
