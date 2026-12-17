# ============================================================
#  Breast Ultrasound YOLO Pipeline — README
# ============================================================

## Overview

Complete pipeline لتطبيق YOLOv8 على 3 datasets لأورام الثدي:
- **BUSI** (Breast Ultrasound Images Dataset)
- **BUIID** (Breast Ultrasound Image Database)
- **BrEaST** (BrEaST Dataset)


---

## Installation

```bash
pip install ultralytics opencv-python scikit-learn numpy
```

---

## Project Structure

```
yolo_breast_ultrasound/
│
├── 01_prepare_datasets.py  
├── 02_train.py              
├── 03_evaluate.py          
├── 04_inference.py         
│
├── yolo_data/               
│   ├── detection/
│   │   ├── busi/ buiid/ breast/ combined/
│   │   │   └── train/ val/ test/ → images/ + labels/
│   ├── segmentation/
│   │   └── ...
│   └── configs/
│       ├── busi_det.yaml, busi_seg.yaml
│       ├── buiid_det.yaml, buiid_seg.yaml
│       ├── breast_det.yaml, breast_seg.yaml
│       └── combined_det.yaml, combined_seg.yaml
│
├── yolo_runs/               ←   
│   └── {scenario}_ep100/
│       └── weights/best.pt
│
└── yolo_results/            ←   
    ├── all_results.json
    └── all_results.csv
```

---

## Usage

#
```bash
python 01_prepare_datasets.py
```

---

### 2. التدريب
```bash
python 02_train.py
```


| Scenario       | Task        | Description                    |
|----------------|-------------|--------------------------------|
| busi_det       | Detection   | BUSI فقط                      |
| busi_seg       | Segmentation| BUSI فقط                      |
| buiid_det      | Detection   | BUIID فقط                     |
| buiid_seg      | Segmentation| BUIID فقط                     |
| breast_det     | Detection   | BrEaST فقط                    |
| breast_seg     | Segmentation| BrEaST فقط                    |
| combined_det   | Detection   | الـ 3 datasets معاً            |
| combined_seg   | Segmentation| الـ 3 datasets معاً            |

---

### 3. التقييم
```bash
python 03_evaluate.py
```

**Scenario A — Internal Test:**

**Scenario B — Cross-Dataset (Independent):**

```
[DETECTION]
Scenario   Train→Test             mAP50  mAP50-95       P       R
Internal   busi→busi             0.8210    0.6540  0.8900  0.7900
Cross      busi→buiid            0.6100    0.4800  0.7100  0.6200
Cross      combined→busi         0.8050    0.6400  0.8700  0.7800
```

---

```bash
python 04_inference.py
```

---

## Dataset Structure Expected

### BUSI
```
BUSI/
  benign/
    image.png
    image_mask.png
  malignant/
    ...
  normal/
    ...
```

### BUIID
```
BUIID/
  images/   → .png files
  masks/    → .png files
  labels.csv (columns: filename, class)
```

### BrEaST
```
BrEaST/
  images/   → .png files
  masks/    → .png files
  metadata.csv (columns: filename, pathology)
```

---

## Key Settings

| Parameter    | Value | Notes                          |
|--------------|-------|--------------------------------|
| Model        | YOLOv8m | يمكن تغييره: n/s/m/l/x     |
| Epochs       | 100   | مع early stopping (patience=20)|
| Image size   | 640   | مناسب للـ ultrasound           |
| Batch size   | 16    | خفّضه لـ 8 إذا GPU محدود      |
| Train split  | 70%   | قابل للتعديل في السكريبت      |
| Val split    | 15%   |                                |
| Test split   | 15%   |                                |

---

## Notes

- إذا dataset structure مختلف، عدّل دوال `collect_*_samples()` في السكريبت 1
- المقاييس المحسوبة: mAP50, mAP50-95, Precision, Recall
- للـ Segmentation: يضاف أيضاً mask-level mAP
