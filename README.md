# ============================================================
#  Breast Ultrasound YOLO Pipeline — README
# ============================================================

## Overview

Complete pipeline لتطبيق YOLOv8 على 3 datasets لأورام الثدي:
- **BUSI** (Breast Ultrasound Images Dataset)
- **BUIID** (Breast Ultrasound Image Database)
- **BrEaST** (BrEaST Dataset)

يدعم: Detection + Segmentation مع سيناريوهين للتقييم.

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
├── 01_prepare_datasets.py   ← تحضير البيانات وتحويل الـ masks
├── 02_train.py              ← التدريب (كل dataset + combined)
├── 03_evaluate.py           ← التقييم (internal + cross-dataset)
├── 04_inference.py          ← التنبؤ على صور جديدة
│
├── yolo_data/               ← يُنشأ من السكريبت 1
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
├── yolo_runs/               ← يُنشأ من التدريب
│   └── {scenario}_ep100/
│       └── weights/best.pt
│
└── yolo_results/            ← يُنشأ من التقييم
    ├── all_results.json
    └── all_results.csv
```

---

## Usage

### 1. تحضير البيانات
```bash
# عدّل مسارات datasets في 01_prepare_datasets.py أولاً
python 01_prepare_datasets.py
```

**مخرجات السكريبت:**
- تقسيم تلقائي: 70% train / 15% val / 15% test
- تحويل masks → bounding boxes (detection)
- تحويل masks → polygons (segmentation)
- إنشاء ملفات YAML لكل scenario

---

### 2. التدريب
```bash
python 02_train.py
```

**الـ scenarios التي يدربها:**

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
كل نموذج يُختبر على test set نفس الـ dataset اللي تدرب عليه.

**Scenario B — Cross-Dataset (Independent):**
نموذج مدرب على dataset A يُختبر على test set من dataset B.
يشمل أيضاً: نموذج combined يُختبر على كل dataset منفردة.

**مثال على النتائج:**
```
[DETECTION]
Scenario   Train→Test             mAP50  mAP50-95       P       R
Internal   busi→busi             0.8210    0.6540  0.8900  0.7900
Cross      busi→buiid            0.6100    0.4800  0.7100  0.6200
Cross      combined→busi         0.8050    0.6400  0.8700  0.7800
```

---

### 4. التنبؤ على صور جديدة
```bash
# ضع الصور في inference_input/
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
