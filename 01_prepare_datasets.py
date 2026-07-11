"""
=============================================================================
STEP 1: Dataset Preparation
=============================================================================
Datasets:
  - BUSI      (Breast Ultrasound Images Dataset)
  - BUIID     (Breast Ultrasound Image Database)  
  - BrEaST    (BrEaST Dataset)

Supports both:
  - Detection  (bounding boxes from masks)
  - Segmentation (polygon masks)

Expected input structure per dataset:
  dataset_root/
    images/         → .png / .jpg files
    masks/          → binary mask files (same name as image)

Output YOLO structure:
  yolo_data/
    detection/
      train/ val/ test/
        images/ labels/
    segmentation/
      train/ val/ test/
        images/ labels/
    configs/
      busi_det.yaml, buiid_det.yaml, breast_det.yaml
      busi_seg.yaml, buiid_seg.yaml, breast_seg.yaml
      combined_det.yaml, combined_seg.yaml
=============================================================================
"""

import os
import cv2
import numpy as np
import shutil
import random
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────────────────
# CONFIGURATION  ← عدّل المسارات هنا
# ─────────────────────────────────────────────────────────
DATASET_ROOTS = {
    "busi":   "/data/BUSI",     # ← ضع مسار BUSI هنا
    "buiid":  "/data/BUIID",    # ← ضع مسار BUIID هنا
    "breast": "/data/BrEaST",   # ← ضع مسار BrEaST هنا
}

OUTPUT_ROOT = "./yolo_data"

# Class mapping — عدّل حسب datasets
CLASS_NAMES = {
    "busi":   {"benign": 0, "malignant": 1, "normal": 2},
    "buiid":  {"benign": 0, "malignant": 1},
    "breast": {"benign": 0, "malignant": 1},
}

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────

def mask_to_bbox(mask):
    """Convert binary mask → YOLO bbox (cx, cy, w, h) normalized."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return None
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    H, W = mask.shape
    cx = ((cmin + cmax) / 2) / W
    cy = ((rmin + rmax) / 2) / H
    w  = (cmax - cmin) / W
    h  = (rmax - rmin) / H
    return cx, cy, w, h


def mask_to_polygon(mask, epsilon_factor=0.002):
    """Convert binary mask → YOLO segmentation polygon (normalized)."""
    H, W = mask.shape
    mask_u8 = (mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # Keep largest contour
    contour = max(contours, key=cv2.contourArea)
    epsilon = epsilon_factor * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    if len(approx) < 3:
        return None
    points = approx.reshape(-1, 2)
    normalized = []
    for x, y in points:
        normalized.extend([x / W, y / H])
    return normalized


def load_mask(mask_path):
    """Load mask image as binary numpy array."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    return (mask > 127).astype(np.uint8)


def write_yolo_label(label_path, class_id, coords):
    """Write one YOLO label line to file."""
    coords_str = " ".join(f"{v:.6f}" for v in coords)
    with open(label_path, "w") as f:
        f.write(f"{class_id} {coords_str}\n")


def copy_image(src, dst):
    shutil.copy2(src, dst)


def make_dirs(base):
    for split in ["train", "val", "test"]:
        (Path(base) / split / "images").mkdir(parents=True, exist_ok=True)
        (Path(base) / split / "labels").mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────
# DATASET LOADERS
# (Adapt these functions to your actual folder structure)
# ─────────────────────────────────────────────────────────

def collect_busi_samples(root):
    """
    BUSI structure:
      root/
        benign/
          image.png
          image_mask.png
        malignant/
          ...
        normal/
          ...
    """
    samples = []
    root = Path(root)
    class_map = CLASS_NAMES["busi"]
    for cls_name, cls_id in class_map.items():
        cls_dir = root / cls_name
        if not cls_dir.exists():
            print(f"  [WARN] {cls_dir} not found, skipping.")
            continue
        images = sorted([f for f in cls_dir.glob("*.png") if "_mask" not in f.name])
        for img_path in images:
            mask_path = cls_dir / img_path.name.replace(".png", "_mask.png")
            if not mask_path.exists():
                # Try jpg
                mask_path = cls_dir / img_path.name.replace(".png", "_mask.jpg")
            if mask_path.exists():
                samples.append({
                    "image": img_path,
                    "mask":  mask_path,
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "dataset": "busi"
                })
    return samples


def collect_buiid_samples(root):
    """
    BUIID structure:
      root/
        images/   → .png files
        masks/    → .png files (same stem)
        labels.csv (optional, with class info)
    Falls back to class_id=0 if no label file found.
    """
    samples = []
    root = Path(root)
    images_dir = root / "images"
    masks_dir  = root / "masks"
    if not images_dir.exists():
        print(f"  [WARN] {images_dir} not found.")
        return samples

    # Try to load labels CSV if exists
    label_map = {}
    csv_path = root / "labels.csv"
    if csv_path.exists():
        import csv
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Assumes columns: filename, class
                cls = row.get("class", "benign").lower()
                label_map[row["filename"]] = CLASS_NAMES["buiid"].get(cls, 0)

    for img_path in sorted(images_dir.glob("*.png")):
        mask_path = masks_dir / img_path.name
        if not mask_path.exists():
            mask_path = masks_dir / (img_path.stem + "_mask.png")
        if mask_path.exists():
            cls_id = label_map.get(img_path.name, 0)
            samples.append({
                "image": img_path,
                "mask":  mask_path,
                "class_id": cls_id,
                "dataset": "buiid"
            })
    return samples


def collect_breast_samples(root):
    """
    BrEaST structure:
      root/
        images/
        masks/
        metadata.csv  (with columns: filename, pathology)
    """
    samples = []
    root = Path(root)
    images_dir = root / "images"
    masks_dir  = root / "masks"
    if not images_dir.exists():
        print(f"  [WARN] {images_dir} not found.")
        return samples

    label_map = {}
    meta_path = root / "metadata.csv"
    if meta_path.exists():
        import csv
        with open(meta_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                pathology = row.get("pathology", "benign").lower()
                cls_id = CLASS_NAMES["breast"].get(pathology, 0)
                label_map[row.get("filename", "")] = cls_id

    for img_path in sorted(images_dir.glob("*.png")):
        mask_path = masks_dir / img_path.name
        if not mask_path.exists():
            mask_path = masks_dir / (img_path.stem + "_mask.png")
        if mask_path.exists():
            cls_id = label_map.get(img_path.name, 0)
            samples.append({
                "image": img_path,
                "mask":  mask_path,
                "class_id": cls_id,
                "dataset": "breast"
            })
    return samples


COLLECTORS = {
    "busi":   collect_busi_samples,
    "buiid":  collect_buiid_samples,
    "breast": collect_breast_samples,
}


# ─────────────────────────────────────────────────────────
# SPLIT & WRITE
# ─────────────────────────────────────────────────────────

def split_samples(samples):
    train, temp = train_test_split(samples, test_size=(VAL_RATIO + TEST_RATIO),
                                   random_state=RANDOM_SEED)
    val, test = train_test_split(temp, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
                                 random_state=RANDOM_SEED)
    return {"train": train, "val": val, "test": test}


def process_split(split_name, samples, out_det, out_seg, prefix=""):
    """Write images + detection labels + segmentation labels for one split."""
    n_ok = 0
    for s in samples:
        mask = load_mask(s["mask"])
        if mask is None:
            continue

        # Unique filename to avoid collisions across datasets
        stem = f"{s['dataset']}_{s['image'].stem}"
        img_ext = s["image"].suffix

        img_dst_det = Path(out_det) / split_name / "images" / f"{stem}{img_ext}"
        img_dst_seg = Path(out_seg) / split_name / "images" / f"{stem}{img_ext}"

        # Detection label
        bbox = mask_to_bbox(mask)
        if bbox:
            lbl_det = Path(out_det) / split_name / "labels" / f"{stem}.txt"
            write_yolo_label(lbl_det, s["class_id"], bbox)
            copy_image(s["image"], img_dst_det)

        # Segmentation label
        poly = mask_to_polygon(mask)
        if poly:
            lbl_seg = Path(out_seg) / split_name / "labels" / f"{stem}.txt"
            write_yolo_label(lbl_seg, s["class_id"], poly)
            copy_image(s["image"], img_dst_seg)

        n_ok += 1
    return n_ok


def write_yaml(path, train, val, test, nc, names, task="detect"):
    content = f"""# Auto-generated YOLO config
path: {str(Path(path).parent.parent.resolve())}
train: {train}
val:   {val}
test:  {test}

nc: {nc}
names: {names}

task: {task}
"""
    with open(path, "w") as f:
        f.write(content)


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Breast Ultrasound YOLO Dataset Preparation")
    print("=" * 60)

    all_samples   = {}
    all_combined  = []

    for ds_name, ds_root in DATASET_ROOTS.items():
        print(f"\n[{ds_name.upper()}] Loading from: {ds_root}")
        collector = COLLECTORS[ds_name]
        samples = collector(ds_root)
        print(f"  → Found {len(samples)} samples")
        all_samples[ds_name] = samples
        all_combined.extend(samples)

    print(f"\n[ALL] Total combined samples: {len(all_combined)}")

    # Prepare output dirs
    det_roots = {}
    seg_roots = {}
    for ds_name in list(DATASET_ROOTS.keys()) + ["combined"]:
        det_root = os.path.join(OUTPUT_ROOT, "detection",   ds_name)
        seg_root = os.path.join(OUTPUT_ROOT, "segmentation", ds_name)
        make_dirs(det_root)
        make_dirs(seg_root)
        det_roots[ds_name] = det_root
        seg_roots[ds_name] = seg_root

    configs_dir = Path(OUTPUT_ROOT) / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)

    # ── Per-dataset splits
    split_stats = {}
    for ds_name, samples in all_samples.items():
        print(f"\n[{ds_name.upper()}] Splitting & writing...")
        splits = split_samples(samples)
        nc     = len(CLASS_NAMES[ds_name])
        names  = list(CLASS_NAMES[ds_name].keys())
        split_stats[ds_name] = {k: len(v) for k, v in splits.items()}

        for split_name, split_samples_ in splits.items():
            n = process_split(split_name, split_samples_,
                              det_roots[ds_name], seg_roots[ds_name])
            print(f"  {split_name}: {n} samples processed")

        # YAML configs
        for task, root in [("detect", det_roots[ds_name]),
                           ("segment", seg_roots[ds_name])]:
            task_short = "det" if task == "detect" else "seg"
            yaml_path = configs_dir / f"{ds_name}_{task_short}.yaml"
            write_yaml(
                yaml_path,
                train=f"{task.replace('detect','detection').replace('segment','segmentation')}/{ds_name}/train/images",
                val  =f"{task.replace('detect','detection').replace('segment','segmentation')}/{ds_name}/val/images",
                test =f"{task.replace('detect','detection').replace('segment','segmentation')}/{ds_name}/test/images",
                nc=nc, names=names, task=task
            )

    # ── Combined dataset
    print(f"\n[COMBINED] Splitting & writing...")
    combined_splits = split_samples(all_combined)
    split_stats["combined"] = {k: len(v) for k, v in combined_splits.items()}
    nc_all    = 3  # benign, malignant, normal
    names_all = ["benign", "malignant", "normal"]

    for split_name, split_samples_ in combined_splits.items():
        n = process_split(split_name, split_samples_,
                          det_roots["combined"], seg_roots["combined"])
        print(f"  {split_name}: {n} samples processed")

    for task in ["detect", "segment"]:
        task_short = "det" if task == "detect" else "seg"
        folder = "detection" if task == "detect" else "segmentation"
        yaml_path = configs_dir / f"combined_{task_short}.yaml"
        write_yaml(
            yaml_path,
            train=f"{folder}/combined/train/images",
            val  =f"{folder}/combined/val/images",
            test =f"{folder}/combined/test/images",
            nc=nc_all, names=names_all, task=task
        )

    # ── Summary
    print("\n" + "=" * 60)
    print("  SPLIT SUMMARY")
    print("=" * 60)
    print(f"{'Dataset':<12} {'Train':>7} {'Val':>7} {'Test':>7} {'Total':>7}")
    print("-" * 44)
    for ds, stats in split_stats.items():
        total = sum(stats.values())
        print(f"{ds:<12} {stats['train']:>7} {stats['val']:>7} {stats['test']:>7} {total:>7}")

    # Save split stats
    stats_path = Path(OUTPUT_ROOT) / "split_stats.json"
    with open(stats_path, "w") as f:
        json.dump(split_stats, f, indent=2)
    print(f"\n✓ Stats saved to: {stats_path}")
    print(f"✓ YAML configs saved to: {configs_dir}")
    print(f"✓ Data saved to: {OUTPUT_ROOT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
