"""
=============================================================================
External Evaluation — BUS_UC Dataset
=============================================================================
يقيّم النموذج المدرّب مسبقاً على داتا جديدة لم يرها من قبل

الخطوات:
  1. قراءة الصور والـ GT masks من BUS_UC
  2. تحويل الـ masks إلى YOLO format مؤقتاً
  3. تشغيل YOLO predict → الحصول على predicted masks + boxes
  4. حساب المقاييس:
       Box: P, R, mAP50, mAP50-95
       Mask: IoU (Dice, HD95, ASD إضافية)
  5. حفظ النتائج + صور مقارنة GT vs Pred

هيكل BUS_UC:
  root/
    benign/
      images/  01.png ...
      masks/   01.png ...
    malignant/
      images/  01.png ...
      masks/   01.png ...
=============================================================================
"""

import os, json, cv2, shutil
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import torch

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS']       = '1'

# ─────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────
WEIGHTS_PATH = r"D:/PhD/sable maam proposal 2025/Paper 2/yolo_runs/combined_seg_ep100/weights/best.pt"
BUS_UC_ROOT  = r"D:/PhD/sable maam proposal 2025/Paper 2/04 BUS_UC"
OUTPUT_DIR   = r"D:/PhD/sable maam proposal 2025/Paper 2/eval_BUS_UC"
YOLO_TMP     = r"D:/PhD/sable maam proposal 2025/Paper 2/eval_BUS_UC/yolo_tmp"

CLASS_NAMES  = ["benign", "malignant"]
CLASS_MAP    = {"benign": 0, "malignant": 1}
IMG_SIZE     = 640
CONF_THRESH  = 0.25
IOU_THRESH   = 0.45
DEVICE       = 0
IMG_EXTS     = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ─────────────────────────────────────────────────────────
# STEP 1: جمع الصور والـ masks
# ─────────────────────────────────────────────────────────
def collect_samples(root):
    samples = []
    root = Path(root)
    for cls_name in ["benign", "malignant"]:
        cls_id   = CLASS_MAP[cls_name]
        img_dir  = root / cls_name / "images"
        mask_dir = root / cls_name / "masks"
        if not img_dir.exists():
            print(f"  [WARN] Not found: {img_dir}")
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            # البحث عن الـ mask بنفس الاسم
            mask_path = mask_dir / img_path.name
            if not mask_path.exists():
                # جرّب امتدادات مختلفة
                for ext in IMG_EXTS:
                    candidate = mask_dir / (img_path.stem + ext)
                    if candidate.exists():
                        mask_path = candidate
                        break
            if not mask_path.exists():
                print(f"  [WARN] No mask for: {img_path.name}")
                continue
            samples.append({
                "image":    img_path,
                "mask":     mask_path,
                "cls_id":   cls_id,
                "cls_name": cls_name,
            })
    print(f"  Collected {len(samples)} samples")
    for cls in ["benign", "malignant"]:
        n = sum(1 for s in samples if s["cls_name"] == cls)
        print(f"    {cls}: {n}")
    return samples


# ─────────────────────────────────────────────────────────
# STEP 2: تحويل masks إلى YOLO label format مؤقتاً
# ─────────────────────────────────────────────────────────
def mask_to_yolo_seg(mask_path, cls_id, img_w, img_h):
    """mask PNG → YOLO segmentation label string"""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    mask_bin = (mask > 127).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    epsilon = 0.002 * cv2.arcLength(contour, True)
    approx  = cv2.approxPolyDP(contour, epsilon, True)
    if len(approx) < 3:
        return None
    pts = approx.reshape(-1, 2)
    coords = " ".join(f"{x/img_w:.6f} {y/img_h:.6f}" for x, y in pts)
    return f"{cls_id} {coords}"


def mask_to_bbox(mask_path, cls_id, img_w, img_h):
    """mask PNG → YOLO detection label string"""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    rows = np.any(mask > 127, axis=1)
    cols = np.any(mask > 127, axis=0)
    if not rows.any():
        return None
    r1, r2 = np.where(rows)[0][[0, -1]]
    c1, c2 = np.where(cols)[0][[0, -1]]
    cx = ((c1+c2)/2) / img_w
    cy = ((r1+r2)/2) / img_h
    w  = (c2-c1) / img_w
    h  = (r2-r1) / img_h
    return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def prepare_yolo_dataset(samples, tmp_dir):
    """ينشئ dataset مؤقت بـ YOLO format للـ val"""
    tmp = Path(tmp_dir)
    img_out  = tmp / "images"
    lbl_out  = tmp / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    valid = []
    for s in samples:
        img = cv2.imread(str(s["image"]))
        if img is None:
            continue
        h, w = img.shape[:2]

        # اسم فريد يتجنب التعارض
        stem     = f"{s['cls_name']}_{s['image'].stem}"
        img_dst  = img_out / f"{stem}.png"
        lbl_dst  = lbl_out / f"{stem}.txt"

        # نسخ الصورة
        cv2.imwrite(str(img_dst), img)

        # كتابة الـ label (seg + bbox معاً)
        seg_lbl  = mask_to_yolo_seg(s["mask"], s["cls_id"], w, h)
        if seg_lbl:
            with open(lbl_dst, "w") as f:
                f.write(seg_lbl + "\n")
            valid.append({**s, "stem": stem, "orig_h": h, "orig_w": w})

    print(f"  Prepared {len(valid)} valid samples in YOLO format")
    return valid


def write_yaml(tmp_dir, nc, names):
    yaml_path = Path(tmp_dir) / "dataset.yaml"
    content   = f"""path: {str(Path(tmp_dir).resolve())}
train: images
val:   images
test:  images

nc: {nc}
names: {names}
task: segment
"""
    with open(yaml_path, "w") as f:
        f.write(content)
    return str(yaml_path)


# ─────────────────────────────────────────────────────────
# STEP 3: حساب المقاييس image-by-image
# ─────────────────────────────────────────────────────────
def compute_iou(pred_mask, gt_mask):
    eps   = 1e-7
    inter = ((pred_mask > 0) & (gt_mask > 0)).sum()
    union = ((pred_mask > 0) | (gt_mask > 0)).sum()
    return float((inter + eps) / (union + eps))


def compute_dice(pred_mask, gt_mask):
    eps   = 1e-7
    inter = ((pred_mask > 0) & (gt_mask > 0)).sum()
    return float((2 * inter + eps) / (pred_mask.sum() + gt_mask.sum() + eps))


def compute_hd95_asd(pred_mask, gt_mask):
    try:
        from scipy.ndimage import distance_transform_edt
        pred_b = pred_mask > 0
        gt_b   = gt_mask   > 0
        if not pred_b.any() or not gt_b.any():
            return None, None
        dt_pred = distance_transform_edt(~pred_b)
        dt_gt   = distance_transform_edt(~gt_b)
        hd95    = float(np.percentile(
            np.concatenate([dt_pred[gt_b], dt_gt[pred_b]]), 95))
        asd     = float((dt_pred[gt_b].mean() + dt_gt[pred_b].mean()) / 2)
        return hd95, asd
    except Exception:
        return None, None


def box_iou_single(boxA, boxB):
    """IoU بين boxين [x1,y1,x2,y2]"""
    xA = max(boxA[0], boxB[0]);  yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]);  yB = min(boxA[3], boxB[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    aA    = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    aB    = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    union = aA + aB - inter
    return inter / union if union > 0 else 0.0


# ─────────────────────────────────────────────────────────
# STEP 4: التقييم الكامل
# ─────────────────────────────────────────────────────────
def evaluate(samples, weights_path, output_dir):

    model     = YOLO(weights_path)
    out       = Path(output_dir)
    vis_dir   = out / "visualizations"
    mask_dir  = out / "pred_masks"
    for d in [vis_dir, mask_dir]:
        d.mkdir(parents=True, exist_ok=True)

    per_image_results = []
    tp_box = {0: 0, 1: 0};  fp_box = {0: 0, 1: 0};  fn_box = {0: 0, 1: 0}
    iou_thresh_map = [0.5 + 0.05*i for i in range(10)]   # 0.5→0.95

    print(f"\n  Evaluating {len(samples)} images...")

    for s in samples:
        # ── Predict
        results  = model.predict(
            source  = str(s["image"]),
            conf    = CONF_THRESH,
            iou     = IOU_THRESH,
            imgsz   = IMG_SIZE,
            device  = DEVICE,
            task    = "segment",
            verbose = False,
        )
        result   = results[0]
        orig_h, orig_w = s["orig_h"], s["orig_w"]

        # ── GT mask (binary)
        gt_mask  = cv2.imread(str(s["mask"]), cv2.IMREAD_GRAYSCALE)
        gt_mask  = (cv2.resize(gt_mask, (orig_w, orig_h)) > 127).astype(np.uint8)

        # ── GT bbox من الـ mask
        rows = np.any(gt_mask, axis=1); cols = np.any(gt_mask, axis=0)
        if rows.any():
            r1,r2 = np.where(rows)[0][[0,-1]]; c1,c2 = np.where(cols)[0][[0,-1]]
            gt_box = [int(c1), int(r1), int(c2), int(r2)]
        else:
            gt_box = None

        cls_id = s["cls_id"]
        rec    = {
            "image":    s["image"].name,
            "class":    s["cls_name"],
            "gt_box":   gt_box,
        }

        # ── Best matching prediction
        best_mask_iou = 0.0
        best_box_iou  = 0.0
        pred_mask_combined = np.zeros((orig_h, orig_w), dtype=np.uint8)

        matched = False
        for i, box in enumerate(result.boxes):
            pred_cls = int(box.cls.item())
            conf     = float(box.conf.item())
            pred_box = [round(v) for v in box.xyxy[0].tolist()]

            # Predicted mask
            if result.masks is not None and i < len(result.masks):
                pm = result.masks.data[i].cpu().numpy()
                pm_resized = cv2.resize(pm.astype(np.float32), (orig_w, orig_h))
                pm_bin = (pm_resized > 0.5).astype(np.uint8)
            else:
                pm_bin = np.zeros((orig_h, orig_w), dtype=np.uint8)

            # فقط نهتم بنفس الـ class
            if pred_cls == cls_id:
                miou = compute_iou(pm_bin, gt_mask)
                biou = box_iou_single(pred_box, gt_box) if gt_box else 0.0
                if miou > best_mask_iou:
                    best_mask_iou      = miou
                    best_box_iou       = biou
                    pred_mask_combined = pm_bin
                    rec["pred_conf"]   = round(conf, 4)
                    rec["pred_box"]    = pred_box
                    matched            = True

        # ── Detection TP/FP/FN
        if matched and best_box_iou >= 0.5:
            tp_box[cls_id] += 1
        elif matched:
            fp_box[cls_id] += 1
        else:
            fn_box[cls_id] += 1

        # ── Mask metrics
        rec["mask_iou"]  = round(best_mask_iou, 4)
        rec["mask_dice"] = round(compute_dice(pred_mask_combined, gt_mask), 4)
        hd95, asd        = compute_hd95_asd(pred_mask_combined, gt_mask)
        rec["hd95"]      = round(hd95, 4) if hd95 else None
        rec["asd"]       = round(asd,  4) if asd  else None
        rec["detected"]  = matched

        per_image_results.append(rec)

        # ── حفظ Predicted mask
        mask_out = mask_dir / s["cls_name"] / f"{s['stem']}_pred_mask.png"
        mask_out.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(mask_out), pred_mask_combined * 255)

        # ── Visualization: GT vs Pred جنب بجنب
        orig_img = cv2.imread(str(s["image"]))
        if orig_img is not None:
            orig_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
            h, w     = orig_rgb.shape[:2]

            # GT overlay (أخضر)
            gt_vis   = orig_img.copy()
            gt_vis[gt_mask > 0] = (
                gt_vis[gt_mask > 0] * 0.5 +
                np.array([0, 200, 0]) * 0.5
            ).astype(np.uint8)
            cv2.putText(gt_vis, "GT", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            # Pred overlay (أحمر/أزرق)
            color    = (0, 0, 255) if s["cls_name"] == "malignant" else (255, 180, 0)
            pred_vis = orig_img.copy()
            pred_vis[pred_mask_combined > 0] = (
                pred_vis[pred_mask_combined > 0] * 0.5 +
                np.array(color) * 0.5
            ).astype(np.uint8)
            label_txt = f"Pred {rec.get('pred_conf', 0):.2f} | IoU={rec['mask_iou']:.3f}"
            cv2.putText(pred_vis, label_txt, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            # دمج
            combined = np.hstack([gt_vis, pred_vis])
            vis_path = vis_dir / s["cls_name"] / f"{s['stem']}_compare.png"
            vis_path.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(vis_path), combined)

    del model
    torch.cuda.empty_cache()
    return per_image_results, tp_box, fp_box, fn_box


# ─────────────────────────────────────────────────────────
# STEP 5: حساب mAP وطباعة النتائج
# ─────────────────────────────────────────────────────────
def compute_summary(per_image, tp_box, fp_box, fn_box):
    eps = 1e-7
    summary = {}

    for cls_name, cls_id in CLASS_MAP.items():
        cls_res = [r for r in per_image if r["class"] == cls_name]
        n       = len(cls_res)
        if n == 0:
            continue

        # Box metrics
        tp = tp_box[cls_id]; fp = fp_box[cls_id]; fn = fn_box[cls_id]
        prec = (tp + eps) / (tp + fp + eps)
        rec  = (tp + eps) / (tp + fn + eps)

        # Approximate mAP50 (precision × recall proxy)
        iou_vals   = [r["mask_iou"] for r in cls_res]
        map50      = np.mean([1.0 if v >= 0.5 else 0.0 for v in iou_vals])
        map50_95   = np.mean([np.mean([1.0 if v >= t else 0.0
                                       for t in np.arange(0.5, 1.0, 0.05)])
                              for v in iou_vals])

        mask_iou   = np.mean([r["mask_iou"]  for r in cls_res])
        mask_dice  = np.mean([r["mask_dice"] for r in cls_res])
        hd95_vals  = [r["hd95"] for r in cls_res if r["hd95"] is not None]
        asd_vals   = [r["asd"]  for r in cls_res if r["asd"]  is not None]

        summary[cls_name] = {
            "n":          n,
            "Box_P":      round(prec, 4),
            "Box_R":      round(rec,  4),
            "mAP50":      round(float(map50),    4),
            "mAP50_95":   round(float(map50_95), 4),
            "Mask_IoU":   round(float(mask_iou),  4),
            "Mask_Dice":  round(float(mask_dice), 4),
            "HD95":       round(float(np.mean(hd95_vals)), 4) if hd95_vals else None,
            "ASD":        round(float(np.mean(asd_vals)),  4) if asd_vals  else None,
        }

    # Overall
    all_iou  = [r["mask_iou"]  for r in per_image]
    all_dice = [r["mask_dice"] for r in per_image]
    all_hd   = [r["hd95"] for r in per_image if r["hd95"]]
    all_asd  = [r["asd"]  for r in per_image if r["asd"]]
    all_map50    = np.mean([1.0 if v >= 0.5  else 0.0 for v in all_iou])
    all_map5095  = np.mean([np.mean([1.0 if v >= t else 0.0
                                     for t in np.arange(0.5,1.0,0.05)])
                            for v in all_iou])
    tp_all = sum(tp_box.values()); fp_all = sum(fp_box.values()); fn_all = sum(fn_box.values())
    summary["all"] = {
        "n":          len(per_image),
        "Box_P":      round((tp_all+eps)/(tp_all+fp_all+eps), 4),
        "Box_R":      round((tp_all+eps)/(tp_all+fn_all+eps), 4),
        "mAP50":      round(float(all_map50),   4),
        "mAP50_95":   round(float(all_map5095), 4),
        "Mask_IoU":   round(float(np.mean(all_iou)),  4),
        "Mask_Dice":  round(float(np.mean(all_dice)), 4),
        "HD95":       round(float(np.mean(all_hd)),  4) if all_hd  else None,
        "ASD":        round(float(np.mean(all_asd)), 4) if all_asd else None,
    }
    return summary


def print_summary(summary):
    print("\n" + "="*75)
    print("  EVALUATION RESULTS — BUS_UC (Zero-shot / Independent Test)")
    print("="*75)
    print(f"{'Class':<12} {'N':>5} {'Box_P':>7} {'Box_R':>7} "
          f"{'mAP50':>7} {'mAP50-95':>9} {'IoU':>7} {'Dice':>7} "
          f"{'HD95':>7} {'ASD':>7}")
    print("-"*75)
    for cls, m in summary.items():
        hd  = f"{m['HD95']:.4f}" if m["HD95"] else "  N/A "
        asd = f"{m['ASD']:.4f}"  if m["ASD"]  else "  N/A "
        print(f"{cls:<12} {m['n']:>5} {m['Box_P']:>7.4f} {m['Box_R']:>7.4f} "
              f"{m['mAP50']:>7.4f} {m['mAP50_95']:>9.4f} "
              f"{m['Mask_IoU']:>7.4f} {m['Mask_Dice']:>7.4f} "
              f"{hd:>7} {asd:>7}")
    print("="*75)


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────
def main():
    print("="*60)
    print("  YOLOv8 External Evaluation — BUS_UC")
    print("="*60)
    print(f"  Weights : {WEIGHTS_PATH}")
    print(f"  Data    : {BUS_UC_ROOT}")
    print(f"  Output  : {OUTPUT_DIR}")

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # 1. جمع الصور
    print("\n[1] Collecting samples...")
    samples = collect_samples(BUS_UC_ROOT)
    if not samples:
        print("[ERROR] No samples found. Check BUS_UC_ROOT path.")
        return

    # 2. تحضير YOLO format مؤقت
    print("\n[2] Preparing YOLO dataset format...")
    valid_samples = prepare_yolo_dataset(samples, YOLO_TMP)

    # 3. التقييم image-by-image
    print("\n[3] Running evaluation...")
    per_image, tp_box, fp_box, fn_box = evaluate(
        valid_samples, WEIGHTS_PATH, OUTPUT_DIR
    )

    # 4. ملخص النتائج
    summary = compute_summary(per_image, tp_box, fp_box, fn_box)
    print_summary(summary)

    # 5. حفظ النتائج
    # NumpyEncoder: يحوّل numpy types إلى Python native قبل الحفظ
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):  return int(obj)
            if isinstance(obj, np.floating): return float(obj)
            if isinstance(obj, np.ndarray):  return obj.tolist()
            if isinstance(obj, np.bool_):    return bool(obj)
            return super().default(obj)

    results_path = Path(OUTPUT_DIR) / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump({
            "weights":     WEIGHTS_PATH,
            "dataset":     BUS_UC_ROOT,
            "summary":     summary,
            "per_image":   per_image,
        }, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

    print(f"\n✓ Results saved : {results_path}")
    print(f"✓ Visualizations: {OUTPUT_DIR}/visualizations/")
    print(f"✓ Pred masks    : {OUTPUT_DIR}/pred_masks/")

    # 6. تنظيف الـ tmp
    if Path(YOLO_TMP).exists():
        shutil.rmtree(YOLO_TMP)


if __name__ == "__main__":
    main()
