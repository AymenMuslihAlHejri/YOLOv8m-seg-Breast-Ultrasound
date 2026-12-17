"""
Step 4: Full, consistent evaluation of ALL models on ALL test sets (unified split + BUS_UC).

Why this replaces 03_evaluate B / 07_eval_external:
  1. Predicted masks are taken with retina_masks=True (original image resolution). The old scripts resized
     letter-boxed 640-px masks to the image size, which slightly distorts/shifts masks of non-square images.
  2. mAP / Precision / Recall come from Ultralytics val() for EVERY scenario (07 used a hit-rate proxy
     called "mAP50", and a box P/R that ignored extra false positives -> not comparable with A-C).
  3. HD95 / ASD are computed on boundary pixels for every scenario (07 used all mask pixels -> underestimates).
  4. Missed lesions are handled explicitly: IoU = Dice = 0 for the image; HD95/ASD are undefined and are
     reported over detected images only, together with the detection rate.
  5. HD95 is also given as % of image diagonal (comparable across resolutions) and 95% bootstrap CIs are added.
Usage:  python step4_full_eval.py [seed]      (seed must match step3, default 0)
"""
import sys, json, csv, shutil, os
import numpy as np, cv2
from pathlib import Path
from scipy.ndimage import distance_transform_edt, binary_erosion
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

SEED  = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ROOT  = Path(r"D:/PhD/sable maam proposal 2025/Paper 2")
U     = ROOT / "yolo_data/unified"
RUNS  = ROOT / f"yolo_runs_unified_seed{SEED}"
BUSUC = ROOT / "04 BUS_UC"
UCDIR = ROOT / "eval_BUS_UC/yolo_ds"
OUT   = ROOT / f"eval_full_seed{SEED}"
DS    = ("busi", "buiid", "breast")
CONF, IOU_NMS, IMGSZ = 0.25, 0.7, 640
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# ---------------------------------------------------------------- metrics
def surface(m):  return m & ~binary_erosion(m)

def hd95_asd(pred, gt):
    sp, sg = surface(pred), surface(gt)
    if not sp.any() or not sg.any(): return np.nan, np.nan
    a = distance_transform_edt(~sg)[sp]      # pred boundary -> GT boundary
    b = distance_transform_edt(~sp)[sg]      # GT boundary  -> pred boundary
    return float(np.percentile(np.concatenate([a, b]), 95)), float((a.mean() + b.mean()) / 2)

def iou_dice(pred, gt):
    inter = np.logical_and(pred, gt).sum(); union = np.logical_or(pred, gt).sum()
    s = pred.sum() + gt.sum()
    return (inter / union if union else 0.0), (2 * inter / s if s else 0.0)

def load_gt(lbl, H, W):
    gt = np.zeros((H, W), np.uint8)
    for line in open(lbl):
        p = line.split()
        if len(p) < 7: continue
        pts = (np.array(p[1:], float).reshape(-1, 2) * [W, H]).astype(np.int32)
        cv2.fillPoly(gt, [pts], 1)
    return gt.astype(bool)

def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

# ---------------------------------------------------------------- BUS_UC -> YOLO format (same as 07)
def build_bus_uc():
    if (UCDIR / "dataset.yaml").exists(): return
    (UCDIR / "images").mkdir(parents=True, exist_ok=True); (UCDIR / "labels").mkdir(parents=True, exist_ok=True)
    n = 0
    for cid, cls in enumerate(("benign", "malignant")):
        for ip in sorted((BUSUC / cls / "images").iterdir()):
            if ip.suffix.lower() not in IMG_EXTS: continue
            mp = next((BUSUC / cls / "masks" / (ip.stem + e) for e in [ip.suffix] + list(IMG_EXTS)
                       if (BUSUC / cls / "masks" / (ip.stem + e)).exists()), None)
            img = cv2.imread(str(ip)); m = cv2.imread(str(mp), 0) if mp else None
            if img is None or m is None: continue
            H, W = img.shape[:2]
            cnt, _ = cv2.findContours(((m > 127) * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnt: continue
            c = max(cnt, key=cv2.contourArea); c = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True)
            if len(c) < 3: continue
            stem = f"{cls}_{ip.stem}"; cv2.imwrite(str(UCDIR / "images" / f"{stem}.png"), img)
            open(UCDIR / "labels" / f"{stem}.txt", "w").write(
                f"{cid} " + " ".join(f"{x/W:.6f} {y/H:.6f}" for x, y in c.reshape(-1, 2)) + "\n"); n += 1
    (UCDIR / "dataset.yaml").write_text(
        f"path: {UCDIR.as_posix()}\ntrain: images\nval: images\ntest: images\nnc: 2\nnames: ['benign','malignant']\n")
    print("BUS_UC prepared:", n, "images")

# ---------------------------------------------------------------- evaluation
def evaluate(model, name, tgt, yaml, img_dir, lbl_dir, per_image_rows):
    from ultralytics import YOLO
    v = model.val(data=str(yaml), split="test", imgsz=IMGSZ, batch=8, workers=0, plots=False, verbose=False)
    iou_l, dice_l, hd_l, asd_l, hdn_l, det = [], [], [], [], [], 0
    imgs = sorted(p for p in Path(img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    for ip in imgs:
        H, W = cv2.imread(str(ip)).shape[:2]
        gt = load_gt(Path(lbl_dir) / (ip.stem + ".txt"), H, W)
        r = model.predict(str(ip), imgsz=IMGSZ, conf=CONF, iou=IOU_NMS, retina_masks=True, device=0, verbose=False)[0]
        pred = np.zeros((H, W), bool)
        if r.masks is not None: pred = (r.masks.data.cpu().numpy() > 0.5).any(0)
        detected = bool(pred.any()); det += detected
        iou, dice = iou_dice(pred, gt); hd, asd = hd95_asd(pred, gt) if detected else (np.nan, np.nan)
        iou_l.append(iou); dice_l.append(dice); hd_l.append(hd); asd_l.append(asd)
        hdn_l.append(100 * hd / np.hypot(H, W) if detected else np.nan)
        per_image_rows.append([name, tgt, ip.name, H, W, detected, iou, dice, hd, asd])
    ok = ~np.isnan(hd_l)
    lo, hi = boot_ci(dice_l)
    return dict(train=name, test=tgt, n=len(imgs), detection_rate=det / len(imgs),
                mAP50=float(v.seg.map50), mAP50_95=float(v.seg.map), P=float(v.seg.mp), R=float(v.seg.mr),
                IoU=float(np.mean(iou_l)), Dice=float(np.mean(dice_l)), Dice_CI95_lo=lo, Dice_CI95_hi=hi,
                Dice_detected_only=float(np.mean(np.array(dice_l)[ok])) if ok.any() else np.nan,
                HD95_px=float(np.nanmean(hd_l)) if ok.any() else np.nan, ASD_px=float(np.nanmean(asd_l)) if ok.any() else np.nan,
                HD95_pct_diag=float(np.nanmean(hdn_l)) if ok.any() else np.nan, infer_ms=float(v.speed["inference"]))

if __name__ == "__main__":
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True); build_bus_uc()
    w = {d: RUNS / f"{d}_seg/weights/best.pt" for d in DS}
    c_seed = RUNS / "combined_seg/weights/best.pt"
    w["combined"] = c_seed if c_seed.exists() else ROOT / "yolo_runs/combined_seg_ep100/weights/best.pt"
    targets = {d: (U / f"{d}.yaml", U / d / "test/images", U / d / "test/labels") for d in DS}
    targets["bus_uc"] = (UCDIR / "dataset.yaml", UCDIR / "images", UCDIR / "labels")
    rows, per_img = [], []
    for name, wp in w.items():
        model = YOLO(str(wp))
        for tgt, (y, i, l) in targets.items():
            r = evaluate(model, name, tgt, y, i, l, per_img); rows.append(r)
            print(f"{name:9s}->{tgt:7s} n={r['n']:3d} mAP50={r['mAP50']:.3f} Dice={r['Dice']:.3f} "
                  f"[{r['Dice_CI95_lo']:.3f},{r['Dice_CI95_hi']:.3f}] IoU={r['IoU']:.3f} HD95={r['HD95_px']:.1f}px "
                  f"({r['HD95_pct_diag']:.1f}% diag) ASD={r['ASD_px']:.1f} det={r['detection_rate']:.2f} {r['infer_ms']:.1f}ms")
    with open(OUT / "matrix.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    with open(OUT / "per_image.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow("train test image H W detected iou dice hd95 asd".split()); wr.writerows(per_img)
    print("saved:", OUT)
