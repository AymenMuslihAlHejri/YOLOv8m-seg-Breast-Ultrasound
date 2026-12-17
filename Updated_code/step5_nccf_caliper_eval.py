"""
Step 5: Honest evaluation of the NCCF clinical images against the radiologists' CALIPER (cross-line) markers.

Reference used (no pixel-level GT exists):
  - Caliper box  : extremes of the radiologist's two orthogonal measurement lines (yellow dots), detected with
                   the SAME detect_crosslines() used in After_crop_Crosslines.ipynb (type_A only; type_B images,
                   whose calipers are drawn in a separate bottom panel, are reported but excluded from the main analysis).
  - Pseudo-mask  : the semi-automatic Otsu mask inside the caliper ellipse (*_mask.png) -> SECONDARY, labelled as such.
Metrics per image (class-agnostic segmentation):
  detected, centre_hit (caliper intersection inside predicted mask), box_IoU (pred-mask bbox vs caliper box),
  width/height error (% of caliper diameters), Dice vs pseudo-mask.
Image-level class agreement (top-confidence detection vs folder label) is reported for transparency only.
Everything is summarised at image level AND patient level (images of one patient are not independent),
with 95% CIs from a patient-level (cluster) bootstrap.
Caliper detection covers BOTH caliper colours (yellow + green/cyan); a reference is used only if it passes the
pre-existing validate_extraction() rule (semi-axes >= 20 px, aspect ratio >= 0.1).
Usage: python step5_nccf_caliper_eval.py                       (default: inference_input 2, 100 images)
       python step5_nccf_caliper_eval.py "D:/.../inference_input"  (the 151-image set)
"""
import os, csv, json
import numpy as np, cv2
from pathlib import Path
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT    = Path(r"D:/PhD/sable maam proposal 2025/Paper 2")
import sys
DATA    = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "inference_input 2"   # folder with benign/ and malignant/
PMAP_CSV = ROOT / "inference_input" / "processing_results.csv"   # file -> patient folder (from After_crop_Crosslines)
WEIGHTS = {"combined_seed0": ROOT / "yolo_runs/combined_seg_ep100/weights/best.pt",
           "combined_seed1": ROOT / "yolo_runs_unified_seed1/combined_seg/weights/best.pt",
           "combined_seed2": ROOT / "yolo_runs_unified_seed2/combined_seg/weights/best.pt"}
OUT     = ROOT / "eval_NCCF"
SKIP    = ("_mask", "_crop_overlay", "_crop", "_crop_mask", "_anon")
EXTS    = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
HSV_LOWER, HSV_UPPER = np.array([28, 20, 160]), np.array([40, 110, 255])          # yellow caliper (usually horizontal)
CYAN_LOWER, CYAN_UPPER = np.array([50, 25, 110]), np.array([95, 255, 255])        # green/cyan caliper (often the vertical one)

def detect_crosslines(img_color, img_gray):          # same logic as After_crop_Crosslines.ipynb; extremes taken on undilated dots
    h, w = img_gray.shape
    row_means = np.mean(img_gray, axis=1)
    black_rows = np.where(row_means[h // 3:] < 5)[0]
    if len(black_rows) > h * 0.10:
        split_row = h // 3 + int(black_rows[0]); bottom = img_gray[split_row:, :]
        _, white = cv2.threshold(bottom, 80, 255, cv2.THRESH_BINARY)
        white = cv2.dilate(white, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=2)
        wy, wx = np.where(white > 0)
        if len(wx) >= 20:
            x0, x1 = int(wx.min()), int(wx.max()); bh, th = h - split_row, split_row
            y0, y1 = int(wy.min() / bh * th), int(wy.max() / bh * th)
            if (x1 - x0) // 2 > 5 and (y1 - y0) // 2 > 5: return (x0, y0, x1, y1), "type_B"
    hsv = cv2.cvtColor(img_color, cv2.COLOR_BGR2HSV)
    raw = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER) | cv2.inRange(hsv, CYAN_LOWER, CYAN_UPPER)   # both caliper colours
    yel = cv2.dilate(raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=3)
    n, lab, st, _ = cv2.connectedComponentsWithStats(yel, 8)
    if n > 2: yel = np.where(lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]), 255, 0).astype(np.uint8)
    yy, xx = np.where((yel > 0) & (raw > 0))   # extremes of the actual caliper dots (dilation only used to group them)
    if len(xx) < 15: return None, None
    x0, x1, y0, y1 = int(xx.min()), int(xx.max()), int(yy.min()), int(yy.max())
    if (x1 - x0) // 2 > 5 and (y1 - y0) // 2 > 5: return (x0, y0, x1, y1), "type_A"
    return None, None

def bbox(m):
    ys, xs = np.where(m)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None

def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def dice(a, b):
    s = a.sum() + b.sum(); return 2 * np.logical_and(a, b).sum() / s if s else np.nan

def cluster_boot(vals, groups, n=2000, seed=0):
    vals, groups = np.asarray(vals, float), np.asarray(groups); ok = ~np.isnan(vals)
    vals, groups = vals[ok], groups[ok]
    if len(vals) == 0: return float("nan"), float("nan")
    ug = np.unique(groups); rng = np.random.default_rng(seed)
    idx = {g: np.where(groups == g)[0] for g in ug}; ms = []
    for _ in range(n):
        s = rng.choice(ug, len(ug)); ms.append(np.mean(np.concatenate([vals[idx[g]] for g in s])))
    return float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))

if __name__ == "__main__":
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    pmap = {}
    if PMAP_CSV.exists():
        for r in csv.DictReader(open(PMAP_CSV, encoding="utf-8-sig"), delimiter=";" if ";" in open(PMAP_CSV, encoding="utf-8-sig").readline() else ","):
            parts = r["relative_path"].replace("/", "\\").split("\\")
            if len(parts) >= 3: pmap[r["file"]] = parts[-2]
    print("patient map entries:", len(pmap))
    imgs = [p for p in sorted(DATA.rglob("*")) if p.suffix.lower() in EXTS and not any(p.stem.endswith(s) for s in SKIP)]
    print("NCCF images:", len(imgs))
    for mname, wp in WEIGHTS.items():
        model, rows = YOLO(str(wp)), []
        for ip in imgs:
            rel = ip.relative_to(DATA).parts; label = rel[0].lower()
            patient = ip.parent.name if ip.parent.name.lower() not in ("benign", "malignant") else pmap.get(ip.name, "unk_" + ip.stem)
            img = cv2.imread(str(ip)); H, W = img.shape[:2]
            cal, ctype = detect_crosslines(img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            r = model.predict(str(ip), imgsz=640, conf=0.25, iou=0.7, retina_masks=True, device=0, verbose=False)[0]
            pred = (r.masks.data.cpu().numpy() > 0.5).any(0) if r.masks is not None else np.zeros((H, W), bool)
            top_cls = r.names[int(r.boxes.cls[r.boxes.conf.argmax()])] if len(r.boxes) else "none"
            pm_path = ip.parent / f"{ip.stem}_mask.png"; pseudo = cv2.imread(str(pm_path), 0) if pm_path.exists() else None
            valid = None
            if cal is not None:
                a_, b_ = (cal[2] - cal[0]) / 2, (cal[3] - cal[1]) / 2
                valid = bool(min(a_, b_) >= 20 and min(a_, b_) / max(a_, b_) >= 0.1)   # rule of validate_extraction()
            row = dict(model=mname, image=str(Path(*rel)), patient=patient, label=label, caliper_type=ctype, caliper_valid=valid,
                       detected=bool(pred.any()), top_class=top_cls, class_agree=(top_cls == label))
            pb = bbox(pred)
            if cal is not None and pb is not None:
                cx, cy = (cal[0] + cal[2]) // 2, (cal[1] + cal[3]) // 2
                cw, ch = cal[2] - cal[0], cal[3] - cal[1]
                cy_, cx_ = min(cy, H - 1), min(cx, W - 1)
                ncomp, lab = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
                comp = (lab == lab[cy_, cx_]) if pred[cy_, cx_] else np.zeros_like(pred)
                qb = bbox(comp)
                row.update(centre_hit=bool(pred[cy_, cx_]), n_pred_components=int(ncomp - 1),
                           box_iou=box_iou(qb, cal) if qb else 0.0, box_iou_union=box_iou(pb, cal),
                           width_err_pct=100 * abs((qb[2] - qb[0]) - cw) / cw if qb else np.nan,
                           height_err_pct=100 * abs((qb[3] - qb[1]) - ch) / ch if qb else np.nan,
                           width_bias_pct=100 * ((qb[2] - qb[0]) - cw) / cw if qb else np.nan,
                           height_bias_pct=100 * ((qb[3] - qb[1]) - ch) / ch if qb else np.nan)
            elif cal is not None:
                row.update(centre_hit=False, n_pred_components=0, box_iou=0.0, box_iou_union=0.0, width_err_pct=np.nan,
                           height_err_pct=np.nan, width_bias_pct=np.nan, height_bias_pct=np.nan)
            else:
                row.update(centre_hit=np.nan, n_pred_components=np.nan, box_iou=np.nan, box_iou_union=np.nan, width_err_pct=np.nan,
                           height_err_pct=np.nan, width_bias_pct=np.nan, height_bias_pct=np.nan)
            vis = img.copy()
            cs, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cs, -1, (0, 0, 255), 2)
            if cal is not None: cv2.rectangle(vis, (cal[0], cal[1]), (cal[2], cal[3]), (0, 255, 0), 2)
            (OUT / "vis" / label).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT / "vis" / label / f"{ip.stem}.png"), vis)
            row["dice_vs_pseudo"] = dice(pred, pseudo > 127) if pseudo is not None and pseudo.shape == pred.shape else np.nan
            rows.append(row)
        print("images with unknown patient:", sum(r["patient"].startswith("unk_") for r in rows),
              "(each counted as its own cluster)")
        with open(OUT / f"nccf_per_image_{mname}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print("caliper reference: type_A", sum(r["caliper_type"] == "type_A" for r in rows), "| type_B", sum(r["caliper_type"] == "type_B" for r in rows),
              "| not found", sum(r["caliper_type"] is None for r in rows), "| type_A failing validity rule",
              sum(r["caliper_type"] == "type_A" and not r["caliper_valid"] for r in rows))
        main = [r for r in rows if r["caliper_type"] == "type_A" and r["caliper_valid"]]
        pats = [r["patient"] for r in main]
        print(f"\n=== {mname}: {len(rows)} images | type_A {len(main)} | patients {len(set(pats))} "
              f"(benign {len({r['patient'] for r in main if r['label']=='benign'})}, malignant {len({r['patient'] for r in main if r['label']=='malignant'})})")
        summ = {}
        for k in ("detected", "centre_hit", "n_pred_components", "box_iou", "box_iou_union", "width_err_pct", "height_err_pct",
                  "width_bias_pct", "height_bias_pct", "dice_vs_pseudo", "class_agree"):
            v = np.array([float(r[k]) if r.get(k) is not None else np.nan for r in main], float)
            if np.all(np.isnan(v)): print(f"{k:16s} (not available)"); continue
            pm = {}
            for r, x in zip(main, v): pm.setdefault(r["patient"], []).append(x)
            pat_mean = np.nanmean([np.nanmean(x) for x in pm.values() if not np.all(np.isnan(x))])
            lo, hi = cluster_boot(v, pats)
            summ[k] = dict(image_mean=float(np.nanmean(v)), patient_mean=float(pat_mean), ci95=[lo, hi], n=int((~np.isnan(v)).sum()))
            summ[k].update(median=float(np.nanmedian(v)), q1=float(np.nanpercentile(v, 25)), q3=float(np.nanpercentile(v, 75)))
            print(f"{k:16s} image={np.nanmean(v):.3f}  median={np.nanmedian(v):.3f} [IQR {np.nanpercentile(v,25):.3f}-{np.nanpercentile(v,75):.3f}]"
                  f"  patient={pat_mean:.3f}  95%CI(cluster)=[{lo:.3f},{hi:.3f}]  n={summ[k]['n']}")
        bi = np.array([r["box_iou"] for r in main], float)
        print(f"  gross failures (box IoU < 0.5): {int((bi < 0.5).sum())}/{len(bi)} images ({100*np.mean(bi < 0.5):.1f}%)")
        summ["gross_failure_rate"] = dict(image_mean=float(np.mean(bi < 0.5)), n=int(len(bi)))
        for lab in ("benign", "malignant"):
            sub = [r for r in main if r["label"] == lab]
            print(f"  {lab:9s} n={len(sub)} centre_hit={np.nanmean([float(r['centre_hit']) for r in sub]):.3f} "
                  f"median_w_err={np.nanmedian([r['width_err_pct'] for r in sub]):.1f}% median_h_err={np.nanmedian([r['height_err_pct'] for r in sub]):.1f}% "
                  f"box_IoU={np.nanmean([r['box_iou'] for r in sub]):.3f} class_agree={np.mean([r['class_agree'] for r in sub]):.3f}")
        json.dump(summ, open(OUT / f"nccf_summary_{mname}.json", "w"), indent=2)
    print("saved:", OUT)
