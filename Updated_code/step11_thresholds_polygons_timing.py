"""
Step 11 - Inference-only analyses for Reviewer 2, comments 3 and 5 (frozen weights; no model is retrained and the
evaluation protocol of step4/step6 is unchanged).

Order of a full run (each gate stops the run on failure):
  0. Configuration record: all prediction/validation settings, package versions, GPU, SHA-1 of every weight file.
  1. Polygon approximation (CPU). Each original BUS_UC binary mask is compared with the polygon reference used in the
     evaluation (largest external contour, approxPolyDP 0.2% of the perimeter): Dice, IoU, HD95 (px, % diagonal),
     area in discarded components, by lesion-size tertile and by compactness (circularity 4*pi*A/P^2; the least compact
     decile = elongated or irregular outlines). The image without a polygon is identified.
  2. GATE - YOLOv8m-seg baseline reproduction. All 12 models (4 sources x 3 seeds) are re-evaluated on the 4 test sets
     exactly as in step4 (conf 0.25, NMS IoU 0.7, imgsz 640, retina_masks). Every image must match
     eval_full_seed*/per_image.csv: identical detection and |delta Dice| <= 1e-6; otherwise the run STOPS.
  3. GATE - U-Net checkpoint compatibility and reproduction. Every checkpoint is loaded strictly (no missing or
     unexpected keys) into the step6 architecture and re-evaluated with the step6 evaluate() function; identical
     detection and |delta Dice| <= 1e-6 against eval_unet_seed*/unet_per_image_seed0.csv, otherwise STOP.
  4. Threshold sensitivity (R2.3): confidence {0.10, 0.25, 0.40, 0.50} x NMS IoU {0.5, 0.7, 0.9}. For each NMS value
     instances are predicted once at confidence 0.10 and filtered afterwards (a lower-scored box cannot suppress a
     higher-scored one). GATE: the filtered 0.25 / 0.7 result must equal the baseline of step 2 (same strict rule).
  5. Low-contrast lesions (R2.3): contrast = |mean(ring) - mean(lesion)| / SD(ring), ring 3-15 px outside the reference
     mask; tertiles within each test set.
  6. mAP50-95 decline (R2.3): mask and box AP at IoU 0.50 ... 0.95 with the step4 validation call; mAP50 and mAP50-95
     are compared with eval_full_seed*/matrix.csv (reported, not a gate).
  7. Inference time (R2.5), YOLOv8m-seg vs U-Net (multi-source, seed 0), batch 1 and 8, FP32 and FP16, measured in
     5 interleaved rounds (order reversed in alternate rounds; GPU temperature/clock logged with nvidia-smi):
       forward-only : network forward pass on a fixed 640 x 640 tensor already on the GPU;
       end-to-end   : decoded image in memory -> binary lesion mask at native resolution (pre-processing, network,
                      post-processing; disk I/O and metric computation excluded), on the 100 BUSI test images.
  8. BUS_UC 810 -> 811 sensitivity bound: mean Dice/IoU if the excluded image had scored 0 or 1, for every model.

Usage (run from the folder that contains step4_full_eval.py and step6_unet_baseline.py):
    python step11_thresholds_polygons_timing.py --selftest    synthetic tests (no GPU, no data)
    python step11_thresholds_polygons_timing.py --check       paths, image counts, weights (incl. strict U-Net loading),
                                                              package versions -> run_config.json (no GPU inference)
    python step11_thresholds_polygons_timing.py --full        full run (steps 0-8)
    python step11_thresholds_polygons_timing.py --timing      re-run only step 7 (other results are kept)
"""
import os, sys, re, csv, time, json, argparse, hashlib, platform
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, cv2
from pathlib import Path

ROOT    = Path(r"D:/PhD/sable maam proposal 2025/Paper 2 Yolo8")
U       = ROOT / "yolo_data/unified"
UCDIR   = ROOT / "eval_BUS_UC/yolo_ds"
BUSUC   = ROOT / "04 BUS_UC"
OUT     = ROOT / "eval_R2_3_R2_5"
SEEDS   = (0, 1, 2)
SOURCES = ("busi", "buiid", "breast", "combined")
TESTS   = ("busi", "buiid", "breast", "bus_uc")
EXPECTED_N = dict(busi=100, buiid=33, breast=37, bus_uc=810)
CONFS, NMSS = (0.10, 0.25, 0.40, 0.50), (0.5, 0.7, 0.9)
DEFAULT = (0.25, 0.7)
PRED_KW = dict(imgsz=640, retina_masks=True, device=0, verbose=False)                  # = step4 predict()
VAL_KW  = dict(split="test", imgsz=640, batch=8, workers=0, plots=False, verbose=False)  # = step4 val()
TOL     = 1e-6
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

sys.path.insert(0, str(Path(__file__).resolve().parent))
_argv = sys.argv; sys.argv = sys.argv[:1]                       # step4 reads sys.argv at import time
from step4_full_eval import iou_dice, hd95_asd, load_gt        # identical metric code (step4 paths are NOT used)
sys.argv = _argv

def yolo_w(seed, name):
    if name == "combined" and seed == 0: return ROOT / "yolo_runs/combined_seg_ep100/weights/best.pt"
    return ROOT / f"yolo_runs_unified_seed{seed}/{name}_seg/weights/best.pt"
def unet_w(seed, name): return ROOT / f"unet_runs_seed{seed}/{name}_best.pt"
def test_dirs(t): return (UCDIR / "images", UCDIR / "labels") if t == "bus_uc" else (U / t / "test/images", U / t / "test/labels")
def images(d): return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXTS)
def sha1_file(p, chunk=1 << 22):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()

# ------------------------------------------------------------------------------------------- generic helpers
def disk(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

def read_mask(path, shape=None):
    """Binary mask from any PNG/JPG/TIF (grey, BGR, BGRA, 16-bit), thresholded like cv2.imread(path, 0) > 127.
    Returns (mask, info) with the raw shape/dtype and whether it had to be resized to `shape`."""
    raw = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None: raise SystemExit(f"cannot read mask {path}")
    info = dict(mask_raw_shape="x".join(map(str, raw.shape)), mask_raw_dtype=str(raw.dtype), mask_resized=False)
    g = raw
    if g.dtype != np.uint8: g = (g.astype(np.float64) / max(float(g.max()), 1) * 255).astype(np.uint8)
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGRA2GRAY if g.shape[2] == 4 else cv2.COLOR_BGR2GRAY) if g.shape[2] in (3, 4) else g[..., 0]
    m = g > 127
    if shape is not None and m.shape != tuple(shape):
        m = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0; info["mask_resized"] = True
    assert m.ndim == 2
    return m, info

def lesion_contrast(gray, gt):
    """|mean(ring) - mean(lesion)| / SD(ring); ring = 3-15 px outside the reference mask."""
    g8 = gt.astype(np.uint8)
    ring = (cv2.dilate(g8, disk(15)) > 0) & ~(cv2.dilate(g8, disk(3)) > 0)
    if gt.sum() < 10 or ring.sum() < 10: return float("nan")
    return float(abs(gray[ring].mean() - gray[gt].mean()) / (gray[ring].std() + 1e-6))

def masks_by_conf(result, H, W):
    if result.masks is None or len(result.boxes) == 0: return np.zeros((0, H, W), bool), np.zeros(0)
    m = result.masks.data.cpu().numpy() > 0.5
    if m.shape[1:] != (H, W): raise SystemExit(f"mask shape {m.shape[1:]} != image {(H, W)} (retina_masks must be True)")
    return m, result.boxes.conf.cpu().numpy()

def union_at(m, cf, c):
    keep = cf >= c
    return m[keep].any(0) if keep.any() else np.zeros(m.shape[1:], bool)

def metrics(pred, gt, H, W, cache=None):
    key = hashlib.sha1(np.packbits(pred).tobytes() + bytes(str(pred.shape), "ascii")).hexdigest() if cache is not None else None
    if cache is not None and key in cache: return cache[key]
    det = bool(pred.any()); iou, dice = iou_dice(pred, gt)
    hd, asd = hd95_asd(pred, gt) if det else (np.nan, np.nan)
    r = dict(detected=det, iou=float(iou), dice=float(dice), hd95=hd, asd=asd, hd95_pct=100 * hd / np.hypot(H, W) if det else np.nan)
    if cache is not None: cache[key] = r
    return r

def fix_yaml(src, dst):
    txt = Path(src).read_text(encoding="utf-8")
    txt = re.sub(r"Paper 2(?! Yolo8)", "Paper 2 Yolo8", txt)
    Path(dst).parent.mkdir(parents=True, exist_ok=True); Path(dst).write_text(txt, encoding="utf-8")
    return Path(dst)

def mean_sd(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0) if len(v) else (np.nan, np.nan)

def write_csv(path, rows):
    if not rows: return
    keys = list(rows[0]); [keys.append(k) for r in rows for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

def strict_compare(new, ref, label, out_csv, log, tol=TOL):
    """new/ref: {(seed, train, test, image): {'detected': bool|str, 'dice': float|str}}. Any missing record, detection
    mismatch or |delta Dice| > tol is a failure. Returns the number of compared records; raises SystemExit on failure."""
    bad = []
    for k in sorted(set(ref) | set(new)):
        a, b = ref.get(k), new.get(k)
        if a is None or b is None:
            bad.append(dict(key="|".join(map(str, k)), field="record", reference="present" if a else "MISSING", now="present" if b else "MISSING")); continue
        da, db = str(a["detected"]).strip() == "True", str(b["detected"]).strip() == "True"
        if da != db: bad.append(dict(key="|".join(map(str, k)), field="detected", reference=da, now=db))
        d = abs(float(a["dice"]) - float(b["dice"]))
        if not np.isfinite(d) or d > tol: bad.append(dict(key="|".join(map(str, k)), field="dice", reference=a["dice"], now=b["dice"], abs_diff=d))
    write_csv(out_csv, bad or [dict(key="", field="", reference="", now="", abs_diff="")])
    n = len(set(ref) & set(new))
    log(f"  {label}: {n} records compared, {len(bad)} mismatches (tolerance {tol}) -> {Path(out_csv).name}")
    if bad: raise SystemExit(f"GATE FAILED ({label}): {len(bad)} mismatches, e.g. {bad[:2]} - run stopped.")
    return n

def bound_811(dice_810):
    """Mean over 811 images if the excluded image had Dice 0 (low) or 1 (high)."""
    v = np.asarray(dice_810, float); n = len(v); s = v.sum()
    return dict(n=n, mean_810=s / n, mean_811_if_0=s / (n + 1), mean_811_if_1=(s + 1) / (n + 1),
                max_abs_change=max(s / n - s / (n + 1), (s + 1) / (n + 1) - s / n))

# ------------------------------------------------------------------------------------------- 0: configuration
def config_record(log, hash_weights=True):
    vers = dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__, opencv=cv2.__version__)
    for mod in ("scipy", "pandas", "torch", "ultralytics", "segmentation_models_pytorch"):
        try: vers[mod] = __import__(mod).__version__
        except Exception as e: vers[mod] = f"unavailable ({e.__class__.__name__})"
    gpu = {}
    try:
        import torch
        gpu = dict(cuda_available=torch.cuda.is_available(), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
                   cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic)
    except Exception: pass
    val_defaults = {}
    try:
        from ultralytics.cfg import get_cfg
        c = get_cfg(); val_defaults = dict(conf_default=c.conf, iou_default=c.iou, max_det=c.max_det, half=c.half, agnostic_nms=c.agnostic_nms)
    except Exception: pass
    weights = {}
    for s in SEEDS:
        for n in SOURCES:
            for kind, p in (("yolo", yolo_w(s, n)), ("unet", unet_w(s, n))):
                weights[f"{kind}_seed{s}_{n}"] = dict(path=str(p), exists=p.exists(), sha1=sha1_file(p) if (hash_weights and p.exists()) else "")
    cfg = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), root=str(ROOT), versions=vers, gpu=gpu,
               predict_settings=dict(**PRED_KW, conf_baseline=DEFAULT[0], nms_iou_baseline=DEFAULT[1], mask_threshold=0.5,
                                     aggregation="union of instance masks (class-agnostic)"),
               sweep=dict(conf=CONFS, nms_iou=NMSS, predicted_at_conf=min(CONFS)),
               validation_settings=dict(**VAL_KW, ultralytics_defaults_used_for_unspecified=val_defaults),
               unet_eval="step6_unet_baseline.evaluate (resize to 640, ImageNet normalisation, sigmoid > 0.5, resize back)",
               reproduction_tolerance=dict(dice_abs=TOL, detection="identical"), contrast_ring_px=(3, 15),
               polygon=dict(source="largest external contour", approxPolyDP_epsilon="0.002 x perimeter", mask_threshold=127),
               timing=dict(forward_only="fixed 640x640 tensor on GPU", end_to_end="decoded image in memory -> native-resolution mask",
                           batches=(1, 8), precisions=("FP32", "FP16"), warmup=30, iterations=100, e2e_images="BUSI test (100)", rounds=5,
                           order="interleaved, reversed in alternate rounds", summary="median of round medians"),
               weights=weights)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    log("configuration -> run_config.json | " + " | ".join(f"{k} {v}" for k, v in vers.items() if k != "platform"))
    return cfg

# ------------------------------------------------------------------------------------------- 1: polygons
def polygon_fidelity(log, root=BUSUC, labels=UCDIR / "labels"):
    rows, excluded = [], []
    for cls in ("benign", "malignant"):
        idir = next((root / c / "images" for c in (cls, cls.capitalize()) if (root / c / "images").exists()), None)
        if idir is None: raise SystemExit(f"BUS_UC images for {cls} not found under {root}")
        mdir = idir.parent / "masks"
        for ip in images(idir):
            mp = next((mdir / (ip.stem + e) for e in [ip.suffix] + sorted(IMG_EXTS) if (mdir / (ip.stem + e)).exists()), None)
            img = cv2.imdecode(np.fromfile(str(ip), np.uint8), cv2.IMREAD_COLOR); H, W = img.shape[:2]
            m, info = read_mask(mp, (H, W)) if mp else (None, {})
            lbl = labels / f"{cls}_{ip.stem}.txt"
            if m is None or not lbl.exists():
                ncomp = cv2.connectedComponents(m.astype(np.uint8))[0] - 1 if m is not None else 0
                excluded.append(dict(cls=cls, image=ip.name, mask_found=m is not None, mask_px=int(m.sum()) if m is not None else 0,
                                     mask_pct=100 * float(m.mean()) if m is not None else 0.0, components=ncomp, **info,
                                     reason="no mask file" if m is None else "no polygon label (no valid contour with >= 3 vertices)"))
                continue
            poly = load_gt(lbl, H, W)
            iou, dice = iou_dice(poly, m); hd, _ = hd95_asd(poly, m)
            n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            areas = st[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
            cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            per = sum(cv2.arcLength(c, True) for c in cnt)
            rows.append(dict(cls=cls, image=ip.name, H=H, W=W, **info, mask_px=int(m.sum()), mask_pct=100 * float(m.mean()),
                             components=n - 1, area_outside_largest_pct=100 * float(1 - areas.max() / max(areas.sum(), 1)),
                             circularity=float(4 * np.pi * m.sum() / per ** 2) if per else np.nan,
                             dice=float(dice), iou=float(iou), hd95_px=hd, hd95_pct=100 * hd / np.hypot(H, W) if np.isfinite(hd) else np.nan))
    write_csv(OUT / "polygon_fidelity_bus_uc_per_image.csv", rows)
    write_csv(OUT / "bus_uc_excluded_image.csv", excluded or [dict(image="none")])
    if rows:
        import pandas as pd
        P = pd.DataFrame(rows)
        P["size_tertile"] = pd.qcut(P.mask_pct.rank(method="first"), 3, labels=["small", "medium", "large"])
        cut = P.circularity.quantile(0.1)
        P["compactness"] = np.where(P.circularity <= cut, "least compact decile (circularity <= %.2f)" % cut, "other 90%")
        summ = []
        for col in ("size_tertile", "compactness", None):
            for k, g in (P.groupby(col, observed=True) if col else [("all", P)]):
                summ.append(dict(group=col or "all", level=k, n=len(g), mask_pct_median=g.mask_pct.median(),
                                 circularity_median=g.circularity.median(), dice_mean=g.dice.mean(), dice_min=g.dice.min(),
                                 iou_mean=g.iou.mean(), hd95_px_mean=g.hd95_px.mean(), hd95_pct_mean=g.hd95_pct.mean(),
                                 multi_component_images=int((g.components > 1).sum()),
                                 area_outside_largest_pct_mean=g.area_outside_largest_pct.mean(), masks_resized=int(g.mask_resized.sum())))
        write_csv(OUT / "polygon_fidelity_bus_uc_summary.csv", summ)
    log(f"polygon fidelity: {len(rows)} BUS_UC images compared, {len(excluded)} without polygon"
        + (f" ({', '.join(e['cls'] + '/' + e['image'] for e in excluded)})" if excluded else ""))
    return rows, excluded

# ------------------------------------------------------------------------------------------- 2: YOLO baseline gate
def yolo_baseline(log):
    from ultralytics import YOLO
    rows = []
    for s in SEEDS:
        for src in SOURCES:
            model = YOLO(str(yolo_w(s, src)))
            for t in TESTS:
                idir, ldir = test_dirs(t)
                for ip in images(idir):
                    H, W = cv2.imread(str(ip)).shape[:2]; gt = load_gt(ldir / (ip.stem + ".txt"), H, W)
                    r = model.predict(str(ip), conf=DEFAULT[0], iou=DEFAULT[1], **PRED_KW)[0]
                    pred = np.zeros((H, W), bool)
                    if r.masks is not None: pred = (r.masks.data.cpu().numpy() > 0.5).any(0)       # exactly as step4
                    rows.append(dict(seed=s, train=src, test=t, image=ip.name, H=H, W=W, **metrics(pred, gt, H, W)))
        log(f"  YOLO baseline seed {s} done")
    write_csv(OUT / "baseline_yolo_per_image.csv", rows)
    ref = {}
    for s in SEEDS:
        for r in csv.DictReader(open(ROOT / f"eval_full_seed{s}/per_image.csv")): ref[(s, r["train"], r["test"], r["image"])] = r
    new = {(r["seed"], r["train"], r["test"], r["image"]): r for r in rows}
    strict_compare(new, ref, "YOLO baseline vs eval_full_seed*/per_image.csv", OUT / "reproduction_mismatches_yolo.csv", log)
    return rows

# ------------------------------------------------------------------------------------------- 3: U-Net gate
def load_unet_strict(path, device="cpu"):
    import torch, segmentation_models_pytorch as smp
    net = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)       # step6 architecture (weights from file)
    sd = torch.load(str(path), map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
    res = net.load_state_dict(sd, strict=True)
    n_par = sum(p.numel() for p in net.parameters())
    return net, dict(missing=len(res.missing_keys), unexpected=len(res.unexpected_keys), params=n_par)

def unet_baseline(log):
    import torch
    _a = sys.argv; sys.argv = sys.argv[:1]
    import step6_unet_baseline as s6                                                  # identical U-Net evaluation code
    sys.argv = _a
    per = []
    for s in SEEDS:
        for src in SOURCES:
            net, _ = load_unet_strict(unet_w(s, src), s6.DEV); net = net.to(s6.DEV).eval()
            for t in TESTS:
                idir, ldir = test_dirs(t); s6.evaluate(net, src, t, idir, ldir, per_rows := [])
                per += [dict(seed=s, train=r[0], test=r[1], image=r[2], detected=r[5], iou=r[6], dice=r[7]) for r in per_rows]
            del net; torch.cuda.empty_cache()
        log(f"  U-Net baseline seed {s} done")
    write_csv(OUT / "baseline_unet_per_image.csv", per)
    ref = {}
    for s in SEEDS:
        for r in csv.DictReader(open(ROOT / f"eval_unet_seed{s}/unet_per_image_seed0.csv")): ref[(s, r["train"], r["test"], r["image"])] = r
    strict_compare({(r["seed"], r["train"], r["test"], r["image"]): r for r in per}, ref,
                   "U-Net baseline vs eval_unet_seed*/unet_per_image_seed0.csv", OUT / "reproduction_mismatches_unet.csv", log)
    return per

# ------------------------------------------------------------------------------------------- 4 + 5: sweep
def run_sweep(baseline, log):
    from ultralytics import YOLO
    rows, speed, contrast = [], [], {}
    for t in TESTS:
        idir, ldir = test_dirs(t)
        for ip in images(idir):
            img = cv2.imread(str(ip)); H, W = img.shape[:2]
            contrast[(t, ip.name)] = lesion_contrast(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), load_gt(ldir / (ip.stem + ".txt"), H, W))
    for s in SEEDS:
        for src in SOURCES:
            model = YOLO(str(yolo_w(s, src))); t0 = time.time()
            for t in TESTS:
                idir, ldir = test_dirs(t)
                for ip in images(idir):
                    H, W = cv2.imread(str(ip)).shape[:2]; gt = load_gt(ldir / (ip.stem + ".txt"), H, W); cache = {}
                    for nms in NMSS:
                        r = model.predict(str(ip), conf=min(CONFS), iou=nms, **PRED_KW)[0]
                        if s == 0 and src == "combined" and nms == DEFAULT[1]: speed.append(dict(test=t, image=ip.name, **r.speed))
                        m, cf = masks_by_conf(r, H, W)
                        for c in CONFS:
                            rows.append(dict(seed=s, train=src, test=t, image=ip.name, H=H, W=W, contrast=contrast[(t, ip.name)],
                                             nms=nms, conf=c, **metrics(union_at(m, cf, c), gt, H, W, cache)))
            log(f"  sweep seed {s} {src:9s}: {time.time() - t0:.0f} s")
    write_csv(OUT / "per_image_threshold_sweep.csv", rows)
    write_csv(OUT / "yolo_predict_speed_breakdown_batch1.csv", speed)
    new = {(r["seed"], r["train"], r["test"], r["image"]): r for r in rows if (r["conf"], r["nms"]) == DEFAULT}
    ref = {(r["seed"], r["train"], r["test"], r["image"]): r for r in baseline}
    strict_compare(new, ref, "sweep (filtered at 0.25 / 0.7) vs baseline", OUT / "sweep_equivalence_mismatches.csv", log)
    return rows

def summarise_sweep(rows, log):
    import pandas as pd
    D = pd.DataFrame(rows)
    D["hd95_pct_pen"] = np.where(D.detected, D.hd95_pct, 100.0)
    tert = {}
    for t, g in D.drop_duplicates(["test", "image"]).groupby("test"):
        q = pd.qcut(g.contrast.rank(method="first"), 3, labels=["low", "mid", "high"])
        tert.update({(t, im): lab for im, lab in zip(g.image, q)})
    D["tertile"] = [tert[(t, im)] for t, im in zip(D.test, D.image)]
    agg = dict(detection=("detected", "mean"), dice=("dice", "mean"), iou=("iou", "mean"),
               hd95_pct=("hd95_pct", "mean"), hd95_pct_pen=("hd95_pct_pen", "mean"))
    for keys, name in ((["train", "test", "nms", "conf"], "threshold_sweep_summary.csv"),
                       (["train", "test", "nms", "conf", "tertile"], "threshold_sweep_by_contrast_tertile.csv")):
        per_seed = D.groupby(["seed"] + keys, observed=True).agg(**agg).reset_index()
        n_img = D[D.seed == SEEDS[0]].groupby(keys, observed=True).size()
        out = []
        for k, g in per_seed.groupby(keys, observed=True):
            r = dict(zip(keys, k)); r["n_images"] = int(n_img.loc[k])
            for m in agg: r[m], r[m + "_sd"] = mean_sd(g[m])
            out.append(r)
        write_csv(OUT / name, out)
    b = D.drop_duplicates(["test", "image"])
    write_csv(OUT / "contrast_tertile_bounds.csv",
              [dict(test=t, n=len(g), low_max=float(g.contrast.quantile(1 / 3)), mid_max=float(g.contrast.quantile(2 / 3))) for t, g in b.groupby("test")])
    log("  sweep summaries written")

# ------------------------------------------------------------------------------------------- 6: AP by IoU threshold
def run_ap(log):
    from ultralytics import YOLO
    yamls = {t: fix_yaml(UCDIR / "dataset.yaml" if t == "bus_uc" else U / f"{t}.yaml", OUT / "yaml" / f"{t}.yaml") for t in TESTS}
    thr = [round(0.5 + 0.05 * i, 2) for i in range(10)]; rows, cmp_rows = [], []
    for s in SEEDS:
        pub = {(r["train"], r["test"]): r for r in csv.DictReader(open(ROOT / f"eval_full_seed{s}/matrix.csv"))}
        for src in SOURCES:
            model = YOLO(str(yolo_w(s, src)))
            for t in TESTS:
                v = model.val(data=str(yamls[t]), **VAL_KW)
                for kind, met in (("mask", v.seg), ("box", v.box)):
                    ap = np.asarray(met.all_ap).mean(0)
                    rows.append(dict(seed=s, train=src, test=t, kind=kind, mAP50=float(met.map50), mAP50_95=float(met.map),
                                     **{f"AP{int(round(100 * x))}": float(a) for x, a in zip(thr, ap)}))
                p = pub.get((src, t))
                if p: cmp_rows.append(dict(seed=s, train=src, test=t, mAP50_published=float(p["mAP50"]), mAP50_now=float(v.seg.map50),
                                           mAP50_95_published=float(p["mAP50_95"]), mAP50_95_now=float(v.seg.map),
                                           abs_diff_max=max(abs(float(p["mAP50"]) - v.seg.map50), abs(float(p["mAP50_95"]) - v.seg.map))))
        log(f"  AP by IoU threshold: seed {s} done")
    write_csv(OUT / "ap_by_iou_threshold.csv", rows); write_csv(OUT / "ap_vs_published_matrix.csv", cmp_rows)
    worst = max((r["abs_diff_max"] for r in cmp_rows), default=np.nan)
    log(f"  mAP vs published matrix.csv: max |difference| = {worst:.2e} (reported, not a gate)")

# ------------------------------------------------------------------------------------------- 7: timing
def gpu_snapshot():
    """Temperature, SM clock, power and performance state from nvidia-smi (empty if unavailable)."""
    import subprocess
    try:
        q = "temperature.gpu,clocks.sm,clocks.max.sm,power.draw,pstate"
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip().split(",")
        return dict(zip(("temp_C", "sm_clock_MHz", "sm_clock_max_MHz", "power_W", "pstate"), [x.strip() for x in out]))
    except Exception:
        return {}

def run_timing(log, rounds=5, n_warm=30, n_iter=100):
    """Equal-batch timing, interleaved: every configuration is measured once per round, the order is reversed in
    alternate rounds, and the result is the median of the round medians (with the between-round range), so that
    a change of GPU clock or temperature during the session affects all configurations alike."""
    import torch
    from ultralytics import YOLO
    dev = "cuda"
    ynet = YOLO(str(yolo_w(0, "combined"))).model.fuse().to(dev).eval()
    unet, _ = load_unet_strict(unet_w(0, "combined"), dev); unet = unet.to(dev).eval()
    yolo_pred = {False: YOLO(str(yolo_w(0, "combined"))), True: YOLO(str(yolo_w(0, "combined")))}   # one predictor per precision
    imgs = [cv2.imread(str(p)) for p in images(test_dirs("busi")[0])]
    MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

    def set_prec(net, half): return net.half() if half else net.float()

    def forward_only(net, b, half):
        x = torch.rand(b, 3, 640, 640, device=dev); x = x.half() if half else x; ts = []
        with torch.inference_mode():
            for i in range(n_warm + n_iter):
                torch.cuda.synchronize(); t = time.perf_counter(); net(x); torch.cuda.synchronize()
                if i >= n_warm: ts.append((time.perf_counter() - t) * 1000 / b)
        return float(np.median(ts))

    def e2e_yolo(b, half):
        m = yolo_pred[half]; torch.cuda.synchronize(); t = time.perf_counter()
        for i in range(0, len(imgs), b):
            for r in m.predict(imgs[i:i + b], conf=DEFAULT[0], iou=DEFAULT[1], half=half, **PRED_KW):
                H, W = r.orig_shape
                _ = (r.masks.data.cpu().numpy() > 0.5).any(0) if r.masks is not None else np.zeros((H, W), bool)
        torch.cuda.synchronize(); return (time.perf_counter() - t) * 1000 / len(imgs)

    def e2e_unet(b, half):
        net = set_prec(unet, half); torch.cuda.synchronize(); t = time.perf_counter()
        with torch.inference_mode():
            for i in range(0, len(imgs), b):
                chunk = imgs[i:i + b]
                x = np.stack([(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (640, 640)).astype(np.float32) / 255.0 - MEAN) / STD for im in chunk])
                x = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).float().to(dev); x = x.half() if half else x
                prob = torch.sigmoid(net(x))[:, 0].float().cpu().numpy()
                for p, im in zip(prob, chunk): _ = cv2.resize(p, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5
        torch.cuda.synchronize(); return (time.perf_counter() - t) * 1000 / len(imgs)

    configs = [(m, mode, half, b) for half in (False, True) for mode in ("forward-only", "end-to-end")
               for m in ("YOLOv8m-seg", "U-Net (ResNet-34)") for b in (1, 8)]
    def measure(m, mode, half, b):
        if mode == "forward-only": return forward_only(set_prec(ynet if m.startswith("YOLO") else unet, half), b, half)
        return (e2e_yolo if m.startswith("YOLO") else e2e_unet)(b, half)
    log(f"  warm-up of all {len(configs)} configurations ...")
    for c in configs: measure(*c)
    res = {c: [] for c in configs}; snaps = []
    for r in range(rounds):
        snaps.append(dict(round=r + 1, when="start", **gpu_snapshot()))
        for c in (configs if r % 2 == 0 else configs[::-1]): res[c].append(measure(*c))
        snaps.append(dict(round=r + 1, when="end", **gpu_snapshot()))
        log(f"  timing round {r + 1}/{rounds} done | GPU {snaps[-1]}")
    rows = []
    for (m, mode, half, b), v in res.items():
        rows.append(dict(model=m, mode=mode, precision="FP16" if half else "FP32", batch=b, ms_per_image_median=float(np.median(v)),
                         round_min=float(min(v)), round_max=float(max(v)), rounds=len(v),
                         input="640x640 tensor on GPU" if mode == "forward-only" else f"{len(imgs)} BUSI test images in memory -> native-resolution mask",
                         gpu=torch.cuda.get_device_name(0)))
    for r in rows: log(f"  {r['model']:18s} {r['mode']:12s} {r['precision']} batch {r['batch']}: {r['ms_per_image_median']:.2f} ms/image "
                       f"(rounds {r['round_min']:.2f}-{r['round_max']:.2f})")
    write_csv(OUT / "timing_equal_batch.csv", rows); write_csv(OUT / "timing_gpu_state.csv", snaps)

# ------------------------------------------------------------------------------------------- 8: 810 -> 811 bound
def bus_uc_bound(yolo_rows, log):
    out = []
    for model, rows in (("YOLOv8m-seg", yolo_rows), ("U-Net", None)):
        if rows is None:
            rows = []
            for s in SEEDS:
                rows += [dict(seed=s, **r) for r in csv.DictReader(open(ROOT / f"eval_unet_seed{s}/unet_per_image_seed0.csv"))]
        for src in SOURCES:
            per_seed = []
            for s in SEEDS:
                d = [float(r["dice"]) for r in rows if int(r["seed"]) == s and r["train"] == src and r["test"] == "bus_uc"]
                if d: per_seed.append(bound_811(d))
            if not per_seed: continue
            r = dict(model=model, train=src, n_images=per_seed[0]["n"])
            for k in ("mean_810", "mean_811_if_0", "mean_811_if_1", "max_abs_change"):
                r[k], r[k + "_sd"] = mean_sd([p[k] for p in per_seed])
            out.append(r)
    write_csv(OUT / "bus_uc_810_to_811_bound.csv", out)
    worst = max(r["max_abs_change"] for r in out) if out else np.nan
    log(f"  BUS_UC 810 -> 811: largest possible change of a mean Dice = {worst:.5f}")

# ------------------------------------------------------------------------------------------- check / selftest / main
def check(log):
    ok = True
    for s in SEEDS:
        for n in SOURCES:
            for p in (yolo_w(s, n), unet_w(s, n)):
                if not p.exists(): log(f"MISSING {p}"); ok = False
        for f in (f"eval_full_seed{s}/per_image.csv", f"eval_full_seed{s}/matrix.csv", f"eval_unet_seed{s}/unet_per_image_seed0.csv"):
            if not (ROOT / f).exists(): log(f"MISSING {ROOT / f}"); ok = False
    for t in TESTS:
        idir, ldir = test_dirs(t); n = len(images(idir)) if idir.exists() else 0
        nl = sum((ldir / (p.stem + ".txt")).exists() for p in images(idir)) if idir.exists() else 0
        log(f"test {t:7s}: {n} images, {nl} labels (expected {EXPECTED_N[t]})"); ok &= n == EXPECTED_N[t] == nl
        y = UCDIR / "dataset.yaml" if t == "bus_uc" else U / f"{t}.yaml"
        log(f"   yaml {y.name}: {'OK' if y.exists() else 'MISSING'}"); ok &= y.exists()
    for c in ("Benign", "Malignant"):
        for sub in ("images", "masks"):
            d = BUSUC / c / sub; log(f"BUS_UC {c}/{sub}: {len(images(d)) if d.exists() else 'MISSING'}"); ok &= d.exists()
    # BUS_UC mask formats (the first run stopped on a mask that was not single-channel)
    fmt, mism = {}, 0
    for c in ("Benign", "Malignant"):
        idir, mdir = BUSUC / c / "images", BUSUC / c / "masks"
        if not (idir.exists() and mdir.exists()): continue
        for ip in images(idir):
            mp = next((mdir / (ip.stem + e) for e in [ip.suffix] + sorted(IMG_EXTS) if (mdir / (ip.stem + e)).exists()), None)
            if mp is None: fmt["no mask file"] = fmt.get("no mask file", 0) + 1; continue
            raw = cv2.imdecode(np.fromfile(str(mp), np.uint8), cv2.IMREAD_UNCHANGED)
            k = f"{raw.ndim}D {raw.dtype}" + (f" {raw.shape[2]} channels" if raw.ndim == 3 else ""); fmt[k] = fmt.get(k, 0) + 1
            im = cv2.imdecode(np.fromfile(str(ip), np.uint8), cv2.IMREAD_COLOR); mism += raw.shape[:2] != im.shape[:2]
    log(f"BUS_UC mask formats: {fmt} | mask/image size mismatches: {mism} (handled by read_mask)")
    for f in ("step4_full_eval.py", "step6_unet_baseline.py"):
        p = Path(__file__).resolve().parent / f; log(f"{f}: {'OK' if p.exists() else 'MISSING'}"); ok &= p.exists()
    try:
        import torch
        from ultralytics import YOLO
        for s in SEEDS:
            for n in SOURCES:
                _, info = load_unet_strict(unet_w(s, n))
                log(f"U-Net seed {s} {n:9s}: strict load OK | missing {info['missing']} unexpected {info['unexpected']} | {info['params'] / 1e6:.1f} M parameters")
                m = YOLO(str(yolo_w(s, n)))
                log(f"YOLO  seed {s} {n:9s}: task {m.task} | classes {m.names}")
                ok &= m.task == "segment"
        log(f"CUDA available: {torch.cuda.is_available()}")
    except SystemExit: raise
    except Exception as e:
        log(f"model/package problem: {e.__class__.__name__}: {e}"); ok = False
    config_record(log)
    log("CHECK " + ("PASSED" if ok else "FAILED")); return ok

def selftest():
    import tempfile
    rng = np.random.default_rng(0); log = lambda s: print("[selftest]", s)
    global OUT
    tmp = Path(tempfile.mkdtemp()); OUT = tmp / "out"; OUT.mkdir()
    # contrast
    g = np.full((200, 200), 120, np.float32) + rng.normal(0, 10, (200, 200)).astype(np.float32)
    gt = np.zeros((200, 200), np.uint8); cv2.circle(gt, (100, 100), 30, 1, -1); gt = gt.astype(bool)
    strong, faint = g.copy(), g.copy(); strong[gt] -= 80; faint[gt] -= 10
    assert lesion_contrast(strong, gt) > lesion_contrast(faint, gt) > 0
    # confidence filtering + metric cache
    m = np.zeros((3, 50, 50), bool); m[0, :10] = True; m[1, 20:30] = True; m[2, 40:] = True; cf = np.array([0.9, 0.3, 0.12])
    assert union_at(m, cf, 0.25).sum() == 1000 and union_at(m, cf, 0.10).sum() == 1500 and not union_at(m, cf, 0.95).any()
    cache = {}; a = metrics(union_at(m, cf, 0.25), m[0] | m[1], 50, 50, cache); b = metrics(union_at(m, cf, 0.25), m[0] | m[1], 50, 50, cache)
    assert a is b and a["dice"] == 1.0 and len(cache) == 1
    # robust mask reading: grey, BGR, BGRA, 16-bit, wrong size
    base = np.zeros((40, 60), np.uint8); base[10:30, 20:40] = 255
    variants = dict(grey=base, bgr=cv2.merge([base] * 3), bgra=cv2.merge([base] * 3 + [np.full_like(base, 255)]),
                    u16=(base.astype(np.uint16) * 257), big=cv2.resize(base, (120, 80), interpolation=cv2.INTER_NEAREST))
    for k, v in variants.items():
        cv2.imwrite(str(tmp / f"{k}.png"), v); mk, info = read_mask(tmp / f"{k}.png", (40, 60))
        assert mk.shape == (40, 60) and mk.ndim == 2 and mk.sum() == 400, (k, mk.shape, mk.sum())
        assert info["mask_resized"] == (k == "big")
    # yaml path fix
    (tmp / "a.yaml").write_text("path: D:/PhD/sable maam proposal 2025/Paper 2/yolo_data/unified/busi\ntest: test/images\n")
    assert "Paper 2 Yolo8/yolo_data" in fix_yaml(tmp / "a.yaml", tmp / "b.yaml").read_text()
    assert fix_yaml(tmp / "b.yaml", tmp / "c.yaml").read_text().count("Yolo8") == 1
    # strict comparison gate
    ref = {(0, "busi", "busi", f"{i}.png"): dict(detected="True", dice=str(0.5 + i / 100)) for i in range(5)}
    same = {k: dict(detected=True, dice=float(v["dice"])) for k, v in ref.items()}
    assert strict_compare(same, ref, "identical", tmp / "c1.csv", log) == 5
    for name, mod in (("dice diff 2e-6", lambda d: d[(0, "busi", "busi", "1.png")].update(dice=d[(0, "busi", "busi", "1.png")]["dice"] + 2e-6)),
                      ("detection mismatch", lambda d: d[(0, "busi", "busi", "2.png")].update(detected=False)),
                      ("missing image", lambda d: d.pop((0, "busi", "busi", "3.png"))),
                      ("extra image", lambda d: d.update({(0, "busi", "busi", "x.png"): dict(detected=True, dice=1.0)}))):
        d = {k: dict(v) for k, v in same.items()}; mod(d)
        try: strict_compare(d, ref, name, tmp / "c2.csv", log); raise AssertionError(f"gate did not stop: {name}")
        except SystemExit: pass
    d = {k: dict(v) for k, v in same.items()}; d[(0, "busi", "busi", "1.png")]["dice"] += 5e-7
    strict_compare(d, ref, "dice diff 5e-7 (within tolerance)", tmp / "c3.csv", log)
    # 810 -> 811 bound
    bd = bound_811([0.8] * 810)
    assert abs(bd["mean_811_if_0"] - 0.8 * 810 / 811) < 1e-12 and abs(bd["mean_811_if_1"] - (0.8 * 810 + 1) / 811) < 1e-12
    assert abs(bd["max_abs_change"] - 0.8 / 811) < 1e-12
    # polygon fidelity (round, elongated, two-component, 3-channel mask, excluded image)
    root = tmp / "BUS_UC"; lbl = tmp / "labels"; lbl.mkdir()
    for cls in ("Benign", "Malignant"): (root / cls / "images").mkdir(parents=True); (root / cls / "masks").mkdir(parents=True)
    def make(cls, stem, draw, polygon=True, rgb=False):
        im = np.full((256, 256, 3), 100, np.uint8); mk = np.zeros((256, 256), np.uint8); draw(mk)
        cv2.imwrite(str(root / cls / "images" / f"{stem}.png"), im)
        cv2.imwrite(str(root / cls / "masks" / f"{stem}.png"), cv2.merge([mk * 255] * 3) if rgb else mk * 255)
        if polygon:
            cnt, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); c = max(cnt, key=cv2.contourArea)
            c = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True)
            (lbl / f"{cls.lower()}_{stem}.txt").write_text("0 " + " ".join(f"{x/256:.6f} {y/256:.6f}" for x, y in c.reshape(-1, 2)) + "\n")
    make("Benign", "round", lambda k: cv2.circle(k, (128, 128), 50, 1, -1))
    make("Benign", "elongated", lambda k: cv2.ellipse(k, (128, 128), (90, 3), 30, 0, 360, 1, -1))
    make("Malignant", "two", lambda k: (cv2.circle(k, (80, 80), 30, 1, -1), cv2.circle(k, (190, 190), 12, 1, -1)))
    make("Malignant", "rgbmask", lambda k: cv2.circle(k, (128, 128), 40, 1, -1), rgb=True)
    make("Malignant", "nolabel", lambda k: cv2.circle(k, (128, 128), 20, 1, -1), polygon=False)
    rows, exc = polygon_fidelity(log, root, lbl)
    d = {r["image"]: r for r in rows}
    assert d["round.png"]["dice"] > 0.98 and d["rgbmask.png"]["dice"] > 0.98 and d["rgbmask.png"]["mask_raw_shape"] == "256x256x3"
    assert d["elongated.png"]["dice"] < d["round.png"]["dice"] and d["elongated.png"]["circularity"] < d["round.png"]["circularity"]
    assert d["two.png"]["components"] == 2 and d["two.png"]["area_outside_largest_pct"] > 5
    assert len(exc) == 1 and exc[0]["image"] == "nolabel.png"
    summ = list(csv.DictReader(open(OUT / "polygon_fidelity_bus_uc_summary.csv")))
    assert any(s["level"].startswith("least compact decile") for s in summ)
    # sweep summaries
    fake = []
    for s in SEEDS:
        for i in range(9):
            for nms in NMSS:
                for c in CONFS:
                    det = c < 0.5 or i % 2 == 0
                    fake.append(dict(seed=s, train="combined", test="busi", image=f"{i}.png", H=100, W=100, contrast=float(i), nms=nms, conf=c,
                                     detected=det, iou=0.7 * det, dice=0.8 * det, hd95=5.0 if det else np.nan, asd=1.0 if det else np.nan,
                                     hd95_pct=5.0 if det else np.nan))
    summarise_sweep(fake, log)
    s1 = list(csv.DictReader(open(OUT / "threshold_sweep_summary.csv")))
    r = [x for x in s1 if float(x["conf"]) == 0.5][0]
    assert abs(float(r["detection"]) - 5 / 9) < 1e-9 and abs(float(r["hd95_pct_pen"]) - (5 * 5 + 4 * 100) / 9) < 1e-9 and int(r["n_images"]) == 9
    s2 = list(csv.DictReader(open(OUT / "threshold_sweep_by_contrast_tertile.csv")))
    assert {x["tertile"] for x in s2} == {"low", "mid", "high"} and all(int(x["n_images"]) == 3 for x in s2)
    # configuration record (no weights in the synthetic setting)
    cfg = config_record(log, hash_weights=False)
    assert {"versions", "predict_settings", "validation_settings", "weights", "timing"} <= set(cfg)
    assert cfg["validation_settings"]["batch"] == 8 and cfg["predict_settings"]["retina_masks"] is True
    print("[selftest] contrast, confidence filtering, metric cache, robust mask reading (grey/BGR/BGRA/16-bit/resized),"
          " yaml fix, strict gate (identical passes; Dice +2e-6, detection, missing and extra records stop; +5e-7 passes),"
          " 810->811 bound, polygon fidelity (round/elongated/two-component/3-channel/excluded), sweep summaries, config record:"
          " all checks passed\nSELFTEST PASSED")

def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true"); g.add_argument("--check", action="store_true"); g.add_argument("--full", action="store_true")
    g.add_argument("--timing", action="store_true", help="re-run only the interleaved timing (results of the other parts are kept)")
    a = ap.parse_args()
    if a.selftest: return selftest()
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / ("check_log.txt" if a.check else "timing_log.txt" if a.timing else "run_log.txt"), "w", encoding="utf-8")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"step11 {time.strftime('%Y-%m-%d %H:%M')} | root {ROOT} | {'check' if a.check else 'full run'}")
    if not check(log): raise SystemExit("CHECK FAILED - fix the items above first.")
    if a.check: return
    if a.timing:
        log("[7] inference time only (interleaved rounds)"); run_timing(log); log("DONE - send timing_equal_batch.csv, timing_gpu_state.csv and timing_log.txt"); return
    log("[1] polygon fidelity (BUS_UC)"); polygon_fidelity(log)
    log("[2] GATE: YOLOv8m-seg baseline reproduction (conf 0.25, NMS 0.7)"); base = yolo_baseline(log)
    log("[3] GATE: U-Net checkpoint compatibility and reproduction"); unet_baseline(log)
    log("[4-5] threshold sweep and contrast tertiles"); rows = run_sweep(base, log); summarise_sweep(rows, log)
    log("[6] AP by IoU threshold"); run_ap(log)
    log("[7] inference time"); run_timing(log)
    log("[8] BUS_UC 810 -> 811 bound"); bus_uc_bound(base, log)
    log("DONE - zip and send the folder eval_R2_3_R2_5")

if __name__ == "__main__":
    main()
