"""
Step 8 - Controlled 2x2 experiment on the NCCF clinical images (Reviewer 1 comment 4, Reviewer 2 comment 4).

Question: do the radiologists' visible caliper markers, or the caliper-guided choice of the evaluated mask component,
inflate the Scenario E agreement reported in the paper?

Design (everything else fixed: same 3 weights, imgsz 640, conf 0.25, NMS IoU 0.7, retina_masks=True, device 0)
  Image     : ORIGINAL (markers visible)  vs  INPAINTED (coloured overlay pixels removed, OpenCV Telea)
  Selection : CALIPER-GUIDED   = step5 rule: connected component of the union of all predicted masks that contains
                                 the caliper intersection (uses the reference -> partly circular)
              CONFIDENCE-BASED = mask of the single highest-confidence instance (ties: first in Ultralytics order).
                                 Implemented in select_confidence(), which does not receive the caliper box at all.
  A = original  + caliper-guided    reproduction of the published step5 result (HARD GATE)
  B = inpainted + caliper-guided
  C = original  + confidence-based
  D = inpainted + confidence-based  PRIMARY clinical analysis (no markers, no reference used for selection)

Reference: the caliper box is extracted ONCE from the ORIGINAL image with step5.detect_crosslines() and is used
only AFTER the evaluated mask has been chosen, to compute the metrics.

Handling rules (documented in the outputs)
  * No predicted mask: detected=False, centre_hit=False, box_IoU=0 (counted as a gross failure), width/height errors
    undefined (NaN, excluded from error means; the number of such images is reported per seed and condition).
  * Missing patient identifier: primary CIs treat each such image as its own patient cluster; sensitivity analyses
    report (i) image-level bootstrap and (ii) unknown images grouped by an inferred identifier (5-digit file prefix,
    or acquisition date from 17-digit time-stamped file names).
  * Images excluded after QC review are excluded from ALL conditions (paired design) and listed with the reason.

Gates
  1. QC gate (before any inference): QC_APPROVED.txt must contain "Reviewer: <name>" and "Date: YYYY-MM-DD";
     the reviewed image list (qc_inpainting.csv) must equal the current dataset; every saved inpainted PNG must match
     its approved file SHA-1 and decode to the array regenerated now; qc_review.csv must give exactly one valid
     decision (ok / exclude) for every flagged image, with a reason for every exclusion, and no row for an unknown
     image. The APPROVED PNG files (not regenerated arrays) are the inputs of conditions B and D.
  2. Reproduction gate (before any comparison): the three published step5 per-image CSVs must exist, contain the
     required columns, have no duplicated image identifiers or invalid values, and list exactly the same 96 valid
     images (42 benign, 54 malignant) as now. Condition A must then match them for every valid image and seed:
     identical booleans (detected, centre_hit) and |diff| <= 1e-6 for box_iou, box_iou_union, width/height errors
     and biases. Any discrepancy is written to reproduction_mismatches.csv and the analysis STOPS (no override).
  A is checked on all 96 valid images; QC exclusions then apply identically to A, B, C and D in the analysis.

Usage (run from the folder that contains step5_nccf_caliper_eval.py):
    python step8_nccf_caliper_control.py --selftest   synthetic test of every path and both gates
    python step8_nccf_caliper_control.py --qc-only    build inpainted images + QC files, then stop
    python step8_nccf_caliper_control.py              full run (requires QC approval)
"""
import os, sys, csv, math, time, argparse, hashlib, re
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, cv2
from pathlib import Path

# ----------------------------------------------------------------------------------------------- settings
ROOT     = Path(r"D:/PhD/sable maam proposal 2025/Paper 2 Yolo8")    # single project folder - no fallback paths
DATA     = ROOT / "inference_input 2"                                   # benign/ and malignant/ (100 images)
PMAP_CSV = ROOT / "inference_input" / "processing_results.csv"
OLD_EVAL = ROOT / "eval_NCCF"                                           # published step5 outputs
OUT      = ROOT / "eval_NCCF_control"
WEIGHTS  = {"combined_seed0": ROOT / "yolo_runs/combined_seg_ep100/weights/best.pt",
            "combined_seed1": ROOT / "yolo_runs_unified_seed1/combined_seg/weights/best.pt",
            "combined_seed2": ROOT / "yolo_runs_unified_seed2/combined_seg/weights/best.pt"}
PRED_KW  = dict(imgsz=640, conf=0.25, iou=0.7, retina_masks=True, verbose=False)   # identical to step5
SKIP     = ("_mask", "_crop_overlay", "_crop", "_crop_mask", "_anon")
EXTS     = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXPECTED = dict(valid=96, benign=42, malignant=54)
# overlay removal and QC thresholds
CHROMA_THR, DILATE_PX, INPAINT_R = 30, 2, 5     # coloured = max(RGB)-min(RGB) > 30; grow 2 px; Telea radius 5 px
REVIEW_AREA       = 0.02                        # > 2% of the image removed -> review
OUTSIDE_PX_REVIEW = 150                         # removed pixels away from the caliper lines -> review
CALIPER_ZONE_PX   = 12                          # distance from the caliper dots that still counts as "target"
WHITE_V, WHITE_CHROMA, WHITE_MIN_PX, END_RADIUS = 225, 20, 12, 10
REPRO_TOL = 1e-6
N_BOOT, SEED_BOOT = 2000, 0
CONDS = {"A": ("original", "caliper"), "B": ("inpainted", "caliper"),
         "C": ("original", "confidence"), "D": ("inpainted", "confidence")}
CONTRASTS = [("A", "B"), ("A", "C"), ("C", "D"), ("B", "D"), ("A", "D")]
GROUPS = ("all", "benign", "malignant")

# ------------------------------------------------- functions shared with step5 (imported so they are identical)
try:
    _argv = sys.argv; sys.argv = sys.argv[:1]                    # step5 reads sys.argv at import time
    from step5_nccf_caliper_eval import detect_crosslines, bbox, box_iou, HSV_LOWER, HSV_UPPER, CYAN_LOWER, CYAN_UPPER
    sys.argv = _argv; SHARED_SRC = "imported from step5_nccf_caliper_eval.py"
except Exception as e:                                           # pragma: no cover
    sys.argv = _argv
    raise SystemExit(f"Cannot import step5_nccf_caliper_eval.py ({e}). Run this script from the folder that contains it.")

def sha1(a): return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()
def sha1_file(p): return hashlib.sha1(Path(p).read_bytes()).hexdigest()
REQ_REPRO_COLS = ["image", "label", "caliper_valid", "detected", "centre_hit", "box_iou", "box_iou_union",
                  "width_err_pct", "height_err_pct", "width_bias_pct", "height_bias_pct"]
BOOL_FIELDS = ["detected", "centre_hit"]
NUM_FIELDS  = ["box_iou", "box_iou_union", "width_err_pct", "height_err_pct", "width_bias_pct", "height_bias_pct"]
NAN_ALLOWED = {"width_err_pct", "height_err_pct", "width_bias_pct", "height_bias_pct"}   # undefined when no mask

# ----------------------------------------------------------------------------------------------- inpainting + QC
def chroma(img):
    b, g, r = [c.astype(np.int16) for c in cv2.split(img)]
    return np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)

def caliper_dots(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (cv2.inRange(hsv, HSV_LOWER, HSV_UPPER) | cv2.inRange(hsv, CYAN_LOWER, CYAN_UPPER)) > 0

def removal_mask(img):
    """Coloured overlay pixels (caliper dots/lines, end markers, coloured text) + the step5 caliper HSV ranges."""
    m = ((chroma(img) > CHROMA_THR) | caliper_dots(img)).astype(np.uint8) * 255
    if DILATE_PX: m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE_PX + 1,) * 2))
    return m

def caliper_endpoints(img):
    yy, xx = np.where(caliper_dots(img))
    if len(xx) < 15: return []
    pts = np.stack([xx, yy], 1)
    return [tuple(int(v) for v in pts[i]) for i in (xx.argmin(), xx.argmax(), yy.argmin(), yy.argmax())]

def inpaint_and_qc(img):
    m = removal_mask(img)
    out = cv2.inpaint(img, m, INPAINT_R, cv2.INPAINT_TELEA)
    residual = int((chroma(out) > CHROMA_THR).sum())
    residual_cal = int(caliper_dots(out).sum())
    # removed pixels away from the caliper dots (other overlays, or removal spilling into anatomy)
    dots = caliper_dots(img).astype(np.uint8)
    zone = cv2.dilate(dots, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CALIPER_ZONE_PX + 1,) * 2)) > 0
    outside = int(((m > 0) & ~zone).sum())
    # possible WHITE/GREY markers near the caliper end points (a colour rule cannot remove them)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    white = (grey >= WHITE_V) & (chroma(img) <= WHITE_CHROMA) & (m == 0)
    white_near = 0
    for (x, y) in caliper_endpoints(img):
        white_near = max(white_near, int(white[max(0, y - END_RADIUS):y + END_RADIUS + 1, max(0, x - END_RADIUS):x + END_RADIUS + 1].sum()))
    area = float((m > 0).mean())
    reasons = []
    if residual_cal > 0: reasons.append(f"residual caliper-colour pixels={residual_cal}")
    if residual > 20: reasons.append(f"residual coloured pixels={residual}")
    if area > REVIEW_AREA: reasons.append(f"large removal area={100*area:.1f}%")
    if outside > OUTSIDE_PX_REVIEW: reasons.append(f"{outside} removed px away from the calipers")
    if white_near >= WHITE_MIN_PX: reasons.append(f"possible white/grey marker near caliper end ({white_near} px)")
    qc = dict(removed_px=int((m > 0).sum()), removed_pct=round(100 * area, 3), removed_outside_caliper_zone_px=outside,
              residual_coloured_px=residual, residual_caliper_colour_px=residual_cal, white_near_endpoint_px=white_near,
              reasons=reasons)
    return out, m, zone, qc

def qc_panel(img, m, zone, out):
    over = img.copy(); over[(m > 0) & zone] = (255, 0, 255); over[(m > 0) & ~zone] = (0, 165, 255)
    bar = np.full((img.shape[0], 6, 3), 255, np.uint8)
    panel = np.hstack([img, bar, over, bar, out])
    for i, t in enumerate(["original", "removed: magenta=calipers, orange=elsewhere", "inpainted"]):
        cv2.putText(panel, t, (8 + i * (img.shape[1] + 6), 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return panel

# ----------------------------------------------------------------------------------------------- selection + metrics
def instances(result, H, W):
    """(mask bool HxW, confidence, class) per predicted instance; masks MUST be at the original resolution."""
    if result.masks is None or len(result.boxes) == 0: return []
    ms = result.masks.data.cpu().numpy() > 0.5
    if ms.shape[1:] != (H, W):
        raise SystemExit(f"mask shape {ms.shape[1:]} != image shape {(H, W)} - retina_masks must give native resolution")
    cf = result.boxes.conf.cpu().numpy(); cl = result.boxes.cls.cpu().numpy().astype(int)
    if len(cf) != len(ms): raise SystemExit("number of masks and boxes differ")
    return [(ms[i], float(cf[i]), result.names[int(cl[i])]) for i in range(len(cf))]

def union_of(inst, H, W):
    u = np.zeros((H, W), bool)
    for mk, _, _ in inst: u |= mk
    return u

def select_confidence(inst, H, W):
    """Highest-confidence instance mask. Receives NO caliper information."""
    if not inst: return np.zeros((H, W), bool)
    k = int(np.argmax([c for _, c, _ in inst]))           # first maximum = Ultralytics order on ties
    return inst[k][0].copy()

def select_caliper(inst, cal, H, W):
    """step5 rule: component of the union mask that contains the caliper intersection."""
    union = union_of(inst, H, W)
    cx, cy = (cal[0] + cal[2]) // 2, (cal[1] + cal[3]) // 2
    cy_, cx_ = min(cy, H - 1), min(cx, W - 1)
    if not union[cy_, cx_]: return np.zeros((H, W), bool)
    _, lab = cv2.connectedComponents(union.astype(np.uint8), connectivity=8)
    return lab == lab[cy_, cx_]

def metrics(inst, sel, cal, H, W, label):
    """Everything that uses the reference happens here, AFTER `sel` has been fixed."""
    union = union_of(inst, H, W)
    top = max(inst, key=lambda t: t[1]) if inst else None
    cx, cy = (cal[0] + cal[2]) // 2, (cal[1] + cal[3]) // 2
    cy_, cx_ = min(cy, H - 1), min(cx, W - 1)
    cw, ch = cal[2] - cal[0], cal[3] - cal[1]
    qb = bbox(sel)
    biou = box_iou(qb, cal) if qb else 0.0
    cal_box = np.zeros((H, W), bool); cal_box[cal[1]:cal[3] + 1, cal[0]:cal[2] + 1] = True
    return dict(
        detected=bool(union.any()), n_instances=len(inst),
        top_conf=round(top[1], 4) if top else np.nan, top_class=top[2] if top else "none",
        class_agree=(top[2] == label) if top else False,
        centre_hit=bool(sel[cy_, cx_]), box_iou=float(biou), gross_failure=bool(biou < 0.5),
        width_err_pct=100 * abs((qb[2] - qb[0]) - cw) / cw if qb else np.nan,
        height_err_pct=100 * abs((qb[3] - qb[1]) - ch) / ch if qb else np.nan,
        width_bias_pct=100 * ((qb[2] - qb[0]) - cw) / cw if qb else np.nan,
        height_bias_pct=100 * ((qb[3] - qb[1]) - ch) / ch if qb else np.nan,
        box_iou_union=box_iou(bbox(union), cal) if union.any() else 0.0,
        # other predicted instances: three explicit definitions (none of them is "detections outside the tumour")
        n_instances_disjoint_from_selected=sum(1 for mk, _, _ in inst if mk.any() and not (mk & sel).any()),
        n_instances_outside_caliper_box=sum(1 for mk, _, _ in inst if mk.any() and not (mk & cal_box).any()),
        pred_area_outside_selected_pct=100 * float((union & ~sel).sum()) / union.sum() if union.any() else 0.0)

def draw(img, cal, sel, union):
    v = img.copy(); rest = (union & ~sel).astype(np.uint8)
    for mk, col in ((rest, (255, 128, 0)), (sel.astype(np.uint8), (0, 0, 255))):
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(v, cs, -1, col, 2)
    cv2.rectangle(v, (cal[0], cal[1]), (cal[2], cal[3]), (0, 255, 0), 2)
    return v

# ----------------------------------------------------------------------------------------------- statistics
def boot_ci(vals, groups, n=N_BOOT, seed=SEED_BOOT):
    """Cluster bootstrap of the mean (each group resampled as a whole). groups=None -> image-level bootstrap."""
    vals = np.asarray(vals, float)
    groups = np.arange(len(vals)) if groups is None else np.asarray(groups)
    ok = ~np.isnan(vals); vals, groups = vals[ok], groups[ok]
    if len(vals) == 0: return float("nan"), float("nan")
    ug = np.unique(groups); rng = np.random.default_rng(seed); idx = {g: np.where(groups == g)[0] for g in ug}
    ms = [np.mean(np.concatenate([vals[idx[g]] for g in rng.choice(ug, len(ug))])) for _ in range(n)]
    return float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))

def wilcoxon_p(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    if len(d) == 0 or np.all(d == 0): return 1.0, int((d != 0).sum())
    return float(wilcoxon(d, zero_method="wilcox").pvalue), int((d != 0).sum())

def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o): run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj

METRICS = ["detected", "centre_hit", "box_iou", "width_err_pct", "height_err_pct", "gross_failure",
           "n_instances", "n_instances_disjoint_from_selected", "n_instances_outside_caliper_box",
           "pred_area_outside_selected_pct", "class_agree"]

def inferred_cluster(image_rel, patient):
    """Sensitivity clustering for images without a patient identifier."""
    if not str(patient).startswith("unk_"): return patient
    stem = Path(image_rel).stem
    m = re.match(r"^(\d{5})(?:\D|$)", stem)
    if m: return "pid_" + m.group(1)                       # e.g. 41547-13 -> patient folder 41547
    m = re.match(r"^(20\d{6})\d{9}$", stem)
    if m: return "date_" + m.group(1)                      # time-stamped file -> same acquisition day
    return patient

# ----------------------------------------------------------------------------------------------- data
def load_images():
    pmap = {}
    if PMAP_CSV.exists():
        first = open(PMAP_CSV, encoding="utf-8-sig").readline()
        for r in csv.DictReader(open(PMAP_CSV, encoding="utf-8-sig"), delimiter=";" if ";" in first else ","):
            parts = r["relative_path"].replace("/", "\\").split("\\")
            if len(parts) >= 3: pmap[r["file"]] = parts[-2]
    imgs = [p for p in sorted(DATA.rglob("*")) if p.suffix.lower() in EXTS and not any(p.stem.endswith(s) for s in SKIP)]
    recs = []
    for ip in imgs:
        rel = ip.relative_to(DATA).parts; label = rel[0].lower()
        patient = ip.parent.name if ip.parent.name.lower() not in ("benign", "malignant") else pmap.get(ip.name, "unk_" + ip.stem)
        img = cv2.imread(str(ip))
        cal, ctype = detect_crosslines(img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        valid = None
        if cal is not None:
            a_, b_ = (cal[2] - cal[0]) / 2, (cal[3] - cal[1]) / 2
            valid = bool(min(a_, b_) >= 20 and min(a_, b_) / max(a_, b_) >= 0.1)
        image = str(Path(*rel))
        recs.append(dict(path=ip, image=image, label=label, patient=patient, cluster_alt=inferred_cluster(image, patient),
                         img=img, cal=cal, caliper_type=ctype, caliper_valid=valid))
    return recs

def stem_of(image): return Path(image).with_suffix("").as_posix().replace("/", "__")

def build_inpainted(recs, log, write=True):
    if write: (OUT / "inpainted").mkdir(parents=True, exist_ok=True); (OUT / "qc").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in recs:
        out, m, zone, qc = inpaint_and_qc(r["img"])
        r["img_inp"] = out
        cal_after, _ = detect_crosslines(out, cv2.cvtColor(out, cv2.COLOR_BGR2GRAY))
        if cal_after is not None: qc["reasons"].append("calipers still detectable after removal")
        if r["caliper_type"] == "type_B": qc["reasons"].append("type_B (markers in a bottom panel)")
        row = dict(image=r["image"], label=r["label"], patient=r["patient"], caliper_type=r["caliper_type"],
                   caliper_valid=r["caliper_valid"], **{k: v for k, v in qc.items() if k != "reasons"},
                   caliper_still_detectable_after=cal_after is not None, needs_review=bool(qc["reasons"]),
                   review_reason="; ".join(qc["reasons"]), sha1_array=sha1(out), sha1_png_file="")
        if write:
            png = OUT / "inpainted" / f"{stem_of(r['image'])}.png"
            cv2.imwrite(str(png), out)
            if sha1(cv2.imread(str(png))) != row["sha1_array"]: raise SystemExit(f"PNG round-trip changed pixels: {png}")
            row["sha1_png_file"] = sha1_file(png)
            cv2.imwrite(str(OUT / "qc" / f"{stem_of(r['image'])}.png"), qc_panel(r["img"], m, zone, out))
        rows.append(row)
    return rows

def write_qc(rows, log):
    keys = list(rows[0])
    with open(OUT / "qc_inpainting.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    flagged = [r for r in rows if r["needs_review"]]
    with open(OUT / "qc_review.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "label", "review_reason", "decision", "reviewer_note"])
        for r in flagged: w.writerow([r["image"], r["label"], r["review_reason"], "", ""])
    panels = sorted((OUT / "qc").glob("*.png"))
    for s in range(0, len(panels), 12):
        tiles = [cv2.resize(cv2.imread(str(p)), (900, 300)) for p in panels[s:s + 12]]
        for t, p in zip(tiles, panels[s:s + 12]): cv2.putText(t, p.stem[:60], (8, 292), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        while len(tiles) % 2: tiles.append(np.full((300, 900, 3), 255, np.uint8))
        cv2.imwrite(str(OUT / f"qc_sheet_{s // 12 + 1:02d}.jpg"), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    (OUT / "QC_INSTRUCTIONS.txt").write_text(
        "QC review before inference\n"
        "1. Open every qc_sheet_*.jpg (or the single panels in qc/). Left: original; middle: removed pixels\n"
        "   (magenta = on/near the calipers, orange = elsewhere); right: inpainted image.\n"
        "   Check (a) no caliper dot, line or end marker remains - including WHITE or GREY markers;\n"
        "   (b) nothing other than overlays was removed (orange areas must be text/labels, not anatomy);\n"
        "   (c) the lesion border is not visibly distorted.\n"
        f"2. In qc_review.csv ({len(flagged)} flagged images) write decision = ok or exclude for EVERY row\n"
        "   (add a short reviewer_note). 'exclude' removes the image from ALL four conditions, with the reason logged.\n"
        "   If you see a problem in an image that is NOT listed, add a row for it.\n"
        "3. Copy QC_APPROVED_TEMPLATE.txt to QC_APPROVED.txt and fill in BOTH lines:\n"
        "      Reviewer: <your name>\n      Date: YYYY-MM-DD\n"
        "4. Run the full analysis. Do not edit the inpainted images: their checksums are verified.\n")
    (OUT / "QC_APPROVED_TEMPLATE.txt").write_text("Reviewer: \nDate: \n")
    log(f"QC: {len(rows)} images | median removed {np.median([r['removed_pct'] for r in rows]):.2f}% | "
        f"calipers still detectable after removal: {sum(r['caliper_still_detectable_after'] for r in rows)} | "
        f"flagged for review: {len(flagged)} -> qc_review.csv, qc_sheet_*.jpg, QC_INSTRUCTIONS.txt")

def qc_gate(rows, log):
    """Stop before inference unless the reviewed, approved inpainted images are exactly the ones that will be used.
    Returns (exclusions {image: reason}, approved inpainted arrays {image: BGR array}, reviewer, date)."""
    import datetime
    def fail(msg): raise SystemExit(f"QC GATE FAILED: {msg} - inference not started.")
    appr, rev, qcf = OUT / "QC_APPROVED.txt", OUT / "qc_review.csv", OUT / "qc_inpainting.csv"
    for f in (qcf, rev): 
        if not f.exists(): fail(f"{f.name} not found - run --qc-only first")
    if not appr.exists(): fail("QC_APPROVED.txt not found")
    txt = appr.read_text(encoding="utf-8", errors="replace")
    mn = re.search(r"^[ \t]*Reviewer[ \t]*:[ \t]*(\S[^\r\n]*?)[ \t]*$", txt, re.M | re.I)
    md = re.search(r"^[ \t]*Date[ \t]*:[ \t]*(\S+)[ \t]*$", txt, re.M | re.I)
    if not mn: fail("QC_APPROVED.txt must contain a non-empty line 'Reviewer: <name>'")
    if not md: fail("QC_APPROVED.txt must contain a line 'Date: YYYY-MM-DD'")
    try: datetime.datetime.strptime(md.group(1), "%Y-%m-%d")
    except ValueError: fail(f"invalid approval date '{md.group(1)}' (use YYYY-MM-DD)")
    reviewer, date = mn.group(1), md.group(1)
    # reviewed image list == current dataset, no duplicates
    approved = list(csv.DictReader(open(qcf, encoding="utf-8")))
    for col in ("image", "sha1_array", "sha1_png_file", "needs_review"):
        if approved and col not in approved[0]: fail(f"qc_inpainting.csv lacks column '{col}' - re-run --qc-only")
    ids = [a["image"] for a in approved]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup: fail(f"duplicated images in qc_inpainting.csv: {dup[:3]}")
    now = {r["image"] for r in rows}
    if set(ids) != now:
        fail(f"reviewed image list differs from the dataset (only reviewed: {sorted(set(ids) - now)[:3]}, "
             f"not reviewed: {sorted(now - set(ids))[:3]})")
    approved = {a["image"]: a for a in approved}
    # saved PNG files: present, byte-identical to the approved file, and equal to the array regenerated now
    inp = {}
    for r in rows:
        a = approved[r["image"]]; png = OUT / "inpainted" / f"{stem_of(r['image'])}.png"
        if not png.exists(): fail(f"approved inpainted file missing: {png.name}")
        if not a["sha1_png_file"] or sha1_file(png) != a["sha1_png_file"]: fail(f"inpainted file modified after approval: {png.name}")
        arr = cv2.imread(str(png))
        if arr is None or sha1(arr) != a["sha1_array"] or a["sha1_array"] != r["sha1_array"]:
            fail(f"inpainted pixels differ from the approved/regenerated image: {png.name}")
        inp[r["image"]] = arr
    # review decisions
    revrows = list(csv.DictReader(open(rev, encoding="utf-8-sig")))
    if revrows and not {"image", "decision", "reviewer_note"} <= set(revrows[0]):
        fail("qc_review.csv must have the columns image, decision, reviewer_note")
    rids = [x["image"].strip() for x in revrows]
    dup = sorted({i for i in rids if rids.count(i) > 1})
    if dup: fail(f"duplicated decisions in qc_review.csv: {dup[:3]}")
    unknown = sorted(set(rids) - now)
    if unknown: fail(f"qc_review.csv refers to images that are not in the dataset: {unknown[:3]}")
    dec = {x["image"].strip(): (x["decision"].strip().lower(), (x.get("reviewer_note") or "").strip()) for x in revrows}
    invalid = sorted(im for im, (d, _) in dec.items() if d not in ("ok", "exclude"))
    if invalid: fail(f"missing or invalid decision (must be ok or exclude) for: {invalid[:3]}")
    flagged = sorted(im for im in now if str(approved[im]["needs_review"]) == "True")
    missing = [im for im in flagged if im not in dec]
    if missing: fail(f"no decision for {len(missing)} flagged images, e.g. {missing[:3]}")
    noreason = sorted(im for im, (d, n) in dec.items() if d == "exclude" and not n)
    if noreason: fail(f"exclusion without a reason in reviewer_note: {noreason[:3]}")
    excl = {im: n for im, (d, n) in dec.items() if d == "exclude"}
    log(f"QC gate passed | reviewer: {reviewer} | date: {date} | images {len(now)} | flagged {len(flagged)} | "
        f"decisions {len(dec)} | excluded after review: {len(excl)}")
    return excl, inp, reviewer, date

# ----------------------------------------------------------------------------------------------- gates on A
def reproduction_gate(per_image, recs, log):
    """Condition A must reproduce the published step5 per-image results. No override: any problem stops the run."""
    problems, mism, lines = [], [], []
    valid_now = {r["image"]: r["label"] for r in recs if r["caliper_valid"] is True}
    nb = sum(v == "benign" for v in valid_now.values()); nm_ = sum(v == "malignant" for v in valid_now.values())
    if (len(valid_now), nb, nm_) != (EXPECTED["valid"], EXPECTED["benign"], EXPECTED["malignant"]):
        problems.append(f"current valid set is {(len(valid_now), nb, nm_)}, expected {tuple(EXPECTED.values())}")
    def as_num(v, field):
        v = "" if v is None else str(v).strip()
        if v in ("", "nan", "NaN", "None"):
            return float("nan") if field in NAN_ALLOWED else None
        try:
            x = float(v)
        except ValueError:
            return None
        return x if (math.isfinite(x) or field in NAN_ALLOWED) else None
    for mname in WEIGHTS:
        f = OLD_EVAL / f"nccf_per_image_{mname}.csv"
        if not f.exists(): problems.append(f"{mname}: published file missing ({f})"); continue
        rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
        cols = set(rows[0]) if rows else set()
        miss_cols = [c for c in REQ_REPRO_COLS if c not in cols]
        if miss_cols: problems.append(f"{mname}: required columns missing {miss_cols}"); continue
        ids = [r["image"] for r in rows]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup: problems.append(f"{mname}: duplicated image identifiers in the published file {dup[:3]}")
        bad_valid = [r["image"] for r in rows if str(r["caliper_valid"]) not in ("True", "False", "None", "")]
        if bad_valid: problems.append(f"{mname}: invalid caliper_valid values for {bad_valid[:3]}")
        old = {r["image"]: r for r in rows if str(r["caliper_valid"]) == "True"}
        if set(old) != set(valid_now):
            problems.append(f"{mname}: valid image sets differ (only published {sorted(set(old) - set(valid_now))[:3]}, "
                            f"only now {sorted(set(valid_now) - set(old))[:3]})")
        lab_bad = [im for im in set(old) & set(valid_now) if old[im]["label"].strip().lower() != valid_now[im]]
        if lab_bad: problems.append(f"{mname}: labels differ for {lab_bad[:3]}")
        new_rows = [r for r in per_image if r["model"] == mname and r["condition"] == "A" and r["caliper_valid"] is True]
        nid = [r["image"] for r in new_rows]
        ndup = sorted({i for i in nid if nid.count(i) > 1})
        if ndup: problems.append(f"{mname}: duplicated images in the reproduced results {ndup[:3]}")
        new = {r["image"]: r for r in new_rows}
        compared = 0
        for im in sorted(valid_now):
            o, n = old.get(im), new.get(im)
            if o is None or n is None:
                mism.append(dict(model=mname, image=im, field="record", published="present" if o else "MISSING",
                                 now="present" if n else "MISSING")); continue
            compared += 1
            for k in BOOL_FIELDS:
                ov = str(o[k]).strip()
                if ov not in ("True", "False"): problems.append(f"{mname}: invalid boolean {k}='{ov}' for {im}"); continue
                if ov != str(bool(n[k])): mism.append(dict(model=mname, image=im, field=k, published=ov, now=str(bool(n[k]))))
            for k in NUM_FIELDS:
                a, b = as_num(o[k], k), as_num(n[k], k)
                if a is None: problems.append(f"{mname}: invalid numeric {k}='{o[k]}' for {im} (published)"); continue
                if b is None: problems.append(f"{mname}: invalid numeric {k}='{n[k]}' for {im} (reproduced)"); continue
                if math.isnan(a) != math.isnan(b) or (not math.isnan(a) and abs(a - b) > REPRO_TOL):
                    mism.append(dict(model=mname, image=im, field=k, published=a, now=b))
        lines.append(f"{mname}: {compared}/{len(valid_now)} valid images compared")
    ok = not problems and not mism
    with open(OUT / "reproduction_mismatches.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "image", "field", "published", "now"]); w.writeheader()
        for p_ in problems: w.writerow(dict(model="", image="", field="STRUCTURE", published=p_, now=""))
        w.writerows(mism)
    status = "REPRODUCED" if ok else "NOT REPRODUCED"
    lines += [f"structural problems: {len(problems)}"] + [f"  - {p_}" for p_ in problems]
    lines += [f"field mismatches: {len(mism)} (see reproduction_mismatches.csv)", f"STATUS: {status} (tolerance {REPRO_TOL})"]
    (OUT / "reproduction_check_A.txt").write_text("\n".join(lines))
    for l in lines: log("  " + l)
    if not ok:
        raise SystemExit("REPRODUCTION GATE FAILED: condition A does not reproduce the published step5 results. "
                         "Analysis stopped; explain every discrepancy before comparing B, C and D.")
    return status

# ----------------------------------------------------------------------------------------------- run + analysis
def run(recs, predict_fns, log):
    per_image = []
    for mname, predict in predict_fns.items():
        t0 = time.time()
        for r in recs:
            H, W = r["img"].shape[:2]
            preds = {"original": predict(str(r["path"]), H, W),        # path input, exactly as step5
                     "inpainted": predict(r["img_inp"], H, W)}         # BGR array, same pixel format as cv2.imread
            for cond, (src, selection) in CONDS.items():
                base = dict(model=mname, condition=cond, image_version=src, selection=selection, image=r["image"],
                            patient=r["patient"], cluster_alt=r["cluster_alt"], label=r["label"],
                            caliper_type=r["caliper_type"], caliper_valid=r["caliper_valid"], excluded_after_qc=r.get("excluded", False))
                inst = preds[src]
                if r["cal"] is None:
                    per_image.append({**base, "detected": bool(inst), "n_instances": len(inst)}); continue
                sel = select_confidence(inst, H, W) if selection == "confidence" else select_caliper(inst, r["cal"], H, W)
                per_image.append({**base, **metrics(inst, sel, r["cal"], H, W, r["label"])})
                if mname.endswith("seed0"):
                    d = OUT / "vis" / cond / r["label"]; d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{Path(r['image']).stem}.png"),
                                draw(r["img"] if src == "original" else r["img_inp"], r["cal"], sel, union_of(inst, H, W)))
        log(f"{mname}: {len(recs)} images x 2 versions predicted in {time.time() - t0:.0f} s")
    return per_image

def summarise(rows):
    out = dict(n_images=len(rows), n_patients=len({r["patient"] for r in rows}),
               n_no_prediction=int(sum(not r["detected"] for r in rows)))
    for k in METRICS:
        v = np.array([float(r[k]) for r in rows], float)
        fin = np.isfinite(v).any()
        out[k] = dict(mean=float(np.nanmean(v)) if fin else np.nan, median=float(np.nanmedian(v)) if fin else np.nan,
                      n=int(np.isfinite(v).sum()),
                      ci_patient=boot_ci(v, [r["patient"] for r in rows]),
                      ci_image=boot_ci(v, None),
                      ci_inferred=boot_ci(v, [r["cluster_alt"] for r in rows]))
    return out

def analyse(per_image, log):
    main = [r for r in per_image if r.get("caliper_valid") is True and not r.get("excluded_after_qc")]
    if not main: raise SystemExit("No image with a valid caliper reference left for analysis.")
    seeds = list(WEIGHTS)
    summ = {(m, c, g): summarise([r for r in main if r["model"] == m and r["condition"] == c and (g == "all" or r["label"] == g)])
            for m in seeds for c in CONDS for g in GROUPS}
    with open(OUT / "summary_by_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "group", "n_images", "n_patients", "n_no_prediction", "metric", "mean", "median", "n",
                    "ci95_patient_lo", "ci95_patient_hi", "ci95_image_lo", "ci95_image_hi", "ci95_inferred_cluster_lo", "ci95_inferred_cluster_hi"])
        for (m, c, g), s in summ.items():
            for k in METRICS:
                q = s[k]; w.writerow([m, c, g, s["n_images"], s["n_patients"], s["n_no_prediction"], k, q["mean"], q["median"], q["n"],
                                      *q["ci_patient"], *q["ci_image"], *q["ci_inferred"]])
    # tables: mean +/- SD over seeds; one file per group
    tables = {}
    for g in GROUPS:
        rows = []
        for c in ("D", "A", "B", "C"):                                       # D first: primary analysis
            row = dict(condition=c, role="PRIMARY (no markers, no reference in selection)" if c == "D" else
                       ("published reproduction" if c == "A" else "control"), image=CONDS[c][0], selection=CONDS[c][1],
                       n_images=summ[(seeds[0], c, g)]["n_images"], n_patients=summ[(seeds[0], c, g)]["n_patients"],
                       n_no_prediction_per_seed="/".join(str(summ[(m, c, g)]["n_no_prediction"]) for m in seeds))
            for k in METRICS:
                v = [summ[(m, c, g)][k]["mean"] for m in seeds]
                row[f"{k}_mean"] = float(np.nanmean(v)); row[f"{k}_sd"] = float(np.nanstd(v, ddof=1))
            for k in ("box_iou", "width_err_pct", "height_err_pct"):
                v = [summ[(m, c, g)][k]["median"] for m in seeds]
                row[f"{k}_median_mean"] = float(np.nanmean(v)); row[f"{k}_median_sd"] = float(np.nanstd(v, ddof=1))
            rows.append(row)
        tables[g] = rows
        with open(OUT / f"summary_table_{g}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # gross failures (box IoU < 0.5), every image x seed x condition
    with open(OUT / "gross_failures_boxIoU_below_0.5.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["condition", "model", "label", "image", "patient", "box_iou", "detected", "centre_hit", "n_instances"])
        for r in sorted(main, key=lambda r: (r["condition"], r["label"], r["image"], r["model"])):
            if r["gross_failure"]: w.writerow([r["condition"], r["model"], r["label"], r["image"], r["patient"], round(r["box_iou"], 4), r["detected"], r["centre_hit"], r["n_instances"]])
    # paired contrasts on seed-averaged per-image values
    idx = {(r["model"], r["condition"], r["image"]): r for r in main}
    images = sorted({r["image"] for r in main})
    info = {r["image"]: (r["patient"], r["cluster_alt"], r["label"]) for r in main}
    diff_rows, contrast_rows = [], []
    for k in ("box_iou", "centre_hit", "gross_failure", "width_err_pct", "height_err_pct", "n_instances_disjoint_from_selected"):
        pvals, tmp = [], []
        for (c1, c2) in CONTRASTS:
            avg = []
            for im in images:
                ds = []
                for m in seeds:
                    a, b = float(idx[(m, c1, im)][k]), float(idx[(m, c2, im)][k]); ds.append(a - b)
                    diff_rows.append(dict(metric=k, contrast=f"{c1}-{c2}", model=m, image=im, label=info[im][2],
                                          patient=info[im][0], value_1=a, value_2=b, diff=a - b))
                avg.append(np.nanmean(ds) if np.isfinite(ds).any() else np.nan)
            avg = np.array(avg, float)
            for g in GROUPS:
                sel = np.array([g == "all" or info[im][2] == g for im in images], dtype=bool)
                v = avg[sel]; ims = [im for im, s in zip(images, sel) if s]
                p, nz = wilcoxon_p(v)
                tmp.append(dict(metric=k, contrast=f"{c1}-{c2}", group=g, n_images=int(np.isfinite(v).sum()),
                                mean_diff=float(np.nanmean(v)), median_diff=float(np.nanmedian(v)), n_nonzero=nz, p_wilcoxon=p,
                                ci95_patient=boot_ci(v, [info[i][0] for i in ims]), ci95_image=boot_ci(v, None),
                                ci95_inferred_cluster=boot_ci(v, [info[i][1] for i in ims])))
                if g == "all": pvals.append(p)
        adj = holm(pvals); j = 0
        for t in tmp:
            t["p_holm_overall"] = float(adj[j]) if t["group"] == "all" else ""; j += t["group"] == "all"
        contrast_rows += tmp
    with open(OUT / "paired_differences_per_image_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diff_rows[0])); w.writeheader(); w.writerows(diff_rows)
    with open(OUT / "paired_contrasts.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["metric", "contrast", "group", "n_images", "mean_diff", "median_diff", "n_nonzero", "p_wilcoxon",
                                       "p_holm_overall", "ci95_patient_lo", "ci95_patient_hi", "ci95_image_lo", "ci95_image_hi",
                                       "ci95_inferred_cluster_lo", "ci95_inferred_cluster_hi"])
        for t in contrast_rows:
            w.writerow([t["metric"], t["contrast"], t["group"], t["n_images"], t["mean_diff"], t["median_diff"], t["n_nonzero"],
                        t["p_wilcoxon"], t["p_holm_overall"], *t["ci95_patient"], *t["ci95_image"], *t["ci95_inferred_cluster"]])
    # visual examples: largest A->D box-IoU change, plus typical unchanged cases
    dAD = {im: np.nanmean([float(idx[(m, 'A', im)]['box_iou']) - float(idx[(m, 'D', im)]['box_iou']) for m in seeds]) for im in images}
    worst = sorted(images, key=lambda im: -abs(dAD[im]))[:6]
    good = [im for im in sorted(images, key=lambda im: -float(idx[(seeds[0], 'D', im)]['box_iou'])) if abs(dAD[im]) < 0.02][:3]
    tiles_all = []
    for im in worst + good:
        tiles = []
        for c in CONDS:
            t = cv2.resize(cv2.imread(str(OUT / "vis" / c / info[im][2] / f"{Path(im).stem}.png")), (320, 320))
            cv2.putText(t, c, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2); tiles.append(t)
        tiles_all.append(np.hstack(tiles))
    if tiles_all: cv2.imwrite(str(OUT / "examples_A_B_C_D.jpg"), np.vstack(tiles_all), [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(OUT / "examples_list.txt", "w") as f:
        f.write("rows 1-6: largest |A-D| box-IoU change (seed-averaged); rows 7-9: typical unchanged cases\n"
                "colours: green = caliper reference box, red = evaluated mask, blue = other predicted masks\n")
        for im in worst + good: f.write(f"{im}\tlabel={info[im][2]}\tmean(A-D) box IoU={dAD[im]:+.3f}\n")
    return tables, contrast_rows

def write_methods_note(log_lines):
    (OUT / "METHODS_NOTE.txt").write_text(__doc__ + "\nRun log:\n" + "\n".join(log_lines))

# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qc-only", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest: return selftest()
    OUT.mkdir(parents=True, exist_ok=True)
    log_lines = []; logf = open(OUT / ("run_log_qc.txt" if a.qc_only else "run_log.txt"), "w", encoding="utf-8")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush(); log_lines.append(s)
    log(f"step8 {time.strftime('%Y-%m-%d %H:%M')} | {'QC stage' if a.qc_only else 'full run'} | shared functions {SHARED_SRC}")
    log(f"settings: {PRED_KW} | chroma>{CHROMA_THR}, dilate {DILATE_PX}px, Telea r={INPAINT_R}")
    for nm, pth in [("DATA", DATA), ("patient map", PMAP_CSV), ("published step5", OLD_EVAL)] + list(WEIGHTS.items()):
        log(f"  {nm:16s} {'OK     ' if Path(pth).exists() else 'MISSING'} {pth}")
    if not DATA.exists(): raise SystemExit(f"NCCF image folder not found: {DATA}")
    if not PMAP_CSV.exists(): raise SystemExit(f"patient map not found: {PMAP_CSV}")
    recs = load_images()
    valid = [r for r in recs if r["caliper_valid"] is True]
    nb, nm_ = sum(r["label"] == "benign" for r in valid), sum(r["label"] == "malignant" for r in valid)
    log(f"images {len(recs)} (benign {sum(r['label']=='benign' for r in recs)}, malignant {sum(r['label']=='malignant' for r in recs)}) | "
        f"caliper types { {t: sum(r['caliper_type'] == t for r in recs) for t in sorted({str(r['caliper_type']) for r in recs})} }")
    log(f"valid references {len(valid)} (benign {nb}, malignant {nm_}) | patients {len({r['patient'] for r in valid})} | "
        f"images without patient ID {sum(str(r['patient']).startswith('unk_') for r in valid)} "
        f"(primary: own cluster; sensitivity: inferred clusters {len({r['cluster_alt'] for r in valid})})")
    if (len(valid), nb, nm_) != (EXPECTED["valid"], EXPECTED["benign"], EXPECTED["malignant"]):
        raise SystemExit(f"STOP: expected {EXPECTED} valid references as in the paper, found {(len(valid), nb, nm_)}")
    with open(OUT / "excluded_images.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "label", "caliper_type", "stage", "reason"])
        for r in recs:
            if r["caliper_valid"] is not True:
                w.writerow([r["image"], r["label"], r["caliper_type"], "reference", "no caliper detected" if r["cal"] is None else "fails validity rule (semi-axis >= 20 px, aspect >= 0.1)"])
    rows = build_inpainted(recs, log, write=a.qc_only)
    if a.qc_only:
        write_qc(rows, log); log("QC stage finished - review the images, fill qc_review.csv, create QC_APPROVED.txt, then run the full analysis.")
        return
    excl, approved_inp, reviewer, qc_date = qc_gate(rows, log)
    for r in recs: r["img_inp"] = approved_inp[r["image"]]          # conditions B and D use the APPROVED files
    with open(OUT / "excluded_images.csv", "a", newline="") as f:
        w = csv.writer(f)
        for r in recs:
            if r["image"] in excl:
                r["excluded"] = True; w.writerow([r["image"], r["label"], r["caliper_type"], "QC review", excl[r["image"]] or "excluded by reviewer"])
    from ultralytics import YOLO
    fns = {}
    for mname, wp in WEIGHTS.items():
        if not Path(wp).exists(): raise SystemExit(f"weights not found: {wp}")
        model = YOLO(str(wp))
        fns[mname] = (lambda mdl: (lambda src, H, W: instances(mdl.predict(src, device=0, **PRED_KW)[0], H, W)))(model)
    per_image = run(recs, fns, log)
    keys = sorted({k for r in per_image for k in r}, key=lambda k: (k not in ("model", "condition", "image"), k))
    with open(OUT / "per_image_all_conditions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(per_image)
    log("Reproduction gate (condition A vs published step5, all valid images, all seeds):")
    status = reproduction_gate(per_image, recs, log)
    tables, contrasts = analyse(per_image, log)
    log("\nSummary, mean over seeds (D = primary analysis):")
    for g in GROUPS:
        for t in tables[g]:
            log(f"  {g:9s} {t['condition']} n={t['n_images']:2d}  centre_hit={t['centre_hit_mean']:.3f}  boxIoU={t['box_iou_mean']:.3f}"
                f" (median {t['box_iou_median_mean']:.3f})  |W|={t['width_err_pct_mean']:.1f}%  |H|={t['height_err_pct_mean']:.1f}%"
                f"  gross={100*t['gross_failure_mean']:.1f}%  other-disjoint={t['n_instances_disjoint_from_selected_mean']:.2f}"
                f"  no-pred/seed={t['n_no_prediction_per_seed']}")
    log("\nPaired contrasts, box IoU, all valid images:")
    for c in contrasts:
        if c["metric"] == "box_iou" and c["group"] == "all":
            log(f"  {c['contrast']}: mean diff {c['mean_diff']:+.3f}  CI patient [{c['ci95_patient'][0]:+.3f},{c['ci95_patient'][1]:+.3f}]"
                f"  p_holm={c['p_holm_overall']:.4g}")
    log(f"\nReproduction status: {status}\nDone. Send the folder eval_NCCF_control (the inpainted\\, qc\\ and vis\\ subfolders are optional).")
    write_methods_note(log_lines)

# ----------------------------------------------------------------------------------------------- self test
def selftest():
    """Synthetic tests (no data, no weights): every code path, and every rejection case of both gates."""
    import tempfile, inspect
    global DATA, OUT, OLD_EVAL, PMAP_CSV, WEIGHTS, EXPECTED
    tmp = Path(tempfile.mkdtemp()); DATA, OUT, OLD_EVAL, PMAP_CSV = tmp / "data", tmp / "out", tmp / "published", tmp / "none.csv"
    WEIGHTS = {"combined_seed0": None, "combined_seed1": None, "combined_seed2": None}
    EXPECTED = dict(valid=8, benign=4, malignant=4)
    rng = np.random.default_rng(1)
    for i in range(8):
        lab_ = "benign" if i < 4 else "malignant"; (DATA / lab_).mkdir(parents=True, exist_ok=True)
        g = cv2.GaussianBlur(np.clip(rng.gamma(2.0, 45, (420, 460)), 0, 255).astype(np.uint8), (5, 5), 0)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        cx, cy, ax, ay = 220 + 10 * i, 200, 70 + 5 * i, 45
        cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (25, 25, 25), -1)
        for x in range(cx - ax, cx + ax + 1, 6): cv2.circle(img, (x, cy), 1, (140, 215, 215), -1)
        for y in range(cy - ay, cy + ay + 1, 6): cv2.circle(img, (cx, y), 1, (200, 230, 0), -1)
        for (x, y), col in (((cx - ax, cy), (140, 215, 215)), ((cx + ax, cy), (140, 215, 215)), ((cx, cy - ay), (200, 230, 0)), ((cx, cy + ay), (200, 230, 0))):
            cv2.drawMarker(img, (x, y), col, cv2.MARKER_CROSS, 9, 1)
        cv2.imwrite(str(DATA / lab_ / f"{'2022030710' + str(4100000 + i) if i % 2 else '4154' + str(i) + '-1'}.png"), img)
    def fake(src, H, W):
        im = cv2.imread(src) if isinstance(src, str) else src
        dark = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) < 45).astype(np.uint8)
        dark = cv2.morphologyEx(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lb, st, _ = cv2.connectedComponentsWithStats(dark)
        if n < 2: return []
        lesion = lb == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        distract = np.zeros((H, W), bool); distract[350:400, 30:90] = True
        return [(distract, 0.4, "malignant"), (lesion, 0.9, "benign")]
    quiet = lambda s_: None
    def log(s_): print("[selftest]", s_)
    results = []
    def expect_fail(name, fn):
        try: fn()
        except SystemExit as e: results.append((name, "rejected", str(e)[:90])); return
        raise AssertionError(f"gate did NOT reject: {name}")
    def expect_repro_fail(name, keyword):
        expect_fail(name, lambda: reproduction_gate(per, recs, quiet))
        report = (OUT / "reproduction_check_A.txt").read_text() + (OUT / "reproduction_mismatches.csv").read_text()
        assert keyword in report, f"{name}: rejected, but '{keyword}' not reported"
        results[-1] = (name, "rejected", f"reason reported: '{keyword}'")
    def expect_pass(name, fn):
        out = fn(); results.append((name, "passed", "")); return out
    def write_csv(path, rows_, keys=None):
        keys = keys or list(rows_[0])
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows_)
    OUT.mkdir(parents=True)
    recs = load_images(); assert sum(r["caliper_valid"] is True for r in recs) == 8, "synthetic calipers not detected"
    H0, W0 = recs[0]["img"].shape[:2]
    # ---- selection independence
    assert "cal" not in inspect.signature(select_confidence).parameters, "select_confidence must not receive calipers"
    inst = fake(str(recs[0]["path"]), H0, W0)
    assert sha1(select_confidence(inst, H0, W0)) == sha1(inst[1][0]), "top-confidence mask not selected"
    results.append(("confidence selection ignores calipers / picks top instance", "passed", ""))
    # ---- QC stage
    rows = build_inpainted(recs, quiet, write=True); write_qc(rows, quiet)
    assert not any(r["caliper_still_detectable_after"] for r in rows), "calipers survived inpainting"
    cur = lambda: build_inpainted(recs, quiet, write=False)
    appr = OUT / "QC_APPROVED.txt"
    expect_fail("QC: approval file missing", lambda: qc_gate(cur(), quiet))
    appr.write_text(""); expect_fail("QC: empty approval file", lambda: qc_gate(cur(), quiet))
    appr.write_text("Reviewer: \nDate: 2026-12-16\n"); expect_fail("QC: empty reviewer name", lambda: qc_gate(cur(), quiet))
    appr.write_text("Reviewer: Test\n"); expect_fail("QC: missing date", lambda: qc_gate(cur(), quiet))
    appr.write_text("Reviewer: Test\nDate: 16/12/2026\n"); expect_fail("QC: invalid date format", lambda: qc_gate(cur(), quiet))
    appr.write_text("Reviewer: Test Reviewer\nDate: 2026-12-16\n")
    expect_pass("QC: valid approval, no flagged images", lambda: qc_gate(cur(), quiet))
    png = OUT / "inpainted" / f"{stem_of(recs[1]['image'])}.png"; backup = png.read_bytes()
    png.unlink(); expect_fail("QC: inpainted PNG missing", lambda: qc_gate(cur(), quiet))
    arr = cv2.imdecode(np.frombuffer(backup, np.uint8), cv2.IMREAD_COLOR); arr[10, 10] = (arr[10, 10] + 7) % 255
    cv2.imwrite(str(png), arr); expect_fail("QC: inpainted PNG modified after approval", lambda: qc_gate(cur(), quiet))
    png.write_bytes(backup)
    qrows = list(csv.DictReader(open(OUT / "qc_inpainting.csv")))
    write_csv(OUT / "qc_inpainting.csv", qrows[1:]); expect_fail("QC: reviewed list misses an image", lambda: qc_gate(cur(), quiet))
    write_csv(OUT / "qc_inpainting.csv", qrows + [qrows[0]]); expect_fail("QC: duplicated image in reviewed list", lambda: qc_gate(cur(), quiet))
    write_csv(OUT / "qc_inpainting.csv", qrows)
    # flagged image: mark image 0 as needing review in the approved list
    flag = recs[0]["image"]
    qflag = [dict(q, needs_review="True") if q["image"] == flag else q for q in qrows]
    write_csv(OUT / "qc_inpainting.csv", qflag)
    hdr = ["image", "label", "review_reason", "decision", "reviewer_note"]
    base = dict(image=flag, label="benign", review_reason="test flag", decision="", reviewer_note="")
    write_csv(OUT / "qc_review.csv", [base], hdr); expect_fail("QC: missing decision for flagged image", lambda: qc_gate(cur(), quiet))
    write_csv(OUT / "qc_review.csv", [], hdr); expect_fail("QC: flagged image absent from review file", lambda: qc_gate(cur(), quiet))
    write_csv(OUT / "qc_review.csv", [dict(base, decision="maybe")], hdr); expect_fail("QC: invalid decision value", lambda: qc_gate(cur(), quiet))
    write_csv(OUT / "qc_review.csv", [dict(base, decision="ok"), dict(base, decision="exclude", reviewer_note="x")], hdr)
    expect_fail("QC: duplicated decision rows", lambda: qc_gate(cur(), quiet))
    write_csv(OUT / "qc_review.csv", [dict(base, decision="ok"), dict(base, image="benign/not_in_dataset.png", decision="exclude", reviewer_note="x")], hdr)
    expect_fail("QC: exclusion of an image not in the dataset", lambda: qc_gate(cur(), quiet))
    write_csv(OUT / "qc_review.csv", [dict(base, decision="exclude")], hdr); expect_fail("QC: exclusion without a reason", lambda: qc_gate(cur(), quiet))
    write_csv(OUT / "qc_review.csv", [dict(base, decision="exclude", reviewer_note="white marker left")], hdr)
    excl, inp, rv, dt = expect_pass("QC: valid exclusion with reason", lambda: qc_gate(cur(), quiet))
    assert excl == {flag: "white marker left"}
    write_csv(OUT / "qc_review.csv", [dict(base, decision="ok", reviewer_note="checked")], hdr)
    excl, inp, rv, dt = expect_pass("QC: valid 'ok' decision", lambda: qc_gate(cur(), quiet))
    for r in recs: r["img_inp"] = inp[r["image"]]
    # ---- full pipeline with the approved arrays
    per = run(recs, {m: fake for m in WEIGHTS}, quiet)
    # ---- reproduction gate
    OLD_EVAL.mkdir()
    ks = ["model", "image", "patient", "label", "caliper_type", "caliper_valid", "detected", "top_class", "class_agree", "centre_hit",
          "box_iou", "box_iou_union", "width_err_pct", "height_err_pct", "width_bias_pct", "height_bias_pct"]
    pub = {m: [{k: r.get(k, "") for k in ks} for r in per if r["model"] == m and r["condition"] == "A"] for m in WEIGHTS}
    def publish(mod=None):
        for m in WEIGHTS:
            rows_ = [dict(x) for x in pub[m]]
            if mod and m == "combined_seed1": rows_ = mod(rows_)
            if rows_ is None: (OLD_EVAL / f"nccf_per_image_{m}.csv").unlink(missing_ok=True); continue
            write_csv(OLD_EVAL / f"nccf_per_image_{m}.csv", rows_, [k for k in ks if not rows_ or k in rows_[0]])
    publish(); expect_pass("REPRO: identical published results", lambda: reproduction_gate(per, recs, quiet))
    publish(lambda r_: None); expect_repro_fail("REPRO: published file missing", "published file missing")
    publish(lambda r_: [{k: v for k, v in x.items() if k != "box_iou_union"} for x in r_]); expect_repro_fail("REPRO: required column missing", "required columns missing")
    publish(lambda r_: r_[1:]); expect_repro_fail("REPRO: published record missing", "record")
    publish(lambda r_: r_ + [r_[0]]); expect_repro_fail("REPRO: duplicated image identifier", "duplicated image identifiers")
    publish(lambda r_: [dict(r_[0], box_iou="abc")] + r_[1:]); expect_repro_fail("REPRO: invalid numeric value", "invalid numeric box_iou='abc'")
    publish(lambda r_: [dict(r_[0], box_iou="")] + r_[1:]); expect_repro_fail("REPRO: empty box_iou", "invalid numeric box_iou=''")
    publish(lambda r_: [dict(r_[0], box_iou=str(float(r_[0]["box_iou"]) + 0.01))] + r_[1:]); expect_repro_fail("REPRO: numeric difference 0.01", ",box_iou,")
    publish(lambda r_: [dict(r_[0], box_iou=str(float(r_[0]["box_iou"]) + 5e-7))] + r_[1:]); expect_pass("REPRO: difference 5e-7 within tolerance", lambda: reproduction_gate(per, recs, quiet))
    publish(lambda r_: [dict(r_[0], centre_hit="False" if str(r_[0]["centre_hit"]) == "True" else "True")] + r_[1:]); expect_repro_fail("REPRO: boolean mismatch", ",centre_hit,")
    publish(lambda r_: [dict(r_[0], detected="yes")] + r_[1:]); expect_repro_fail("REPRO: invalid boolean", "invalid boolean detected='yes'")
    publish(lambda r_: [dict(r_[0], label="malignant" if r_[0]["label"] == "benign" else "benign")] + r_[1:]); expect_repro_fail("REPRO: label differs", "labels differ")
    publish(lambda r_: [dict(r_[0], caliper_valid="False")] + r_[1:]); expect_repro_fail("REPRO: valid image set differs", "valid image sets differ")
    publish(); expect_pass("REPRO: restored valid input", lambda: reproduction_gate(per, recs, quiet))
    # ---- analysis on the QC-approved set (one exclusion applied to all conditions)
    for r in per:
        if r["image"] == flag: r["excluded_after_qc"] = True
    tables, contrasts = analyse(per, quiet)
    assert all(t["n_images"] == 7 for g in GROUPS[:1] for t in tables[g]), "exclusion not applied to all conditions"
    results.append(("ANALYSIS: exclusion applied identically to A, B, C and D (n = 7 in every condition)", "passed", ""))
    need = ["summary_table_all.csv", "summary_table_benign.csv", "summary_table_malignant.csv", "summary_by_seed.csv", "paired_contrasts.csv",
            "paired_differences_per_image_seed.csv", "gross_failures_boxIoU_below_0.5.csv", "qc_inpainting.csv", "qc_review.csv",
            "examples_A_B_C_D.jpg", "reproduction_mismatches.csv", "reproduction_check_A.txt", "QC_INSTRUCTIONS.txt", "QC_APPROVED_TEMPLATE.txt"]
    missing = [f for f in need if not (OUT / f).exists()]; assert not missing, missing
    for name, res, msg in results: log(f"{res:8s} {name}" + (f"  <- {msg}" if msg else ""))
    log(f"{len(results)} checks | outputs in {OUT}\nSELFTEST PASSED"); return OUT

if __name__ == "__main__":
    main()
