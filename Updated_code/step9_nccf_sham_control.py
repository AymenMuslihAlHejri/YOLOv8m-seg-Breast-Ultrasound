"""
Step 9 - Sham-inpainting SENSITIVITY analysis on the NCCF clinical images (Reviewer 1 comment 4, Reviewer 2 comment 4).

Why: in step8, removing the caliper markers by inpainting (D) lowered agreement compared with the original images (C).
That drop has two possible sources that step8 cannot separate:
  (i)  the model uses the visible markers (shortcut), or
  (ii) inpainting changes the image texture inside/around the lesion, independently of the markers.
The sham condition S applies an inpainting of comparable size and location to the ORIGINAL image, but never touches the
markers, so the markers stay visible while the lesion texture is modified.

THIS IS A SENSITIVITY ANALYSIS, NOT DEFINITIVE CAUSAL EVIDENCE OF SHORTCUT LEARNING. The sham mask cannot occupy the same
pixels as the real removal (those pixels are the markers), its area is slightly smaller after protecting the markers,
Telea fills differ with position, and the real removal also deletes non-caliper overlays (text, end markers). Any
difference between S and D therefore reflects markers AND these differences in where/how the texture is modified.

Conditions (all: same three frozen step8 weights, imgsz 640, conf 0.25, NMS IoU 0.7, retina_masks=True, device 0,
confidence-based selection = step8.select_confidence, which never receives the caliper box)
  C = original image                                 (= step8 condition C, re-predicted and checked)
  S = sham-inpainted original, markers kept           (new)
  D = QC-approved inpainted image, markers removed    (= step8 condition D, re-predicted and checked)

Sham mask, per image
  real caliper mask  = step8 removal mask restricted to the 12-px caliper zone (what the real inpainting removed there)
  sham mask          = real caliper mask rotated by 45 degrees about the centre of the caliper box (nearest neighbour),
                       minus every pixel within 7 px (Telea radius 5 + 2) of ANY real overlay pixel, so the markers are
                       neither overwritten nor used as fill source
  sham image S       = cv2.inpaint(original, sham mask, radius 5, TELEA)   - the step8 inpainting settings
Marker verification (gate - nothing is predicted unless every analysed image passes):
  every overlay pixel of the original is bit-identical in S; no pixel outside the sham mask changed;
  step5.detect_crosslines(S) returns exactly the original caliper box and type; the sham mask is not empty.
Overlap metrics: fraction of the caliper-derived lesion box covered by the real removal mask and by the sham mask,
sham/real caliper-mask area ratio, sham pixels inside the caliper zone. Texture descriptors inside the lesion box:
fill/tissue local-SD ratio for D and S (how much smoother the fill is than the surrounding tissue - comparable for both),
mean |grey change| for S (fill vs the true tissue) and for D (which also contains the removal of the bright markers
themselves, so it is NOT a pure texture measure).

Gates inherited from step8 (read-only use of its folder):
  step8 QC gate (approval, PNG checksums, review decisions) - D uses the APPROVED inpainted PNG files;
  C and D must reproduce step8 per_image_all_conditions.csv for all 96 valid images x 3 seeds (|diff| <= 1e-6,
  identical booleans), otherwise the analysis STOPS.
Analysis set: the same 95 paired images as step8 (96 valid minus the QC exclusion), three seeds.
Statistics: per-seed means with patient-clustered bootstrap CIs (2000); mean +/- SD across seeds; paired contrasts
C-S, S-D, C-D on seed-averaged per-image values (patient-cluster, image-level and inferred-cluster CIs, Wilcoxon,
Holm within each metric); Spearman association between the per-image C-D box-IoU decrease and the fraction of the
lesion box affected by the real inpainting (patient-cluster bootstrap CI), tertile table, and lesion-box size as context.

Outputs go to ROOT/eval_NCCF_sham. The step8 folder eval_NCCF_control is only read; its checksums are verified unchanged.

Usage (run from the folder that contains step5_nccf_caliper_eval.py and step8_nccf_caliper_control.py):
    python step9_nccf_sham_control.py --selftest   synthetic test (no data, no weights)
    python step9_nccf_sham_control.py --qc-only    build + verify the sham images and QC sheets, then stop
    python step9_nccf_sham_control.py              full run
"""
import os, csv, math, time, argparse, hashlib
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, cv2
from pathlib import Path

try:
    import step8_nccf_caliper_control as s8               # imports step5 itself; nothing in step5/step8 is modified
except SystemExit:
    raise
except Exception as e:                                    # pragma: no cover
    raise SystemExit(f"Cannot import step8_nccf_caliper_control.py ({e}). Run from the folder that contains it.")

# ----------------------------------------------------------------------------------------------- settings
OUT          = s8.ROOT / "eval_NCCF_sham"                 # new folder; step8 outputs are never written
SHAM_ANGLE   = 45.0
PROTECT_PX   = s8.INPAINT_R + 2                           # keep sham pixels (and their Telea neighbourhood) off the markers
CONDS3       = {"C": "original", "S": "sham", "D": "inpainted"}
ROLE         = {"C": "original, markers visible", "S": "sham inpainting, markers visible",
                "D": "real inpainting, markers removed (step8 primary)"}
CONTRASTS3   = [("C", "S"), ("S", "D"), ("C", "D")]
CMP_METRICS  = ["box_iou", "detected", "centre_hit", "gross_failure", "width_err_pct", "height_err_pct"]
REPRO_BOOL   = ["detected", "centre_hit", "gross_failure"]
REPRO_NUM    = ["box_iou", "box_iou_union", "width_err_pct", "height_err_pct", "width_bias_pct", "height_bias_pct"]
STATEMENT = ("Sham inpainting is a sensitivity analysis, not definitive causal evidence of shortcut learning: the sham "
             "mask is rotated (different pixels), slightly smaller after protecting the markers, Telea fills depend on "
             "position, and the real removal also deletes non-caliper overlays. Differences between S and D reflect the "
             "markers together with these differences in how the image texture is modified.")

def disk(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
def sha1_file(p): return hashlib.sha1(Path(p).read_bytes()).hexdigest()

# ----------------------------------------------------------------------------------------------- sham construction
def sham_mask(img, cal):
    """Returns (sham mask, real removal mask, real caliper-zone mask, caliper zone)."""
    H, W = img.shape[:2]
    real = s8.removal_mask(img) > 0
    dots = s8.caliper_dots(img)
    zone = cv2.dilate(dots.astype(np.uint8), disk(s8.CALIPER_ZONE_PX)) > 0
    real_cal = real & zone
    if cal is None or not real_cal.any():
        return np.zeros((H, W), bool), real, real_cal, zone
    cx, cy = (cal[0] + cal[2]) / 2.0, (cal[1] + cal[3]) / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), SHAM_ANGLE, 1.0)
    rot = cv2.warpAffine(real_cal.astype(np.uint8) * 255, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    protect = cv2.dilate(real.astype(np.uint8), disk(PROTECT_PX)) > 0
    return rot & ~protect, real, real_cal, zone

def verify_sham(img, S, sham, real, cal, ctype):
    """Markers must be untouched and still give the same reference. Returns (ok, reasons, details)."""
    changed = np.any(S != img, axis=2)
    out_change = int((changed & ~sham).sum())
    overlay_identical = int(np.all(S[real] == img[real])) if real.any() else 1
    dots = s8.caliper_dots(img)
    dots_kept = float(np.all(S[dots] == img[dots], axis=1).mean()) if dots.any() else float("nan")
    cal_after, type_after = s8.detect_crosslines(S, cv2.cvtColor(S, cv2.COLOR_BGR2GRAY))
    same_ref = (cal_after is not None and cal is not None and tuple(int(v) for v in cal_after) == tuple(int(v) for v in cal)
                and type_after == ctype)
    reasons = []
    if not sham.any(): reasons.append("empty sham mask")
    if out_change: reasons.append(f"{out_change} px changed outside the sham mask")
    if not overlay_identical: reasons.append("overlay/marker pixels changed")
    if not same_ref: reasons.append(f"caliper reference changed ({cal} -> {cal_after})")
    return not reasons, reasons, dict(px_changed_outside_sham=out_change, overlay_pixels_identical=bool(overlay_identical),
                                      caliper_dot_pixels_retained_pct=round(100 * dots_kept, 3),
                                      caliper_box_after_sham=str(cal_after), caliper_reference_identical=bool(same_ref))

def build_sham(recs, write, log):
    """Builds S for every image with a caliper box; returns QC rows. D (approved step8 PNG) must already be in r['img_inp']."""
    if write: (OUT / "sham").mkdir(parents=True, exist_ok=True); (OUT / "qc").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in recs:
        img, cal = r["img"], r["cal"]
        if cal is None: r["img_sham"] = None; continue
        sham, real, real_cal, zone = sham_mask(img, cal)
        S = cv2.inpaint(img, sham.astype(np.uint8) * 255, s8.INPAINT_R, cv2.INPAINT_TELEA)
        ok, reasons, det = verify_sham(img, S, sham, real, cal, r["caliper_type"])
        r["img_sham"] = S
        H, W = img.shape[:2]
        box = np.zeros((H, W), bool); box[cal[1]:cal[3] + 1, cal[0]:cal[2] + 1] = True
        nbox = int(box.sum())
        g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
        gD = cv2.cvtColor(r["img_inp"], cv2.COLOR_BGR2GRAY).astype(float)
        gS = cv2.cvtColor(S, cv2.COLOR_BGR2GRAY).astype(float)
        row = dict(image=r["image"], label=r["label"], patient=r["patient"], caliper_valid=r["caliper_valid"],
                   excluded_after_qc=r.get("excluded", False), lesion_box_w=cal[2] - cal[0], lesion_box_h=cal[3] - cal[1],
                   lesion_box_px=nbox,
                   real_removed_px=int(real.sum()), real_caliper_zone_px=int(real_cal.sum()), sham_px=int(sham.sum()),
                   sham_to_real_caliper_area=round(sham.sum() / real_cal.sum(), 4) if real_cal.any() else float("nan"),
                   real_frac_lesion_box=round(float((real & box).sum()) / nbox, 6),
                   real_changed_frac_lesion_box=round(float((np.any(r["img_inp"] != img, axis=2) & box).sum()) / nbox, 6),
                   sham_frac_lesion_box=round(float((sham & box).sum()) / nbox, 6),
                   sham_px_in_caliper_zone=int((sham & zone).sum()), sham_px_on_real_overlay=int((sham & real).sum()),
                   real_mean_abs_grey_change_box_incl_markers=round(float(np.abs(gD - g0)[box].mean()), 4),
                   sham_mean_abs_grey_change_box=round(float(np.abs(gS - g0)[box].mean()), 4),
                   real_fill_texture_ratio_box=fill_texture_ratio(r["img_inp"], real, box),
                   sham_fill_texture_ratio_box=fill_texture_ratio(S, sham, box),
                   **det, verified=ok, verify_reason="; ".join(reasons), sha1_array=s8.sha1(S), sha1_png_file="")
        if write:
            png = OUT / "sham" / f"{s8.stem_of(r['image'])}.png"
            cv2.imwrite(str(png), S)
            if s8.sha1(cv2.imread(str(png))) != row["sha1_array"]: raise SystemExit(f"PNG round-trip changed pixels: {png}")
            row["sha1_png_file"] = sha1_file(png)
            cv2.imwrite(str(OUT / "qc" / f"{s8.stem_of(r['image'])}.png"), sham_panel(img, real_cal, sham, S, r["img_inp"]))
        rows.append(row)
    return rows

def fill_texture_ratio(out_img, mask, region):
    """Mean local SD (5x5) of the filled pixels / that of the untouched tissue ring around them, inside `region`.
    < 1 means the fill is smoother than the surrounding tissue (a texture change that does not depend on the markers)."""
    g = cv2.cvtColor(out_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m1, m2 = cv2.blur(g, (5, 5)), cv2.blur(g * g, (5, 5)); sd = np.sqrt(np.maximum(m2 - m1 * m1, 0))
    inner = mask & region
    ring = (cv2.dilate(mask.astype(np.uint8), disk(8)) > 0) & ~(cv2.dilate(mask.astype(np.uint8), disk(3)) > 0) & region
    if inner.sum() < 10 or ring.sum() < 10: return float("nan")
    return round(float(sd[inner].mean() / max(sd[ring].mean(), 1e-6)), 4)

def sham_panel(img, real_cal, sham, S, D):
    over = img.copy(); over[real_cal] = (255, 0, 255); over[sham] = (255, 255, 0)
    bar = np.full((img.shape[0], 6, 3), 255, np.uint8)
    panel = np.hstack([img, bar, over, bar, S, bar, D])
    for i, t in enumerate(["original (C)", "magenta=real caliper mask, cyan=sham mask", "sham (S): markers kept", "real inpainting (D)"]):
        cv2.putText(panel, t, (8 + i * (img.shape[1] + 6), 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return panel

def write_sham_qc(rows, log):
    with open(OUT / "sham_qc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    panels = sorted((OUT / "qc").glob("*.png"))
    for s in range(0, len(panels), 8):
        tiles = [cv2.resize(cv2.imread(str(p)), (1200, 300)) for p in panels[s:s + 8]]
        for t, p in zip(tiles, panels[s:s + 8]): cv2.putText(t, p.stem[:70], (8, 292), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.imwrite(str(OUT / f"sham_qc_sheet_{s // 8 + 1:02d}.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])

def sham_gate(rows, analysed, log):
    """Every analysed image must pass marker verification; saved PNGs (if any from --qc-only) must be unchanged."""
    bad = [r for r in rows if r["image"] in analysed and not r["verified"]]
    if bad:
        raise SystemExit("SHAM GATE FAILED (markers not intact or reference changed) for "
                         f"{len(bad)} image(s), e.g. {[(b['image'], b['verify_reason']) for b in bad[:3]]} - inference not started.")
    prev = OUT / "sham_qc.csv"
    if prev.exists():
        old = {x["image"]: x for x in csv.DictReader(open(prev, encoding="utf-8"))}
        diff = [r["image"] for r in rows if r["image"] in old and old[r["image"]]["sha1_array"] != r["sha1_array"]]
        if diff: raise SystemExit(f"SHAM GATE FAILED: sham images differ from those built in --qc-only for {diff[:3]} - inference not started.")
    n = sum(r["image"] in analysed for r in rows)
    log(f"Sham gate passed | {n} analysed images | overlay pixels identical, no change outside the sham mask, "
        f"caliper reference identical in all")

# ----------------------------------------------------------------------------------------------- reproduction of C and D
def reproduce_CD(per_image, recs, log):
    f = s8.OUT / "per_image_all_conditions.csv"
    problems, mism = [], []
    if not f.exists(): problems.append(f"step8 per-image file missing: {f}")
    rows = list(csv.DictReader(open(f, encoding="utf-8-sig"))) if f.exists() else []
    need = ["condition", "model", "image", "caliper_valid"] + REPRO_BOOL + REPRO_NUM
    if rows and [c for c in need if c not in rows[0]]: problems.append(f"step8 file lacks columns {[c for c in need if c not in rows[0]]}")
    valid = sorted(r["image"] for r in recs if r["caliper_valid"] is True)
    old = {}
    if not problems:
        for x in rows:
            if x["condition"] in ("C", "D") and x["caliper_valid"] == "True":
                k = (x["model"], x["condition"], x["image"])
                if k in old: problems.append(f"duplicated step8 row {k}")
                old[k] = x
    new = {(r["model"], r["condition"], r["image"]): r for r in per_image if r["condition"] in ("C", "D") and r.get("caliper_valid") is True}
    def num(v):
        v = "" if v is None else str(v).strip()
        if v.lower() in ("", "nan", "none"): return float("nan")
        try: return float(v)
        except ValueError: return None
    n_cmp = 0
    if not problems:
        for m in s8.WEIGHTS:
            for c in ("C", "D"):
                for im in valid:
                    o, n = old.get((m, c, im)), new.get((m, c, im))
                    if o is None or n is None:
                        mism.append(dict(model=m, condition=c, image=im, field="record", step8="present" if o else "MISSING",
                                         now="present" if n else "MISSING")); continue
                    n_cmp += 1
                    for k in REPRO_BOOL:
                        if str(o[k]).strip() != str(bool(n[k])):
                            mism.append(dict(model=m, condition=c, image=im, field=k, step8=o[k], now=str(bool(n[k]))))
                    for k in REPRO_NUM:
                        a, b = num(o[k]), float(n[k])
                        if a is None: problems.append(f"invalid value {k}='{o[k]}' ({m},{c},{im})"); continue
                        if math.isnan(a) != math.isnan(b) or (not math.isnan(a) and abs(a - b) > s8.REPRO_TOL):
                            mism.append(dict(model=m, condition=c, image=im, field=k, step8=a, now=b))
    with open(OUT / "reproduction_mismatches_CD.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "condition", "image", "field", "step8", "now"]); w.writeheader()
        for p in problems: w.writerow(dict(field="STRUCTURE", step8=p))
        w.writerows(mism)
    ok = not problems and not mism
    lines = [f"C and D vs step8 ({f})", f"records compared: {n_cmp} (expected {2 * len(s8.WEIGHTS) * len(valid)})",
             f"structural problems: {len(problems)}"] + [f"  - {p}" for p in problems] + \
            [f"field mismatches: {len(mism)}", f"STATUS: {'REPRODUCED' if ok else 'NOT REPRODUCED'} (tolerance {s8.REPRO_TOL})"]
    (OUT / "reproduction_check_CD.txt").write_text("\n".join(lines))
    for l in lines: log("  " + l)
    if not ok: raise SystemExit("REPRODUCTION GATE FAILED: C/D differ from step8 - analysis stopped (see reproduction_mismatches_CD.csv).")
    return "REPRODUCED"

# ----------------------------------------------------------------------------------------------- inference
def run3(recs, predict_fns, log):
    per_image = []
    for mname, predict in predict_fns.items():
        t0 = time.time()
        for r in recs:
            if r["cal"] is None: continue
            H, W = r["img"].shape[:2]
            src = {"C": str(r["path"]), "S": r["img_sham"], "D": r["img_inp"]}         # C: path input, exactly as step5/step8
            for c in CONDS3:
                inst = predict(src[c], H, W)
                sel = s8.select_confidence(inst, H, W)
                per_image.append(dict(model=mname, condition=c, image_version=CONDS3[c], selection="confidence", image=r["image"],
                                      patient=r["patient"], cluster_alt=r["cluster_alt"], label=r["label"],
                                      caliper_type=r["caliper_type"], caliper_valid=r["caliper_valid"],
                                      excluded_after_qc=r.get("excluded", False), **s8.metrics(inst, sel, r["cal"], H, W, r["label"])))
                if mname.endswith("seed0"):
                    d = OUT / "vis" / c / r["label"]; d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{Path(r['image']).stem}.png"),
                                s8.draw(r["img"] if c == "C" else src[c], r["cal"], sel, s8.union_of(inst, H, W)))
        log(f"{mname}: {sum(r['cal'] is not None for r in recs)} images x 3 versions predicted in {time.time() - t0:.0f} s")
    return per_image

# ----------------------------------------------------------------------------------------------- statistics
def spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0: return float("nan"), float("nan")
    r = spearmanr(x[ok], y[ok]); return float(r.correlation), float(r.pvalue)

def boot_rho(x, y, groups, n=s8.N_BOOT, seed=s8.SEED_BOOT):
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    ug = np.unique(groups); rng = np.random.default_rng(seed); idx = {g: np.where(groups == g)[0] for g in ug}; out = []
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        out.append(spearman(x[ii], y[ii])[0])
    out = np.array(out); out = out[np.isfinite(out)]
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if len(out) else (float("nan"), float("nan"))

def analyse3(per_image, qc_rows, log):
    main = [r for r in per_image if r.get("caliper_valid") is True and not r.get("excluded_after_qc")]
    if not main: raise SystemExit("No analysable image.")
    seeds, groups = list(s8.WEIGHTS), s8.GROUPS
    images = sorted({r["image"] for r in main})
    for c in CONDS3:
        for m in seeds:
            got = sorted(r["image"] for r in main if r["model"] == m and r["condition"] == c)
            if got != images: raise SystemExit(f"paired design broken: {c}/{m} has {len(got)} images, expected {len(images)}")
    info = {r["image"]: (r["patient"], r["cluster_alt"], r["label"]) for r in main}
    idx = {(r["model"], r["condition"], r["image"]): r for r in main}
    summ = {(m, c, g): s8.summarise([r for r in main if r["model"] == m and r["condition"] == c and (g == "all" or r["label"] == g)])
            for m in seeds for c in CONDS3 for g in groups}
    with open(OUT / "summary_by_seed_sham.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "group", "n_images", "n_patients", "n_no_prediction", "metric", "mean", "median", "n",
                    "ci95_patient_lo", "ci95_patient_hi", "ci95_image_lo", "ci95_image_hi", "ci95_inferred_cluster_lo", "ci95_inferred_cluster_hi"])
        for (m, c, g), s in summ.items():
            for k in s8.METRICS:
                q = s[k]; w.writerow([m, c, g, s["n_images"], s["n_patients"], s["n_no_prediction"], k, q["mean"], q["median"], q["n"],
                                      *q["ci_patient"], *q["ci_image"], *q["ci_inferred"]])
    # seed-averaged per-image values (used for pooled CIs, contrasts and association)
    avg = {(c, im): {k: float(np.nanmean([float(idx[(m, c, im)][k]) for m in seeds]))
                     if np.isfinite([float(idx[(m, c, im)][k]) for m in seeds]).any() else float("nan")
                     for k in CMP_METRICS} for c in CONDS3 for im in images}
    # ---- concise summary table
    table = []
    for g in groups:
        ims = [im for im in images if g == "all" or info[im][2] == g]
        for c in ("C", "S", "D"):
            row = dict(group=g, condition=c, description=ROLE[c], n_images=summ[(seeds[0], c, g)]["n_images"],
                       n_patients=summ[(seeds[0], c, g)]["n_patients"],
                       no_prediction_per_seed="/".join(str(summ[(m, c, g)]["n_no_prediction"]) for m in seeds))
            for k, lab in (("detected", "detection"), ("centre_hit", "centre_hit"), ("box_iou", "box_iou_mean"),
                           ("gross_failure", "gross_failure"), ("width_err_pct", "abs_width_err_pct"), ("height_err_pct", "abs_height_err_pct")):
                v = [summ[(m, c, g)][k]["mean"] for m in seeds]
                row[f"{lab}"] = float(np.nanmean(v)); row[f"{lab}_sd_seeds"] = float(np.nanstd(v, ddof=1))
                if k in ("detected", "centre_hit", "box_iou", "gross_failure"):
                    lo, hi = s8.boot_ci([avg[(c, im)][k] for im in ims], [info[im][0] for im in ims])
                    row[f"{lab}_ci95_patient_lo"], row[f"{lab}_ci95_patient_hi"] = lo, hi
            v = [summ[(m, c, g)]["box_iou"]["median"] for m in seeds]
            row["box_iou_median"] = float(np.nanmean(v)); row["box_iou_median_sd_seeds"] = float(np.nanstd(v, ddof=1))
            table.append(row)
    with open(OUT / "summary_C_S_D.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    # ---- paired contrasts
    diff_rows, contrasts = [], []
    for k in CMP_METRICS:
        tmp, pv = [], []
        for c1, c2 in CONTRASTS3:
            for im in images:
                for m in seeds:
                    a, b = float(idx[(m, c1, im)][k]), float(idx[(m, c2, im)][k])
                    diff_rows.append(dict(metric=k, contrast=f"{c1}-{c2}", model=m, image=im, label=info[im][2], patient=info[im][0],
                                          value_1=a, value_2=b, diff=a - b))
            d_all = np.array([avg[(c1, im)][k] - avg[(c2, im)][k] for im in images], float)
            for g in groups:
                sel = np.array([g == "all" or info[im][2] == g for im in images], bool)
                v, ims = d_all[sel], [im for im, s in zip(images, sel) if s]
                p, nz = s8.wilcoxon_p(v)
                tmp.append(dict(metric=k, contrast=f"{c1}-{c2}", group=g, n_images=int(np.isfinite(v).sum()),
                                mean_diff=float(np.nanmean(v)), median_diff=float(np.nanmedian(v)), n_nonzero=nz, p_wilcoxon=p,
                                ci_p=s8.boot_ci(v, [info[i][0] for i in ims]), ci_i=s8.boot_ci(v, None),
                                ci_c=s8.boot_ci(v, [info[i][1] for i in ims])))
                if g == "all": pv.append(p)
        adj = s8.holm(pv); j = 0
        for t in tmp:
            t["p_holm"] = float(adj[j]) if t["group"] == "all" else ""; j += t["group"] == "all"
        contrasts += tmp
    with open(OUT / "paired_differences_per_image_seed_sham.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diff_rows[0])); w.writeheader(); w.writerows(diff_rows)
    with open(OUT / "paired_contrasts_sham.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "contrast", "group", "n_images", "mean_diff", "median_diff", "n_nonzero", "p_wilcoxon", "p_holm_within_metric",
                    "ci95_patient_lo", "ci95_patient_hi", "ci95_image_lo", "ci95_image_hi", "ci95_inferred_cluster_lo", "ci95_inferred_cluster_hi"])
        for t in contrasts:
            w.writerow([t["metric"], t["contrast"], t["group"], t["n_images"], t["mean_diff"], t["median_diff"], t["n_nonzero"],
                        t["p_wilcoxon"], t["p_holm"], *t["ci_p"], *t["ci_i"], *t["ci_c"]])
    # ---- association with the fraction of the lesion box affected by inpainting
    q = {r["image"]: r for r in qc_rows}
    per = []
    for im in images:
        per.append(dict(image=im, label=info[im][2], patient=info[im][0],
                        dIoU_C_minus_D=avg[("C", im)]["box_iou"] - avg[("D", im)]["box_iou"],
                        dIoU_C_minus_S=avg[("C", im)]["box_iou"] - avg[("S", im)]["box_iou"],
                        dIoU_S_minus_D=avg[("S", im)]["box_iou"] - avg[("D", im)]["box_iou"],
                        real_frac_lesion_box=float(q[im]["real_frac_lesion_box"]), sham_frac_lesion_box=float(q[im]["sham_frac_lesion_box"]),
                        real_fill_texture_ratio_box=float(q[im]["real_fill_texture_ratio_box"]),
                        sham_fill_texture_ratio_box=float(q[im]["sham_fill_texture_ratio_box"]),
                        lesion_box_px=int(q[im]["lesion_box_px"])))
    with open(OUT / "per_image_association.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
    pairs = [("dIoU_C_minus_D", "real_frac_lesion_box", "PRIMARY: C-D decrease vs lesion-box fraction removed by the real inpainting"),

             ("dIoU_C_minus_D", "lesion_box_px", "context: C-D decrease vs lesion-box size"),
             ("real_frac_lesion_box", "lesion_box_px", "context: removed fraction vs lesion-box size (possible confounding)"),
             ("dIoU_C_minus_S", "sham_frac_lesion_box", "C-S decrease vs lesion-box fraction covered by the sham mask")]
    assoc = []
    for g in groups:
        sub = [p for p in per if g == "all" or p["label"] == g]
        for y, x, desc in pairs:
            rho, p = spearman([s[x] for s in sub], [s[y] for s in sub])
            lo, hi = boot_rho([s[x] for s in sub], [s[y] for s in sub], [s["patient"] for s in sub])
            assoc.append(dict(group=g, y=y, x=x, description=desc, n_images=len(sub), spearman_rho=rho, p_image_level=p,
                              rho_ci95_patient_lo=lo, rho_ci95_patient_hi=hi))
    with open(OUT / "association_inpainting_fraction.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(assoc[0])); w.writeheader(); w.writerows(assoc)
    x = np.array([p["real_frac_lesion_box"] for p in per]); cuts = np.quantile(x, [1 / 3, 2 / 3])
    tert = np.digitize(x, cuts, right=True)
    trows = []
    for t in range(3):
        sub = [p for p, tt in zip(per, tert) if tt == t]
        if not sub: continue
        row = dict(tertile=t + 1, n_images=len(sub), n_patients=len({s["patient"] for s in sub}),
                   real_frac_min=min(s["real_frac_lesion_box"] for s in sub), real_frac_max=max(s["real_frac_lesion_box"] for s in sub),
                   median_lesion_box_px=float(np.median([s["lesion_box_px"] for s in sub])))
        for y in ("dIoU_C_minus_D", "dIoU_C_minus_S", "dIoU_S_minus_D"):
            v = [s[y] for s in sub]; lo, hi = s8.boot_ci(v, [s["patient"] for s in sub])
            row[f"mean_{y}"], row[f"{y}_ci95_patient_lo"], row[f"{y}_ci95_patient_hi"] = float(np.mean(v)), lo, hi
        trows.append(row)
    with open(OUT / "association_tertiles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trows[0])); w.writeheader(); w.writerows(trows)
    # ---- visual examples: largest C-D decreases, shown as C | S | D (seed 0)
    order = sorted(per, key=lambda p: -p["dIoU_C_minus_D"])[:8]
    tiles_all = []
    for p in order:
        tiles = []
        for c in CONDS3:
            t = cv2.resize(cv2.imread(str(OUT / "vis" / c / p["label"] / f"{Path(p['image']).stem}.png")), (320, 320))
            cv2.putText(t, c, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2); tiles.append(t)
        tiles_all.append(np.hstack(tiles))
    if tiles_all: cv2.imwrite(str(OUT / "examples_C_S_D.jpg"), np.vstack(tiles_all), [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(OUT / "examples_list.txt", "w") as f:
        f.write("rows: the 8 largest seed-averaged C-D box-IoU decreases; columns C | S | D (seed 0)\n"
                "colours: green = caliper reference box, red = evaluated mask, blue = other predicted masks\n")
        for p in order: f.write(f"{p['image']}\tC-D={p['dIoU_C_minus_D']:+.3f}\tC-S={p['dIoU_C_minus_S']:+.3f}\treal_frac={p['real_frac_lesion_box']:.4f}\n")
    return table, contrasts, assoc, trows

def write_summary(table, contrasts, assoc, trows, qc_rows, analysed, header):
    L = header + ["", STATEMENT, "", "Concise summary (mean +/- SD across 3 seeds; [patient-cluster 95% CI of the seed-averaged mean])"]
    L.append(f"{'group':9s} {'cond':4s} {'n':>3s} {'detection %':>22s} {'centre hit %':>22s} {'box IoU mean':>24s} {'median':>7s} "
             f"{'gross %':>22s} {'no pred/seed':>12s}")
    for t in table:
        f = lambda k, s=100: f"{s*t[k]:.1f}+/-{s*t[k+'_sd_seeds']:.1f} [{s*t[k+'_ci95_patient_lo']:.1f},{s*t[k+'_ci95_patient_hi']:.1f}]"
        g = lambda k: f"{t[k]:.3f}+/-{t[k+'_sd_seeds']:.3f} [{t[k+'_ci95_patient_lo']:.3f},{t[k+'_ci95_patient_hi']:.3f}]"
        L.append(f"{t['group']:9s} {t['condition']:4s} {t['n_images']:3d} {f('detection'):>22s} {f('centre_hit'):>22s} "
                 f"{g('box_iou_mean'):>24s} {t['box_iou_median']:7.3f} {f('gross_failure'):>22s} {t['no_prediction_per_seed']:>12s}")
    L += ["", "Paired differences (seed-averaged per image; patient-cluster 95% CI; Holm within metric over C-S, S-D, C-D)"]
    for c in contrasts:
        if c["group"] == "all":
            L.append(f"  {c['metric']:15s} {c['contrast']:4s} mean {c['mean_diff']:+.3f} median {c['median_diff']:+.3f} "
                     f"[{c['ci_p'][0]:+.3f},{c['ci_p'][1]:+.3f}] p={c['p_wilcoxon']:.3g} p_holm={c['p_holm']:.3g}")
    L += ["", "Association (Spearman rho, patient-cluster 95% CI), all images"]
    for a in assoc:
        if a["group"] == "all":
            L.append(f"  {a['y']} ~ {a['x']}: rho {a['spearman_rho']:+.3f} [{a['rho_ci95_patient_lo']:+.3f},{a['rho_ci95_patient_hi']:+.3f}]"
                     f" p={a['p_image_level']:.3g}  ({a['description']})")
    L += ["", "Tertiles of the lesion-box fraction removed by the real inpainting"]
    for t in trows:
        L.append(f"  T{t['tertile']} n={t['n_images']} frac {t['real_frac_min']:.4f}-{t['real_frac_max']:.4f}: "
                 f"C-D {t['mean_dIoU_C_minus_D']:+.3f} [{t['dIoU_C_minus_D_ci95_patient_lo']:+.3f},{t['dIoU_C_minus_D_ci95_patient_hi']:+.3f}]  "
                 f"C-S {t['mean_dIoU_C_minus_S']:+.3f}  S-D {t['mean_dIoU_S_minus_D']:+.3f}")
    a = [r for r in qc_rows if r["image"] in analysed]
    L += ["", "Sham mask (analysed images): median sham/real caliper-mask area "
          f"{np.median([r['sham_to_real_caliper_area'] for r in a]):.2f}; median lesion-box fraction real "
          f"{np.median([r['real_frac_lesion_box'] for r in a]):.4f} vs sham {np.median([r['sham_frac_lesion_box'] for r in a]):.4f}; "
          f"median fill/tissue local-SD ratio in box real {np.nanmedian([r['real_fill_texture_ratio_box'] for r in a]):.2f} vs sham "
          f"{np.nanmedian([r['sham_fill_texture_ratio_box'] for r in a]):.2f} (<1 = smoother than tissue); caliper-dot pixels retained "
          f"{min(r['caliper_dot_pixels_retained_pct'] for r in a):.1f}% (minimum)"]
    (OUT / "SUMMARY_sham.txt").write_text("\n".join(L), encoding="utf-8")
    return L

# ----------------------------------------------------------------------------------------------- main
def prepare(log):
    """Load data and apply the step8 QC gate (read-only). Returns recs with img_inp = approved PNG."""
    recs = s8.load_images()
    valid = [r for r in recs if r["caliper_valid"] is True]
    nb, nm = sum(r["label"] == "benign" for r in valid), sum(r["label"] == "malignant" for r in valid)
    if (len(valid), nb, nm) != tuple(s8.EXPECTED.values()):
        raise SystemExit(f"STOP: expected {s8.EXPECTED} valid references, found {(len(valid), nb, nm)}")
    rows8 = s8.build_inpainted(recs, log, write=False)
    excl, approved, reviewer, date = s8.qc_gate(rows8, log)
    for r in recs:
        r["img_inp"] = approved[r["image"]]; r["excluded"] = r["image"] in excl
    analysed = {r["image"] for r in valid if not r["excluded"]}
    log(f"valid {len(valid)} | excluded after step8 QC {sorted(excl)} | analysed (paired) {len(analysed)}")
    return recs, analysed

def folder_hashes(d):
    return {str(p.relative_to(d)): sha1_file(p) for p in sorted(Path(d).rglob("*")) if p.is_file()}

def main(argv=None, predict_fns=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qc-only", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest: return selftest()
    if OUT.resolve() == s8.OUT.resolve(): raise SystemExit("output folder must differ from the step8 folder")
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []; logf = open(OUT / ("run_log_qc.txt" if a.qc_only else "run_log.txt"), "w", encoding="utf-8")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush(); lines.append(s)
    log(f"step9 sham sensitivity {time.strftime('%Y-%m-%d %H:%M')} | {'QC stage' if a.qc_only else 'full run'}")
    log(f"step8 folder (read-only): {s8.OUT} | output: {OUT}")
    log(f"sham: real caliper-zone mask rotated {SHAM_ANGLE:.0f} deg about the caliper-box centre, minus {PROTECT_PX}-px protection "
        f"around all overlays; Telea r={s8.INPAINT_R}; predict {s8.PRED_KW}")
    h_before = folder_hashes(s8.OUT)
    recs, analysed = prepare(log)
    prev = OUT / "sham_qc.csv"
    qc_rows = build_sham(recs, write=a.qc_only or not prev.exists(), log=log)   # full run keeps the --qc-only PNGs untouched
    nv = sum(r["verified"] for r in qc_rows if r["image"] in analysed)
    log(f"sham images built: {len(qc_rows)} | analysed images verified: {nv}/{len(analysed)}")
    if a.qc_only:
        write_sham_qc(qc_rows, log)
        log("QC stage finished - look at sham_qc_sheet_*.jpg (markers must be visible in column 3), then run the full analysis.")
        return
    if prev.exists() and not qc_rows[0]["sha1_png_file"]:
        oldq = {x["image"]: x for x in csv.DictReader(open(prev, encoding="utf-8"))}
        sham_gate(qc_rows, analysed, log)
        for r in qc_rows: r["sha1_png_file"] = oldq.get(r["image"], {}).get("sha1_png_file", "")
    else:
        sham_gate(qc_rows, analysed, log)
    if predict_fns is None:
        from ultralytics import YOLO
        predict_fns = {}
        for mname, wp in s8.WEIGHTS.items():
            if not Path(wp).exists(): raise SystemExit(f"weights not found: {wp}")
            mdl = YOLO(str(wp))
            predict_fns[mname] = (lambda md: (lambda src, H, W: s8.instances(md.predict(src, device=0, **s8.PRED_KW)[0], H, W)))(mdl)
    per_image = run3(recs, predict_fns, log)
    keys = sorted({k for r in per_image for k in r}, key=lambda k: (k not in ("model", "condition", "image"), k))
    with open(OUT / "per_image_C_S_D.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(per_image)
    log("Reproduction gate (C and D vs step8, all valid images, all seeds):")
    status = reproduce_CD(per_image, recs, log)
    write_sham_qc(qc_rows, log)
    table, contrasts, assoc, trows = analyse3(per_image, qc_rows, log)
    if folder_hashes(s8.OUT) != h_before: raise SystemExit("step8 folder changed during step9 - results not valid")
    log("step8 folder unchanged (checksums of all files identical before and after)")
    L = write_summary(table, contrasts, assoc, trows, qc_rows, analysed, lines[:])
    print("\n".join(L[len(lines):]))
    (OUT / "METHODS_NOTE.txt").write_text(__doc__ + f"\nReproduction of C and D: {status}\n", encoding="utf-8")
    log("\nDone. Send: SUMMARY_sham.txt, summary_C_S_D.csv, paired_contrasts_sham.csv, association_inpainting_fraction.csv, "
        "association_tertiles.csv, sham_qc.csv, reproduction_check_CD.txt, examples_C_S_D.jpg, sham_qc_sheet_01.jpg")

# ----------------------------------------------------------------------------------------------- self test
def selftest():
    """Synthetic data from step8's own self-test (no clinical data, no weights)."""
    global OUT
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        s8.selftest()                                      # builds synthetic images + approved step8 QC in a temp folder
    OUT = s8.OUT.parent / "eval_sham"
    quiet = lambda s_: None
    res = []
    def check(name, cond):
        if not cond: raise AssertionError(f"FAILED: {name}")
        res.append(name)
    def expect_stop(name, fn):
        try: fn()
        except SystemExit as e: res.append(f"{name} -> stopped: {str(e)[:70]}"); return
        raise AssertionError(f"not stopped: {name}")
    def fake(src, H, W):                                   # same synthetic predictor as step8
        im = cv2.imread(src) if isinstance(src, str) else src
        dark = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) < 45).astype(np.uint8)
        dark = cv2.morphologyEx(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lb, st, _ = cv2.connectedComponentsWithStats(dark)
        if n < 2: return []
        lesion = lb == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        distract = np.zeros((H, W), bool); distract[350:400, 30:90] = True
        return [(distract, 0.4, "malignant"), (lesion, 0.9, "benign")]
    fns = {m: fake for m in s8.WEIGHTS}
    # step8-style QC exclusion of one image, and a step8 per-image file for the C/D reproduction gate
    recs8 = s8.load_images(); flag = recs8[0]["image"]
    with open(s8.OUT / "qc_review.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "label", "review_reason", "decision", "reviewer_note"]); w.writerow([flag, "benign", "t", "exclude", "test exclusion"])
    _, inp, _, _ = s8.qc_gate(s8.build_inpainted(recs8, quiet, write=False), quiet)
    for r in recs8: r["img_inp"] = inp[r["image"]]; r["excluded"] = r["image"] == flag
    per8 = s8.run(recs8, fns, quiet)
    keys = sorted({k for r in per8 for k in r})
    with open(s8.OUT / "per_image_all_conditions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(per8)
    step8_csv = (s8.OUT / "per_image_all_conditions.csv").read_bytes()
    # ---- sham construction and verification
    recs, analysed = prepare(quiet)
    check("analysed set excludes the step8 QC exclusion (7 of 8)", len(analysed) == 7 and flag not in analysed)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_sham(recs, write=True, log=quiet)
    check("every image verified: overlay pixels identical, reference identical", all(r["verified"] for r in rows))
    check("caliper-dot pixels retained 100% in every sham image", all(r["caliper_dot_pixels_retained_pct"] == 100.0 for r in rows))
    check("no pixel changed outside the sham mask", all(r["px_changed_outside_sham"] == 0 for r in rows))
    check("sham mask never touches the real overlay mask", all(r["sham_px_on_real_overlay"] == 0 for r in rows))
    check("sham mask covers part of the lesion box", all(r["sham_frac_lesion_box"] > 0 for r in rows))
    check("real inpainting changes only masked pixels (changed fraction <= mask fraction)",
          all(r["real_changed_frac_lesion_box"] <= r["real_frac_lesion_box"] + 1e-9 for r in rows))
    check("sham/real caliper-mask area ratio in (0.3, 1.2]", all(0.3 < r["sham_to_real_caliper_area"] <= 1.2 for r in rows))
    r0 = recs[1]; sham, real, _, _ = sham_mask(r0["img"], r0["cal"])
    bad = r0["img_sham"].copy(); yy, xx = np.where(s8.caliper_dots(r0["img"])); bad[yy[0], xx[0]] = (90, 90, 90)
    check("verification REJECTS a sham image with one altered marker pixel", not verify_sham(r0["img"], bad, sham, real, r0["cal"], r0["caliper_type"])[0])
    bad2 = r0["img_sham"].copy(); bad2[5, 5] = (bad2[5, 5] + 9) % 255
    check("verification REJECTS a change outside the sham mask", not verify_sham(r0["img"], bad2, sham, real, r0["cal"], r0["caliper_type"])[0])
    write_sham_qc(rows, quiet)
    rows_bad = [dict(r, verified=False, verify_reason="test") if r["image"] == r0["image"] else r for r in rows]
    expect_stop("sham gate with one unverified analysed image", lambda: sham_gate(rows_bad, analysed, quiet))
    rows_alt = [dict(r, sha1_array="0" * 40) if r["image"] == r0["image"] else r for r in rows]
    expect_stop("sham gate when sham differs from the --qc-only version", lambda: sham_gate(rows_alt, analysed, quiet))
    sham_gate(rows, analysed, quiet); res.append("sham gate passes on verified images")
    # ---- full run through main() with the fake predictor
    for f in OUT.glob("*.csv"):
        if f.name != "sham_qc.csv": f.unlink()
    main([], predict_fns=fns)
    need = ["summary_C_S_D.csv", "summary_by_seed_sham.csv", "paired_contrasts_sham.csv", "paired_differences_per_image_seed_sham.csv",
            "association_inpainting_fraction.csv", "association_tertiles.csv", "per_image_association.csv", "per_image_C_S_D.csv",
            "sham_qc.csv", "reproduction_check_CD.txt", "reproduction_mismatches_CD.csv", "SUMMARY_sham.txt", "METHODS_NOTE.txt",
            "examples_C_S_D.jpg", "sham_qc_sheet_01.jpg", "run_log.txt"]
    check(f"all {len(need)} outputs written", not [f for f in need if not (OUT / f).exists()])
    fq = list(csv.DictReader(open(OUT / "sham_qc.csv")))
    check("sham PNG checksums from --qc-only kept and still match the files",
          all(x["sha1_png_file"] == sha1_file(OUT / "sham" / f"{s8.stem_of(x['image'])}.png") for x in fq))
    summ = list(csv.DictReader(open(OUT / "summary_C_S_D.csv")))
    check("paired n = 7 in C, S and D", all(int(s["n_images"]) == 7 for s in summ if s["group"] == "all"))
    check("C and D reproduced step8", "STATUS: REPRODUCED" in (OUT / "reproduction_check_CD.txt").read_text())
    check("step8 per-image file byte-identical after step9", (s8.OUT / "per_image_all_conditions.csv").read_bytes() == step8_csv)
    check("summary carries the sensitivity-analysis statement", STATEMENT in (OUT / "SUMMARY_sham.txt").read_text(encoding="utf-8"))
    ct = list(csv.DictReader(open(OUT / "paired_contrasts_sham.csv")))
    check("Holm applied within each metric (3 contrasts, group all)",
          all(sum(1 for c in ct if c["metric"] == m and c["group"] == "all" and c["p_holm_within_metric"] != "") == 3 for m in CMP_METRICS))
    # ---- reproduction gate rejections (step8 file altered in a copy, restored afterwards)
    per_now = list(csv.DictReader(open(OUT / "per_image_C_S_D.csv")))
    per_typed = [dict(r, caliper_valid=r["caliper_valid"] == "True", detected=r["detected"] == "True", centre_hit=r["centre_hit"] == "True",
                      gross_failure=r["gross_failure"] == "True") for r in per_now]
    orig = list(csv.DictReader(open(s8.OUT / "per_image_all_conditions.csv")))
    def with_step8(mod, name):
        rows_ = mod([dict(x) for x in orig])
        with open(s8.OUT / "per_image_all_conditions.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(orig[0])); w.writeheader(); w.writerows(rows_)
        expect_stop(name, lambda: reproduce_CD(per_typed, recs, quiet))
    iD = next(i for i, x in enumerate(orig) if x["condition"] == "D" and x["caliper_valid"] == "True")
    with_step8(lambda r_: [dict(x, box_iou=str(float(x["box_iou"]) + 0.01)) if i == iD else x for i, x in enumerate(r_)], "REPRO: D box IoU differs by 0.01")
    with_step8(lambda r_: [dict(x, centre_hit="False" if x["centre_hit"] == "True" else "True") if i == iD else x for i, x in enumerate(r_)], "REPRO: boolean mismatch")
    with_step8(lambda r_: [x for i, x in enumerate(r_) if i != iD], "REPRO: missing step8 record")
    with_step8(lambda r_: r_ + [r_[iD]], "REPRO: duplicated step8 record")
    (s8.OUT / "per_image_all_conditions.csv").write_bytes(step8_csv)
    check("REPRO: passes again on the restored file", reproduce_CD(per_typed, recs, quiet) == "REPRODUCED")
    for n in res: print("[selftest] ok  ", n)
    print(f"[selftest] {len(res)} checks | outputs in {OUT}\nSELFTEST PASSED")
    return OUT

if __name__ == "__main__":
    main()
