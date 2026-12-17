"""
Step 12 - Patient-level leakage, split integrity and near-duplicate audit (Reviewer 1 comment 5; Reviewer 2 rec. 2).
Analysis only: no model is run or retrained, no split is modified, no published result is overwritten.

What the split code actually did (01_prepare_datasets.ipynb + step3_unified_split_train_eval.py):
  * all 1,131 BUSI/BLUID/BrEaST-USG lesion images were pooled and split ONCE with
    sklearn.train_test_split(test_size=0.30, random_state=42) and again 50/50 (random_state=42) -> combined
    train/val/test (791/170/170), WITHOUT the stratify argument (no class or dataset stratification);
  * step3 copied each dataset's images (prefix busi_/buiid_/breast_) from each combined subset into
    yolo_data/unified/<dataset>/<subset>: the single-source splits are sub-samples of the one combined split;
  * the earlier leakage check (step1) compared file names only.

Audit
  0. Published per-image results: per-image files are discovered per model x seed folder (exactly one each), checked
     for distinct content across seeds, required columns, every model x seed x training source x test set combination
     exactly once, image sets equal to the test sets, and provenance against the independent Step 11 re-inference
     with seed-specific weights (each file must match its own seed and not another seed). A file whose name carries a
     different seed tag than its folder (U-Net: unet_per_image_seed0.csv in every eval_unet_seed<s> folder) is accepted
     only when that provenance check passes. Any failure stops the audit.
  1. Split integrity (hashes, unified subsets byte-identical to the combined subsets, counts and classes = Table 4).
  2. Class distribution per subset (stratification was not used; empirical proportions and chi-square).
  3. Patient identity: documented assumptions are kept apart from identifiers verified against clinical metadata.
  4. Duplicates across all images and subsets, including BUS_UC and cross-dataset pairs: exact (file / pixel SHA-256),
     pHash, dHash, SSIM and ORB+RANSAC. Evidence status:
       confirmed_auto            identical file or identical decoded pixels (automatic)
       candidate_pending_review  near_identical (SSIM >= 0.95 and pHash <= 6), geometric (>= 50 RANSAC inliers,
                                 ratio >= 0.40) or a validated literature pair (BUSI): HIGH-CONFIDENCE CANDIDATES,
                                 NOT confirmed until visually verified
       weak_review_only          pHash <= 10 or SSIM >= 0.80 only: listed, never excluded
       confirmed_reviewed / rejected_reviewed   reviewer decisions (duplicate_review_decisions.csv) override the
                                 automatic status, exact matches included; every run is appended to an audit trail.
     Every high-priority pair (a test image vs a training/validation image, non-weak evidence) is drawn on the review
     sheets without a cap; lower-priority pairs are capped and the number not drawn is reported.
  5. Leakage: for every test image and every training source (BUSI-only, BLUID-only, BrEaST-USG-only, multi-source)
     DIRECT leakage = overlap with that model's own training split; validation overlap (checkpoint selection) and
     study-level overlap (any training or validation image) are reported separately.
  6. Sensitivity of the published per-image Dice/IoU (YOLOv8m-seg and U-Net, 3 seeds), originals kept as S0:
       M1 / M2  per model: exclude test images with confirmed / confirmed+candidate DIRECT leakage into that model
       C1 / C2  conservative, same images for every model: exclude test images with confirmed / confirmed+candidate
                overlap with ANY training or validation image (key findings are recomputed on S0, C1, C2)
     95% CIs: percentile bootstrap over test images of seed-averaged values, CONDITIONAL on the three trained seeds and
     the fixed original split (training and split variability not included). Patient-clustered only where patient
     identifiers were verified; otherwise image-level and labelled as such.
  7. Imbalance of the combined training subset.
  8. Separate assessments per test set: split integrity, leakage evidence, patient independence, performance
     sensitivity (informative only). Overall: FAIL if integrity fails, direct leakage is confirmed or verified patient
     IDs cross subsets - regardless of how small the Dice change is; PASS only if every dimension passes; else
     CONDITIONAL PASS with reasons. Thresholds are pre-specified and not tuned.

Usage (code folder, environment torch_oct):
    python step12_split_leakage_audit.py --selftest
    python step12_split_leakage_audit.py --check
    python step12_split_leakage_audit.py --audit
"""
import os, re, csv, time, argparse, hashlib, itertools, shutil
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, cv2
from pathlib import Path

ROOT  = Path(r"D:/PhD/sable maam proposal 2025/Paper 2 Yolo8")
COMB  = ROOT / "yolo_data/segmentation/combined"
U     = ROOT / "yolo_data/unified"
BUSUC = ROOT / "eval_BUS_UC/yolo_ds"
OUT   = ROOT / "eval_R1_5_R2_2"
REVIEW_FILE, TRAIL_FILE = "duplicate_review_decisions.csv", "duplicate_review_audit_trail.csv"
DS     = ("busi", "buiid", "breast")
TRAINS = DS + ("combined",)
TESTS  = DS + ("bus_uc",)
SEEDS  = (0, 1, 2)
NAMES  = {"busi": "BUSI", "buiid": "BLUID", "breast": "BrEaST-USG", "bus_uc": "BUS_UC", "combined": "Combined"}
SPLITS = ("train", "val", "test")
EXPECTED = {("combined", "train"): 791, ("combined", "val"): 170, ("combined", "test"): 170,
            ("busi", "train"): 444, ("busi", "val"): 103, ("busi", "test"): 100,
            ("buiid", "train"): 162, ("buiid", "val"): 37, ("buiid", "test"): 33,
            ("breast", "train"): 185, ("breast", "val"): 30, ("breast", "test"): 37, ("bus_uc", "test"): 810}
EXPECTED_CLS = {("busi", "train"): (295, 149), ("busi", "val"): (76, 27), ("busi", "test"): (66, 34),        # Table 4 (benign, malignant)
                ("buiid", "train"): (78, 84), ("buiid", "val"): (12, 25), ("buiid", "test"): (19, 14),
                ("breast", "train"): (108, 77), ("breast", "val"): (19, 11), ("breast", "test"): (27, 10)}
# published per-image results: one file per model x seed folder; seed is taken from the folder and must be proven
MODELS = {"YOLOv8m-seg": dict(dir="eval_full_seed{s}", pattern="per_image*.csv", baseline="baseline_yolo_per_image.csv"),
          "U-Net":       dict(dir="eval_unet_seed{s}", pattern="unet_per_image_seed*.csv", baseline="baseline_unet_per_image.csv")}
BASELINE_DIR = "eval_R2_3_R2_5"            # Step 11 re-inference with seed-specific weights (has a seed column)
REQ_COLS = {"train", "test", "image", "detected", "iou", "dice"}
TOL = 1e-6
# optional clinical metadata for BrEaST-USG (csv or xlsx); None = not available
BREAST_META = None      # e.g. ROOT / "BrEaST-Lesions_USG-images_and_masks/BrEaST-Lesions-USG clinical data.xlsx"
PATIENT_DOC = {
    "busi":   "Al-Dhabyani et al., Data in Brief 2020: 780 images from 600 women (several images per woman); no patient "
              "identifiers released",
    "buiid":  "Ardakani et al., Comput Biol Med 2023 (QAMEBI): 232 images; number of patients and identifiers not released",
    "breast": "Pawlowska et al., Sci Data 2024: 256 scans from 256 patients; Case_ID 1-256, file caseNNN.png",
    "bus_uc": "BUS_UC (Mendeley Data): no patient identifiers released; external institution",
}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
TH = dict(ssim_near=0.95, phash_near=6, orb_inliers=50, orb_ratio=0.40, phash_weak=10, ssim_weak=0.80,
          phash_cand=20, dhash_cand=20, knn=8)
N_BOOT, SEED = 2000, 0
REVIEW_CAP_LOW = 400               # cap for LOWER-priority pairs only; high-priority pairs are never capped
CI_CONDITIONING = ("95% percentile bootstrap over test images of seed-averaged values; conditional on the three trained "
                   "seeds and the fixed original split (training and split variability not included)")

# Pawlowska et al. 2023 (Data in Brief, letter on BUSI), Table B1: duplicate pairs, continuous index
# 1-437 benign, 438-647 malignant, 648-780 normal (normal images are not used in this study).
LIT_PAIRS = """1-318 2-319 3-320 4-321 5-322 6-323 7-324 8-325 9-326 10-327 11-328 12-329 13-330 14-331 15-332 16-151 17-425
18-152 19-150 21-154 25-153 30-128 33-130 35-177 37-127 38-132 42-131 42-488 44-129 50-136 51-133 52-134 58-135 60-138 61-94
62-140 64-141 65-99 65-139 65-157 81-197 85-164 85-489 86-163 94-108 96-155 99-139 99-157 105-156 108-114 110-158 114-116
116-119 119-122 125-126 131-488 139-157 164-489 199-248 200-274 200-290 201-302 202-301 203-273 203-289 204-249 204-282 205-262
206-303 207-256 208-291 209-275 209-297 210-298 211-254 213-253 214-260 214-281 215-270 216-265 217-268 218-296 219-272 220-271
221-246 222-267 223-257 224-304 225-292 225-293 226-263 226-278 227-250 228-306 229-259 229-280 230-252 231-295 232-276 232-287
233-299 234-261 235-294 236-247 237-264 238-300 239-258 240-255 240-277 241-266 241-279 242-288 244-251 245-305 249-282 255-277
259-280 260-281 263-278 266-279 269-648 273-289 274-290 275-297 276-287 284-285 292-293 307-419 308-424 309-422 310-423 312-421
316-426 333-514 333-515 395-411 396-413 399-530 400-412 404-415 406-531 433-582 437-681 441-442 441-444 441-445 441-446 442-444
442-445 442-446 443-444 443-445 443-446 444-445 444-446 445-446 447-549 448-550 449-547 450-546 451-551 451-560 452-548 454-525
455-553 464-465 471-529 476-479 502-503 514-515 517-518 522-523 532-533 532-534 533-534 535-536 543-544 551-560 555-556 565-566"""

def lit_name(i):
    i = int(i)
    if i <= 437: return f"busi_benign ({i}).png"
    if i <= 647: return f"busi_malignant ({i - 437}).png"
    return None                                                     # normal images are not part of this study

def literature_pairs():
    out = []
    for tok in LIT_PAIRS.split():
        a, b = tok.split("-"); na, nb = lit_name(a), lit_name(b)
        if na and nb: out.append((na, nb))
    return out

# ------------------------------------------------------------------------------------------- helpers
def write_csv(path, rows):
    rows = rows or [dict(note="no rows")]
    keys = list(rows[0]); [keys.append(k) for r in rows for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

def append_csv(path, rows, keys):
    new = not Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new: w.writeheader()
        w.writerows(rows)

def read_gray(p):
    a = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
    if a is None: raise SystemExit(f"cannot read image {p}")
    return a

def sha256_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha256_pixels(g): return hashlib.sha256(np.ascontiguousarray(g).tobytes() + str(g.shape).encode()).hexdigest()
def as_bool(x): return str(x).strip().lower() in ("true", "1", "1.0")
def ds_of(name): return name.split("_", 1)[0] if name.split("_", 1)[0] in DS else "bus_uc"

def phash(g):
    s = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(s)[:8, :8].flatten()
    return np.packbits(d > np.median(d[1:]))                       # 8 bytes

def dhash(g):
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return np.packbits((s[:, 1:] > s[:, :-1]).flatten())

POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)
def hamming_matrix(H):
    n = len(H); D = np.zeros((n, n), np.uint8)
    for i in range(0, n, 256):
        D[i:i + 256] = POP[np.bitwise_xor(H[i:i + 256, None, :], H[None, :, :])].sum(2)
    return D

def ssim(a, b, size=256):
    a = cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64)
    b = cv2.resize(b, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b); va, vb, cov = g(a * a) - ma ** 2, g(b * b) - mb ** 2, g(a * b) - ma * mb
    return float((((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))).mean())

_ORB = None
def orb_features(g):
    global _ORB
    if _ORB is None: _ORB = cv2.ORB_create(nfeatures=1500)
    s = 512 / max(g.shape); g2 = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
    return _ORB.detectAndCompute(g2, None)

def orb_match(fa, fb):
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < 10 or len(kb) < 10: return 0, 0.0
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 10: return 0, 0.0
    pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
    Hm, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 5.0)
    if Hm is None or inl is None: return 0, 0.0
    n = int(inl.sum()); return n, n / len(m)

LIT_VALID = {}
def tier(r):
    """Automatic evidence tier (thresholds pre-specified in TH)."""
    if r["exact_file"] or r["exact_pixels"]: return "exact"
    if r["ssim"] >= TH["ssim_near"] and r["phash_dist"] <= TH["phash_near"]: return "near_identical"
    if r["orb_inliers"] >= TH["orb_inliers"] and r["orb_inlier_ratio"] >= TH["orb_ratio"]: return "geometric"
    if r["literature_pair"] and LIT_VALID.get("valid"): return "literature"
    if r["phash_dist"] <= TH["phash_weak"] or r["ssim"] >= TH["ssim_weak"]: return "weak"
    return "none"

HIGH_TIERS = {"exact", "near_identical", "geometric", "literature"}
CONF = {"confirmed_auto", "confirmed_reviewed"}
CAND = {"candidate_pending_review"}
def status_of(p):
    d = p.get("reviewer_decision", "")
    if d in ("duplicate", "same_lesion_different_view"): return "confirmed_reviewed"
    if d == "not_duplicate": return "rejected_reviewed"
    if p["tier"] == "exact": return "confirmed_auto"
    if p["tier"] in HIGH_TIERS: return "candidate_pending_review"            # 'unsure' keeps it pending
    if p["tier"] == "weak": return "weak_review_only"
    return "none"

def boot(vals, groups=None, n=N_BOOT, seed=SEED):
    v = np.asarray(vals, float); g = np.arange(len(v)) if groups is None else np.asarray(groups)
    ok = np.isfinite(v); v, g = v[ok], g[ok]
    if len(v) == 0: return float("nan"), float("nan")
    _, gi = np.unique(g, return_inverse=True); G = gi.max() + 1                     # cluster bootstrap (clusters = singletons if no groups)
    gsum, gcnt = np.bincount(gi, v, G), np.bincount(gi, None, G)
    rng = np.random.default_rng(seed); m = np.empty(n)
    for s in range(0, n, 500):
        ix = rng.integers(0, G, (min(500, n - s), G)); m[s:s + len(ix)] = gsum[ix].sum(1) / gcnt[ix].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def wil(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    return float(wilcoxon(d).pvalue) if len(d) and (d != 0).any() else float("nan")

def components(nodes, edges):
    parent = {n: n for n in nodes}
    def f(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in edges:
        if a in parent and b in parent: parent[f(a)] = f(b)
    return {n: f(n) for n in nodes}

# ------------------------------------------------------------------------------------------- 0: published per-image results
def expected_test_images():
    out = {t: set() for t in TESTS}
    for p in (COMB / "test" / "images").iterdir():
        if p.suffix.lower() in IMG_EXTS and ds_of(p.name) in DS: out[ds_of(p.name)].add(p.name)
    out["bus_uc"] = {p.name for p in (BUSUC / "images").iterdir() if p.suffix.lower() in IMG_EXTS}
    return out

def discover_results(root):
    inv, problems = [], []
    for model, cfg in MODELS.items():
        for s in SEEDS:
            d = root / cfg["dir"].format(s=s)
            c = sorted(d.glob(cfg["pattern"])) if d.exists() else []
            if len(c) != 1:
                problems.append(f"{model} seed {s}: expected exactly one '{cfg['pattern']}' in {d}, found {[p.name for p in c]}"); continue
            f = c[0]; m = re.search(r"seed(\d+)", f.name); tag = int(m.group(1)) if m else None
            inv.append(dict(model=model, seed=s, folder=d.name, file=f.name, path=str(f), sha256=sha256_file(f),
                            filename_seed_tag="" if tag is None else tag, tag_matches_folder=tag is None or tag == s))
    return inv, problems

def validate_results(inv, problems, expected, root, out_dir, log):
    """Returns (dataframe of all per-image results with model and seed, ok)."""
    import pandas as pd
    checks = []
    def add(name, ok, detail, res=None): checks.append(dict(check=name, result=res or ("PASS" if ok else "FAIL"), detail=str(detail)[:600]))
    add("exactly one per-image file per model x seed", not problems and len(inv) == len(MODELS) * len(SEEDS), problems or f"{len(inv)} files")
    frames, need = [], {(t, e) for t in TRAINS for e in TESTS}
    for model, cfg in MODELS.items():
        mi = [r for r in inv if r["model"] == model]
        add(f"{model}: per-seed files have distinct content (no file reused for another seed)",
            len({r["sha256"] for r in mi}) == len(mi), {r["seed"]: r["sha256"][:12] for r in mi})
        data = {}
        for r in mi:
            d = pd.read_csv(r["path"]); miss = REQ_COLS - set(d.columns)
            add(f"{model} seed {r['seed']}: required columns", not miss, sorted(miss) or "ok")
            if miss: continue
            d = d.assign(model=model, seed=r["seed"]); data[r["seed"]] = d
            dup = int(d.duplicated(["train", "test", "image"]).sum())
            add(f"{model} seed {r['seed']}: each (training source, test set, image) exactly once", dup == 0, f"{dup} duplicated rows")
            combos = set(map(tuple, d[["train", "test"]].drop_duplicates().values.tolist()))
            add(f"{model} seed {r['seed']}: all {len(need)} training source x test set combinations present, none extra",
                combos == need, {"missing": sorted(need - combos), "extra": sorted(combos - need)})
            bad = {}
            for (t, e), g in d.groupby(["train", "test"]):
                got = set(g.image); exp = expected.get(e, set())
                if got != exp: bad[f"{t}->{e}"] = f"missing {len(exp - got)}, extra {len(got - exp)}"
            add(f"{model} seed {r['seed']}: image set of every combination equals its test set", not bad, bad or "ok")
        base = root / BASELINE_DIR / cfg["baseline"]
        mism = [r for r in mi if not r["tag_matches_folder"]]
        if base.exists() and data:
            b = pd.read_csv(base); b["detected"] = b["detected"].map(as_bool); n_cmp = n_bad = n_miss = 0; cross = {}
            for s, d in data.items():
                for s2 in SEEDS:
                    m = d.merge(b[b.seed == s2], on=["train", "test", "image"], how="left", suffixes=("", "_ref"))
                    absent = int(m.dice_ref.isna().sum()); m = m[m.dice_ref.notna()]
                    wrong = int(((m.dice - m.dice_ref).abs() > TOL).sum() + (m.detected.map(as_bool) != m.detected_ref).sum())
                    if s2 == s: n_cmp += len(m); n_bad += wrong; n_miss += absent
                    else: cross[f"{s}vs{s2}"] = wrong
            add(f"{model}: each seed file equals the independent re-inference with its own seed's weights ({BASELINE_DIR}/{base.name})",
                n_bad == 0 and n_miss == 0, f"{n_cmp} records compared, {n_bad} mismatches, {n_miss} records absent from re-inference")
            add(f"{model}: each seed file differs from the re-inference of every other seed (seed identity discriminable)",
                all(v > 0 for v in cross.values()), f"mismatching records vs other seeds: {cross}")
        else:
            add(f"{model}: provenance record {BASELINE_DIR}/{cfg['baseline']}", not mism,
                "not available" + (f"; filename seed tag differs from folder for seeds {[r['seed'] for r in mism]} -> seed provenance cannot be "
                                   f"established" if mism else "; not required (filename tags agree with folders)"))
        for r in mism:
            add(f"{model} seed {r['seed']}: filename seed tag", True, f"{r['folder']}/{r['file']} carries 'seed{r['filename_seed_tag']}'; seed "
                f"{r['seed']} is taken from the folder and accepted only through the provenance checks above", res="NOTE")
        frames += list(data.values())
    ok = all(c["result"] != "FAIL" for c in checks)
    write_csv(out_dir / "per_image_inventory.csv", [{k: v for k, v in r.items() if k != "path"} for r in inv] or [dict(note="none found")])
    write_csv(out_dir / "per_image_validation.csv", checks)
    for c in checks: log(f"  {c['result']:4s} {c['check']} ({c['detail'][:160]})")
    return (pd.concat(frames, ignore_index=True) if frames else None), ok

# ------------------------------------------------------------------------------------------- 1-3: manifest, integrity, patients
def build_manifest(log):
    rows = []
    for sp in SPLITS:
        idir, ldir = COMB / sp / "images", COMB / sp / "labels"
        for p in sorted(x for x in idir.iterdir() if x.suffix.lower() in IMG_EXTS):
            lbl = ldir / (p.stem + ".txt")
            cls = int(lbl.read_text().split()[0]) if lbl.exists() and lbl.read_text().strip() else -1
            rows.append(dict(image=p.name, dataset=p.name.split("_", 1)[0], split=sp, cls=cls, path=str(p), label_found=lbl.exists()))
    for p in sorted(x for x in (BUSUC / "images").iterdir() if x.suffix.lower() in IMG_EXTS):
        lbl = BUSUC / "labels" / (p.stem + ".txt")
        cls = int(lbl.read_text().split()[0]) if lbl.exists() and lbl.read_text().strip() else -1
        rows.append(dict(image=p.name, dataset="bus_uc", split="test", cls=cls, path=str(p), label_found=lbl.exists()))
    feats = {}
    for r in rows:
        g = read_gray(r["path"]); H, W = g.shape
        r.update(H=H, W=W, sha256_file=sha256_file(r["path"]), sha256_pixels=sha256_pixels(g))
        s = 512 / max(H, W); gs = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
        feats[r["image"]] = dict(g=gs, ph=phash(g), dh=dhash(g))      # hashes on full image; SSIM/ORB/review on <=512 px copy
    log(f"manifest: {len(rows)} images ({sum(r['dataset'] != 'bus_uc' for r in rows)} public, {sum(r['dataset'] == 'bus_uc' for r in rows)} BUS_UC)")
    return rows, feats

def integrity(rows, log):
    checks = []
    def add(scope, name, ok, detail): checks.append(dict(scope=scope, check=name, result="PASS" if ok else "FAIL", detail=str(detail)[:300]))
    names = [r["image"] for r in rows if r["dataset"] != "bus_uc"]
    dup = sorted({n for n in names if names.count(n) > 1})
    add("public", "no image name in two combined subsets", not dup, dup[:5])
    comb = {r["image"]: r for r in rows if r["dataset"] != "bus_uc"}
    for sp in SPLITS:
        n = sum(1 for r in rows if r["dataset"] != "bus_uc" and r["split"] == sp)
        add("public", f"combined {sp} count = {EXPECTED[('combined', sp)]}", n == EXPECTED[("combined", sp)], n)
    for ds in DS:
        for sp in SPLITS:
            d = U / ds / sp / "images"
            files = sorted(x for x in d.iterdir() if x.suffix.lower() in IMG_EXTS) if d.exists() else []
            n_ok = sum(1 for p in files if p.name in comb and comb[p.name]["split"] == sp and sha256_file(p) == comb[p.name]["sha256_file"])
            exp_c = sum(1 for r in rows if r["dataset"] == ds and r["split"] == sp)
            add(ds, f"unified {NAMES[ds]} {sp}: byte-identical subset of combined {sp}, count {EXPECTED[(ds, sp)]}",
                len(files) == n_ok == exp_c == EXPECTED[(ds, sp)], f"files {len(files)}, identical & same subset {n_ok}, in combined {exp_c}")
    if EXPECTED_CLS:
        for k, v in EXPECTED_CLS.items():
            got = (sum(1 for r in rows if (r["dataset"], r["split"]) == k and r["cls"] == 0), sum(1 for r in rows if (r["dataset"], r["split"]) == k and r["cls"] == 1))
            add(k[0], f"{NAMES[k[0]]} {k[1]} classes (label 0 benign, 1 malignant) = Table 4 {v}", got == v, got)
    nu = sum(1 for r in rows if r["dataset"] == "bus_uc")
    add("bus_uc", f"BUS_UC count = {EXPECTED[('bus_uc', 'test')]}", nu == EXPECTED[("bus_uc", "test")], nu)
    for scope in ("public", "bus_uc"):
        miss = [r["image"] for r in rows if not r["label_found"] and (r["dataset"] == "bus_uc") == (scope == "bus_uc")]
        add(scope, f"every {'BUS_UC' if scope == 'bus_uc' else 'public'} image has a label file", not miss, miss[:5])
    write_csv(OUT / "split_integrity_checks.csv", checks)
    for c in checks: log(f"  {c['result']:4s} {c['check']} ({c['detail']})")
    def grade(t):
        rel = [c for c in checks if c["scope"] == t or (c["scope"] == "public" and t in DS)]
        return "PASS" if all(c["result"] == "PASS" for c in rel) else "FAIL"
    return {t: grade(t) for t in TESTS}

def class_distribution(rows, log):
    from scipy.stats import chi2_contingency
    out = []
    for ds in DS + ("combined",):
        sub = [r for r in rows if r["dataset"] != "bus_uc" and (ds == "combined" or r["dataset"] == ds)]
        tab = np.array([[sum(1 for r in sub if r["split"] == sp and r["cls"] == c) for c in (0, 1)] for sp in SPLITS])
        p = chi2_contingency(tab)[1] if (tab.sum(0) > 0).all() else float("nan")
        tot = tab.sum(0)
        for i, sp in enumerate(SPLITS):
            out.append(dict(dataset=NAMES[ds], split=sp, benign=int(tab[i, 0]), malignant=int(tab[i, 1]), total=int(tab[i].sum()),
                            malignant_pct=round(100 * tab[i, 1] / max(tab[i].sum(), 1), 1),
                            malignant_pct_whole_dataset=round(100 * tot[1] / tot.sum(), 1), chi2_p_class_by_split=round(p, 4)))
        if ds == "combined":
            dtab = np.array([[sum(1 for r in sub if r["split"] == sp and r["dataset"] == d) for d in DS] for sp in SPLITS])
            pd_ = chi2_contingency(dtab)[1]
            for i, sp in enumerate(SPLITS):
                out.append(dict(dataset="Combined (dataset composition)", split=sp, **{NAMES[d]: int(dtab[i, j]) for j, d in enumerate(DS)},
                                total=int(dtab[i].sum()), chi2_p_dataset_by_split=round(pd_, 4)))
    write_csv(OUT / "class_distribution_by_split.csv", out)
    log("  stratification: not used in the split code (no stratify argument); empirical proportions in class_distribution_by_split.csv")
    return out

def load_breast_metadata():
    """Returns (case->patient dict or None, case set or None, note)."""
    import pandas as pd
    if not BREAST_META: return None, None, "no clinical metadata file configured"
    f = Path(BREAST_META)
    if not f.exists(): return None, None, f"configured metadata file not found: {f}"
    try: m = pd.read_excel(f) if f.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(f)
    except Exception as e: return None, None, f"metadata file unreadable ({e})"
    ccol = next((c for c in m.columns if re.search(r"case", str(c), re.I)), None) or next((c for c in m.columns if re.search(r"image.?file", str(c), re.I)), None)
    pcol = next((c for c in m.columns if re.search(r"patient|subject", str(c), re.I) and not re.search(r"age", str(c), re.I)), None)
    if ccol is None: return None, None, f"no case/image column in {f.name}"
    num = lambda v: int(re.sub(r"\D", "", str(v))) if re.sub(r"\D", "", str(v)) else None
    cases = {num(v) for v in m[ccol] if num(v) is not None}
    if pcol is None: return None, cases, f"{f.name}: case column '{ccol}', no patient-identifier column"
    return {num(c): str(p) for c, p in zip(m[ccol], m[pcol]) if num(c) is not None}, cases, f"{f.name}: case '{ccol}', patient '{pcol}'"

def patient_status(rows, log):
    """Returns (status rows, image->patient map for VERIFIED identifiers only)."""
    out, pmap = [], {}
    for t in TESTS:
        imgs = [r for r in rows if r["dataset"] == t]
        if t == "breast":
            num = {r["image"]: int(re.sub(r"\D", "", r["image"].split(".")[0]) or -1) for r in imgs}
            conv = all(re.fullmatch(r"breast_case\d+\.\w+", r["image"]) for r in imgs) and len(set(num.values())) == len(num)
            c2p, cases, note = load_breast_metadata()
            if c2p is not None:
                missing = [i for i, c in num.items() if c not in c2p]
                spl = {}
                for r in imgs:
                    if r["image"] in num and num[r["image"]] in c2p: spl.setdefault(c2p[num[r["image"]]], set()).add(r["split"])
                crossing = {p: s for p, s in spl.items() if len(s) > 1}
                pmap.update({i: c2p[c] for i, c in num.items() if c in c2p})
                if missing: grade, st = "FAIL", f"{len(missing)} images have no case in the clinical metadata"
                elif crossing: grade, st = "FAIL", f"verified patient identifiers: {len(crossing)} patients appear in more than one subset"
                else: grade, st = "PASS", f"verified against clinical metadata: {len(spl)} patients, none in more than one subset"
            elif cases is not None:
                missing = [i for i, c in num.items() if c not in cases]
                grade = "FAIL" if missing else "CONDITIONAL PASS"
                st = (f"{len(missing)} images missing from metadata" if missing else
                      "case IDs matched to clinical metadata; one patient per case rests on the data descriptor (no patient-ID column)")
            else:
                grade = "CONDITIONAL PASS" if conv else "FAIL"
                st = ("documented one-image-per-patient (data descriptor); NOT verified against clinical metadata" if conv else
                      "file-name convention caseNNN not met")
            out.append(dict(dataset=NAMES[t], patient_identifiers="verified" if c2p is not None else "documented only",
                            patient_independence=grade, status=st, documentation=PATIENT_DOC[t],
                            evidence=f"caseNNN convention met and unique: {conv}; metadata: {note}"))
        else:
            out.append(dict(dataset=NAMES[t], patient_identifiers="unavailable", patient_independence="NOT VERIFIABLE",
                            status="no patient identifiers released; patient overlap between subsets cannot be excluded or confirmed",
                            documentation=PATIENT_DOC[t], evidence=""))
    write_csv(OUT / "patient_identifier_status.csv", out)
    for o in out: log(f"  {o['dataset']}: {o['patient_independence']} - {o['status']}")
    return out, pmap

def ci_label(t, pmap):
    if any(ds_of(i) == t for i in pmap): return "patient-clustered bootstrap (patient identifiers verified against clinical metadata)"
    if t == "breast": return ("image-level bootstrap; equals patient-level only under the documented one-image-per-patient assumption "
                              "(not verified against clinical metadata)")
    return "image-level bootstrap (patient identifiers unavailable; NOT patient-level)"

# ------------------------------------------------------------------------------------------- 4: duplicates
def find_pairs(rows, feats, log):
    names = [r["image"] for r in rows]; info = {r["image"]: r for r in rows}; n = len(names)
    PH = np.stack([feats[x]["ph"] for x in names]); DH = np.stack([feats[x]["dh"] for x in names])
    Dp, Dd = hamming_matrix(PH), hamming_matrix(DH)
    iu = np.triu_indices(n, 1)
    m = (Dp[iu] <= TH["phash_cand"]) | (Dd[iu] <= TH["dhash_cand"])
    cand = set(zip(iu[0][m].tolist(), iu[1][m].tolist()))
    np.fill_diagonal(Dp, 255)
    for i in range(n):
        for j in np.argsort(Dp[i])[:TH["knn"]]: cand.add((min(i, int(j)), max(i, int(j))))
    np.fill_diagonal(Dp, 0)
    sh_f, sh_p = {}, {}
    for i, x in enumerate(names):
        sh_f.setdefault(info[x]["sha256_file"], []).append(i); sh_p.setdefault(info[x]["sha256_pixels"], []).append(i)
    for groups in (sh_f, sh_p):
        for g in groups.values():
            for a, b in itertools.combinations(sorted(g), 2): cand.add((a, b))
    lit = literature_pairs(); idx = {x: i for i, x in enumerate(names)}; lit_set = set()
    for a, b in lit:
        if a in idx and b in idx: i, j = sorted((idx[a], idx[b])); cand.add((i, j)); lit_set.add((i, j))
    log(f"  candidate pairs: {len(cand)} (of {n * (n - 1) // 2}); literature pairs present in data: {len(lit_set)} of {len(lit)}")
    orb = {}
    def of(i):
        if i not in orb: orb[i] = orb_features(feats[names[i]]["g"])
        return orb[i]
    trainval = lambda r: r["dataset"] != "bus_uc" and r["split"] in ("train", "val")
    out = []
    for k, (i, j) in enumerate(sorted(cand)):
        a, b = info[names[i]], info[names[j]]
        r = dict(pair_id=f"P{k:06d}", image_1=a["image"], dataset_1=NAMES[a["dataset"]], split_1=a["split"], class_1=a["cls"],
                 image_2=b["image"], dataset_2=NAMES[b["dataset"]], split_2=b["split"], class_2=b["cls"],
                 exact_file=a["sha256_file"] == b["sha256_file"], exact_pixels=a["sha256_pixels"] == b["sha256_pixels"],
                 phash_dist=int(Dp[i, j]), dhash_dist=int(Dd[i, j]), ssim=round(ssim(feats[names[i]]["g"], feats[names[j]]["g"]), 4),
                 literature_pair=(i, j) in lit_set)
        r["orb_inliers"], ratio = orb_match(of(i), of(j)); r["orb_inlier_ratio"] = round(ratio, 3)
        r["subset_relation"] = "-".join(sorted((a["split"], b["split"]))) if "bus_uc" not in (a["dataset"], b["dataset"]) else \
            ("BUS_UC-" + (b["split"] if a["dataset"] == "bus_uc" else a["split"]) if a["dataset"] != b["dataset"] else "BUS_UC-BUS_UC")
        r["cross_dataset"] = a["dataset"] != b["dataset"]
        r["test_vs_trainval"] = (a["split"] == "test" and trainval(b)) or (b["split"] == "test" and trainval(a))
        r["patient_id_1"] = "unavailable"; r["patient_id_2"] = "unavailable"
        out.append(r)
    return out, names, Dp

def calibrate(pairs, names, Dp, feats, log):
    """Validate the literature index->file mapping and compare metric distributions with random pairs."""
    lit = [p for p in pairs if p["literature_pair"]]
    rng = np.random.default_rng(SEED); rnd = []
    busi = [i for i, x in enumerate(names) if x.startswith("busi_")]
    for _ in range(5000 if len(busi) > 1 else 0):
        i, j = rng.choice(busi, 2, replace=False)
        rnd.append(dict(phash_dist=int(Dp[i, j]), ssim=ssim(feats[names[i]]["g"], feats[names[j]]["g"]), exact_file=False, exact_pixels=False,
                        orb_inliers=0, orb_inlier_ratio=0.0))
    def rate(ps, f): return 100 * np.mean([f(p) for p in ps]) if ps else float("nan")
    near = lambda p: p["exact_file"] or p["exact_pixels"] or (p["ssim"] >= TH["ssim_near"] and p["phash_dist"] <= TH["phash_near"])
    geo = lambda p: p["orb_inliers"] >= TH["orb_inliers"] and p["orb_inlier_ratio"] >= TH["orb_ratio"]
    weak = lambda p: p["phash_dist"] <= TH["phash_weak"] or p["ssim"] >= TH["ssim_weak"]
    med = lambda ps, k: float(np.median([p[k] for p in ps])) if ps else float("nan")
    rows = [dict(set="literature pairs (BUSI, mapped)", n=len(lit), pct_exact_or_near=rate(lit, near), pct_geometric=rate(lit, geo),
                 pct_weak_criteria=rate(lit, weak), median_ssim=med(lit, "ssim"), median_phash=med(lit, "phash_dist")),
            dict(set="random BUSI pairs", n=len(rnd), pct_exact_or_near=rate(rnd, near), pct_geometric=float("nan"),
                 pct_weak_criteria=rate(rnd, weak), median_ssim=med(rnd, "ssim"), median_phash=med(rnd, "phash_dist"))]
    strong = sum(1 for p in lit if near(p) or geo(p))
    LIT_VALID.clear(); LIT_VALID.update(valid=bool(lit) and strong / len(lit) >= 0.5, n=len(lit), supported=strong)
    rows.append(dict(set="mapping validation", n=len(lit), note=f"{strong} of {len(lit)} literature pairs meet near-identical or geometric "
                     f"criteria -> mapping {'VALIDATED (literature pairs become candidates pending review)' if LIT_VALID['valid'] else 'NOT validated (literature tier ignored)'}"))
    write_csv(OUT / "duplicate_calibration.csv", rows)
    log(f"  calibration: {rows[-1]['note']}; random BUSI pairs meeting weak criteria {rows[1]['pct_weak_criteria']:.2f}%")

def relevant(p): return p["tier"] != "none" and (p["split_1"] != p["split_2"] or p["cross_dataset"])
def priority(p): return "high" if p["test_vs_trainval"] and p["tier"] in HIGH_TIERS else "lower"

def apply_review(pairs, log):
    """Applies reviewer decisions (if any) and appends every relevant pair's automatic/final status to the audit trail."""
    f = OUT / REVIEW_FILE; ids = {p["pair_id"]: p for p in pairs}; fhash, dec = "", []
    if f.exists():
        fhash = sha256_file(f)
        first = open(f, encoding="utf-8-sig").readline(); delim = ";" if first.count(";") > first.count(",") else ","
        dec = [d for d in csv.DictReader(open(f, encoding="utf-8-sig"), delimiter=delim) if (d.get("decision") or "").strip()]
        allowed = {"duplicate", "same_lesion_different_view", "not_duplicate", "unsure"}
        bad = [d.get("pair_id") for d in dec if d.get("pair_id") not in ids or d["decision"].strip().lower() not in allowed]
        if bad: raise SystemExit(f"review file: unknown pair_id or invalid decision (allowed {sorted(allowed)}) for {bad[:5]}")
        for d in dec:
            p = ids[d["pair_id"]]; given = {(d.get("image_1") or "").strip(), (d.get("image_2") or "").strip()} - {""}
            if given and not given <= {p["image_1"], p["image_2"]}:
                raise SystemExit(f"review file: {d['pair_id']} names {sorted(given)} but the pair is {p['image_1']} / {p['image_2']}")
            p.update(reviewer_decision=d["decision"].strip().lower(), reviewer=(d.get("reviewer") or "").strip(),
                     review_date=(d.get("date") or "").strip(), reviewer_note=(d.get("note") or "").strip())
        log(f"  reviewer decisions applied: {len(dec)} (file SHA-256 {fhash[:12]})")
    else:
        log("  no reviewer decisions yet: exact matches confirmed automatically; perceptual matches remain candidates pending review")
    run = time.strftime("%Y-%m-%d %H:%M:%S"); trail = []
    for p in pairs:
        p.setdefault("reviewer_decision", ""); p.setdefault("reviewer", ""); p.setdefault("review_date", ""); p.setdefault("reviewer_note", "")
        auto = status_of(dict(p, reviewer_decision="")); p["auto_status"] = auto; p["status"] = status_of(p)
        if relevant(p) or p["reviewer_decision"]:
            trail.append(dict(run=run, review_file_sha256=fhash, pair_id=p["pair_id"], image_1=p["image_1"], image_2=p["image_2"],
                              subset_relation=p["subset_relation"], automatic_tier=p["tier"], automatic_status=auto,
                              reviewer_decision=p["reviewer_decision"], reviewer=p["reviewer"], review_date=p["review_date"],
                              note=p["reviewer_note"], final_status=p["status"], changed_from_automatic=p["status"] != auto,
                              override_of_exact_match=p["tier"] == "exact" and p["status"] == "rejected_reviewed"))
    append_csv(OUT / TRAIL_FILE, trail, list(trail[0]) if trail else ["run"])
    ov = [t for t in trail if t["override_of_exact_match"]]
    if ov: log(f"  WARNING: reviewer rejected {len(ov)} exact (identical file/pixel) matches - recorded in {TRAIL_FILE}")
    return bool(dec)

def review_sheets(pairs, feats, log, cap_low=None):
    cap_low = REVIEW_CAP_LOW if cap_low is None else cap_low
    d = OUT / "review_sheets"; d.mkdir(exist_ok=True)
    for old in d.glob("review_sheet_*.jpg"): old.unlink()
    order = {"exact": 0, "near_identical": 1, "geometric": 2, "literature": 3, "weak": 4}
    rel = [p for p in pairs if relevant(p)]
    high = sorted([p for p in rel if priority(p) == "high"], key=lambda p: (order[p["tier"]], -p["ssim"]))
    low_all = sorted([p for p in rel if priority(p) == "lower"], key=lambda p: (order[p["tier"]], -p["ssim"]))
    low = low_all[:cap_low]
    index = []
    for k, p in enumerate(high + low):
        sheet = f"review_sheet_{k // 8 + 1:03d}.jpg"
        index.append(dict(pair_id=p["pair_id"], priority=priority(p), tier=p["tier"], status=p["status"], sheet=sheet, displayed=True))
    index += [dict(pair_id=p["pair_id"], priority="lower", tier=p["tier"], status=p["status"], sheet="", displayed=False) for p in low_all[cap_low:]]
    sel = high + low
    for s in range(0, len(sel), 8):
        tiles = []
        for p in sel[s:s + 8]:
            ims = []
            for k in ("1", "2"):
                g = feats[p[f"image_{k}"]]["g"]; h = 220; w = int(g.shape[1] * h / g.shape[0])
                ims.append(cv2.cvtColor(cv2.resize(g, (min(w, 330), h)), cv2.COLOR_GRAY2BGR))
            ims = [cv2.copyMakeBorder(i, 0, 0, 0, 330 - i.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in ims]
            t = np.hstack([ims[0], np.full((220, 6, 3), 255, np.uint8), ims[1]])
            bar = np.full((40, t.shape[1], 3), 255, np.uint8)
            cv2.putText(bar, f"{p['pair_id']} [{priority(p)}] {p['tier']} | {p['dataset_1']}/{p['split_1']} vs {p['dataset_2']}/{p['split_2']} | "
                        f"SSIM {p['ssim']:.2f} pH {p['phash_dist']} ORB {p['orb_inliers']}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1)
            cv2.putText(bar, f"{p['image_1'][:40]}  |  {p['image_2'][:40]}", (5, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1)
            tiles.append(np.vstack([bar, t]))
        cv2.imwrite(str(d / f"review_sheet_{s // 8 + 1:03d}.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    write_csv(OUT / "review_sheet_index.csv", index)
    cov = dict(high_total=len(high), high_displayed=len(high), lower_total=len(low_all), lower_displayed=len(low),
               lower_not_displayed=len(low_all) - len(low), lower_cap=cap_low, sheets=(len(sel) + 7) // 8)
    write_csv(OUT / "duplicate_review_TEMPLATE.csv", [dict(pair_id=p["pair_id"], priority=priority(p), tier=p["tier"], automatic_status=p["auto_status"],
              image_1=p["image_1"], split_1=p["split_1"], image_2=p["image_2"], split_2=p["split_2"],
              sheet=next((i["sheet"] for i in index if i["pair_id"] == p["pair_id"]), ""), decision="", reviewer="", date="", note="")
              for p in high + low_all])
    log(f"  review sheets: high-priority {cov['high_total']} (all displayed, no cap); lower-priority {cov['lower_total']}, displayed "
        f"{cov['lower_displayed']}, NOT displayed {cov['lower_not_displayed']} (cap {cap_low}); {cov['sheets']} sheets")
    return cov

# ------------------------------------------------------------------------------------------- 5: leakage by training source
def overlap(pairs, rows):
    """For every test image (public test and BUS_UC): partners in public train/val with evidence status."""
    info = {r["image"]: r for r in rows}; ov = {r["image"]: [] for r in rows if r["split"] == "test"}
    for p in pairs:
        if p["status"] not in CONF | CAND: continue
        for x, y in ((p["image_1"], p["image_2"]), (p["image_2"], p["image_1"])):
            if x in ov and info[y]["dataset"] != "bus_uc" and info[y]["split"] in ("train", "val"):
                ov[x].append(dict(partner=y, dataset=info[y]["dataset"], split=info[y]["split"], status=p["status"], pair_id=p["pair_id"]))
    return ov

def flagged(ov, statuses, src=None, split=None):
    """Test images whose partners have a status in `statuses`; restricted to the training source / subset if given."""
    def hit(q): return q["status"] in statuses and (split is None or q["split"] == split) and \
                       (src in (None, "combined") or q["dataset"] == src)
    return {x for x, lst in ov.items() if any(hit(q) for q in lst)}

def level(x, ov, src=None, split=None):
    if x in flagged(ov, CONF, src, split): return "confirmed"
    if x in flagged(ov, CAND, src, split): return "candidate"
    return "none"

def leakage_tables(ov, log):
    per, agg = [], []
    for x, lst in sorted(ov.items()):
        r = dict(image=x, test_set=NAMES[ds_of(x)])
        for src in TRAINS:
            r[f"direct_train_{src}"] = level(x, ov, src, "train"); r[f"selection_val_{src}"] = level(x, ov, src, "val")
        r["study_level_any_trainval"] = level(x, ov)
        r["partners"] = "; ".join(f"{q['partner']} ({q['dataset']}/{q['split']}, {q['status']}, {q['pair_id']})" for q in lst)
        per.append(r)
    for src in TRAINS:
        for t in TESTS:
            imgs = {x for x in ov if ds_of(x) == t}
            dc, dk = flagged(ov, CONF, src, "train") & imgs, (flagged(ov, CAND, src, "train") & imgs) - flagged(ov, CONF, src, "train")
            vc, vk = flagged(ov, CONF, src, "val") & imgs, (flagged(ov, CAND, src, "val") & imgs) - flagged(ov, CONF, src, "val")
            agg.append(dict(training_source=NAMES[src], test_set=NAMES[t], n_test_images=len(imgs),
                            direct_leakage_confirmed=len(dc), direct_leakage_candidates_pending=len(dk),
                            validation_overlap_confirmed=len(vc), validation_overlap_candidates_pending=len(vk),
                            confirmed_images="; ".join(sorted(dc))[:1000], candidate_images="; ".join(sorted(dk))[:1000]))
    write_csv(OUT / "test_overlap_per_image.csv", per)
    write_csv(OUT / "leaked_test_images.csv", [r for r in per if r["study_level_any_trainval"] != "none"])
    write_csv(OUT / "leakage_by_training_source.csv", agg)
    for a in agg:
        if a["direct_leakage_confirmed"] or a["direct_leakage_candidates_pending"]:
            log(f"  direct leakage {a['training_source']:10s} -> {a['test_set']:10s}: confirmed {a['direct_leakage_confirmed']}, "
                f"candidates pending {a['direct_leakage_candidates_pending']}")
    return agg

# ------------------------------------------------------------------------------------------- 6: sensitivity
SETS = ("S0 original",
        "M1 excl. confirmed direct leakage (own training split)",
        "M2 excl. confirmed + candidate direct leakage (own training split)",
        "C1 excl. confirmed overlap with any train/val image",
        "C2 excl. confirmed + candidate overlap with any train/val image")

def exclusions(ov, tr):
    return {SETS[0]: set(), SETS[1]: flagged(ov, CONF, tr, "train"), SETS[2]: flagged(ov, CONF | CAND, tr, "train"),
            SETS[3]: flagged(ov, CONF), SETS[4]: flagged(ov, CONF | CAND)}

def sensitivity(P, rows, pairs, ov, pmap, log):
    import pandas as pd
    links = [(p["image_1"], p["image_2"]) for p in pairs if p["status"] in CONF | CAND]
    grp = components([r["image"] for r in rows], links)
    res = []
    for (model, tr, te), g in P.groupby(["model", "train", "test"]):
        for sname, excl in exclusions(ov, tr).items():
            k = g[~g.image.isin(excl)]
            per_seed = k.groupby("seed").agg(dice=("dice", "mean"), iou=("iou", "mean"))
            avg = k.groupby("image").agg(dice=("dice", "mean"), iou=("iou", "mean"))
            groups = [pmap[i] for i in avg.index] if all(i in pmap for i in avg.index) and len(avg) else None
            lo, hi = boot(avg.dice.values, groups); ilo, ihi = boot(avg.iou.values, groups)
            glo, ghi = boot(avg.dice.values, [grp.get(i, i) for i in avg.index]) if te in ("busi", "buiid") else (np.nan, np.nan)
            res.append(dict(model=model, train=NAMES[tr], test=NAMES[te], set=sname, n_images=int(avg.shape[0]),
                            n_excluded=int(g.image.nunique() - avg.shape[0]),
                            dice_mean=per_seed.dice.mean(), dice_sd_seeds=per_seed.dice.std(ddof=1),
                            iou_mean=per_seed.iou.mean(), iou_sd_seeds=per_seed.iou.std(ddof=1),
                            dice_ci95_lo=lo, dice_ci95_hi=hi, iou_ci95_lo=ilo, iou_ci95_hi=ihi, ci_type=ci_label(te, pmap),
                            dice_ci95_dupgroup_lo=glo, dice_ci95_dupgroup_hi=ghi, ci_conditioning=CI_CONDITIONING))
    R = pd.DataFrame(res); R.to_csv(OUT / "sensitivity_dice_iou.csv", index=False)
    Y = P[P.model == "YOLOv8m-seg"]; kf = []
    for sname in (SETS[0], SETS[3], SETS[4]):                     # paired comparisons need the same images for every model
        excl = exclusions(ov, "combined")[sname]
        Z = Y[~Y.image.isin(excl)]
        ps = Z.groupby(["seed", "train", "test"]).dice.mean()
        red = [np.mean([(ps[(s, t, t)] - ps[(s, src, t)]) / ps[(s, t, t)] * 100 for src in DS for t in DS if src != t]) for s in SEEDS]
        kf.append(dict(set=sname, finding="relative cross-dataset Dice reduction (%)", value=f"{np.mean(red):.1f} ± {np.std(red, ddof=1):.1f}"))
        im = Z.groupby(["train", "test", "image"]).dice.mean()
        for t in DS:
            d = (im.loc[("combined", t)] - im.loc[(t, t)]).dropna(); lo, hi = boot(d.values)
            kf.append(dict(set=sname, finding=f"multi-source minus in-domain, {NAMES[t]} (n={len(d)})", value=f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", p_wilcoxon=wil(d)))
            best = max((src for src in DS if src != t), key=lambda src: im.loc[(src, t)].mean())
            d2 = (im.loc[("combined", t)] - im.loc[(best, t)]).dropna(); lo, hi = boot(d2.values)
            kf.append(dict(set=sname, finding=f"multi-source minus best cross-dataset ({NAMES[best]}), {NAMES[t]}", value=f"{d2.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", p_wilcoxon=wil(d2)))
        for src in DS:
            d3 = (im.loc[("combined", "bus_uc")] - im.loc[(src, "bus_uc")]).dropna(); lo, hi = boot(d3.values)
            kf.append(dict(set=sname, finding=f"BUS_UC: multi-source minus {NAMES[src]}-only (n={len(d3)})", value=f"{d3.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", p_wilcoxon=wil(d3)))
    for r in kf: r["ci_conditioning"] = CI_CONDITIONING
    write_csv(OUT / "sensitivity_key_findings.csv", kf)
    log(f"  sensitivity: C1 excludes {len(flagged(ov, CONF))} test images, C2 {len(flagged(ov, CONF | CAND))}; M1/M2 per training source")
    return R, kf

def imbalance(rows, log):
    tr = [r for r in rows if r["dataset"] != "bus_uc" and r["split"] == "train"]; n = len(tr); out = []
    for ds in DS:
        s = [r for r in tr if r["dataset"] == ds]
        out.append(dict(dataset=NAMES[ds], train_images=len(s), share_pct=round(100 * len(s) / n, 1),
                        benign=sum(r["cls"] == 0 for r in s), malignant=sum(r["cls"] == 1 for r in s),
                        malignant_pct=round(100 * sum(r["cls"] == 1 for r in s) / max(len(s), 1), 1),
                        ratio_to_smallest=round(len(s) / max(min(sum(r["dataset"] == d for r in tr) for d in DS), 1), 2)))
    out.append(dict(dataset="Combined", train_images=n, share_pct=100.0, benign=sum(r["cls"] == 0 for r in tr), malignant=sum(r["cls"] == 1 for r in tr),
                    malignant_pct=round(100 * sum(r["cls"] == 1 for r in tr) / max(n, 1), 1)))
    write_csv(OUT / "combined_training_imbalance.csv", out)
    log("  imbalance: " + "; ".join(f"{o['dataset']} {o['train_images']} ({o['share_pct']}%)" for o in out[:3]))
    return out

# ------------------------------------------------------------------------------------------- 8: assessment
def assess(integ, ov, pstat, R, reviewed, results_ok):
    out = []
    for t in TESTS:
        dn = NAMES[t]; imgs = {x for x in ov if ds_of(x) == t}
        dconf = set().union(*[flagged(ov, CONF, s, "train") for s in TRAINS]) & imgs
        dcand = (set().union(*[flagged(ov, CAND, s, "train") for s in TRAINS]) & imgs) - dconf
        sconf, scand = flagged(ov, CONF) & imgs, (flagged(ov, CAND) & imgs) - flagged(ov, CONF)
        leak = "FAIL" if dconf else ("CONDITIONAL PASS" if dcand else "PASS")
        study = "FAIL" if sconf else ("CONDITIONAL PASS" if scand else "PASS")
        pi = next(p for p in pstat if p["dataset"] == dn)["patient_independence"]
        sub = R[R.test == dn]; s0 = sub[sub.set == SETS[0]].set_index(["model", "train"]).dice_mean
        shifts = {k: float((sub[sub.set == k].set_index(["model", "train"]).dice_mean - s0).abs().max()) for k in SETS[1:]}
        integrity_g = integ[t] if results_ok else "FAIL"
        reasons = []
        if integrity_g == "FAIL": reasons.append("split or result integrity failure")
        if dconf: reasons.append(f"{len(dconf)} test images with CONFIRMED direct test-to-training leakage")
        if dcand: reasons.append(f"{len(dcand)} test images with direct-leakage candidates pending visual review")
        if sconf - dconf: reasons.append(f"{len(sconf - dconf)} test images with confirmed overlap with validation images only")
        if scand - dcand - sconf: reasons.append(f"{len(scand - dcand - sconf)} test images with validation-overlap candidates pending review")
        if pi != "PASS": reasons.append(f"patient independence {pi}")
        if integrity_g == "FAIL" or leak == "FAIL" or pi == "FAIL": overall = "FAIL"
        elif integrity_g == leak == study == pi == "PASS": overall = "PASS"
        else: overall = "CONDITIONAL PASS"
        out.append(dict(test_set=dn, split_integrity=integrity_g, leakage_direct_test_to_training=leak,
                        overlap_any_train_or_val_study_level=study, patient_independence=pi,
                        direct_confirmed=len(dconf), direct_candidates_pending=len(dcand),
                        study_confirmed=len(sconf), study_candidates_pending=len(scand),
                        performance_max_abs_dDice_M1=round(shifts[SETS[1]], 4), performance_max_abs_dDice_M2=round(shifts[SETS[2]], 4),
                        performance_max_abs_dDice_C1=round(shifts[SETS[3]], 4), performance_max_abs_dDice_C2=round(shifts[SETS[4]], 4),
                        performance_note="informative only; a small Dice change never upgrades a leakage finding",
                        overall=overall, reasons="; ".join(reasons) or "none",
                        basis="reviewer decisions applied" if reviewed else "exact matches automatic; perceptual matches pending visual review"))
    write_csv(OUT / "assessment_by_dataset.csv", out)
    return out

# ------------------------------------------------------------------------------------------- modes
def check(log):
    ok = True
    for sp in SPLITS:
        for sub in ("images", "labels"):
            d = COMB / sp / sub; n = len([x for x in d.iterdir()]) if d.exists() else 0
            log(f"combined {sp}/{sub}: {n}"); ok &= d.exists()
    for ds in DS:
        for sp in SPLITS:
            d = U / ds / sp / "images"; n = len([x for x in d.iterdir() if x.suffix.lower() in IMG_EXTS]) if d.exists() else 0
            log(f"unified {ds}/{sp}: {n} (expected {EXPECTED[(ds, sp)]})"); ok &= n == EXPECTED[(ds, sp)]
    n = len([x for x in (BUSUC / "images").iterdir() if x.suffix.lower() in IMG_EXTS]) if (BUSUC / "images").exists() else 0
    log(f"BUS_UC images: {n} (expected {EXPECTED[('bus_uc', 'test')]})"); ok &= n == EXPECTED[("bus_uc", "test")]
    log("published per-image results (discovery, completeness, seed provenance):")
    if ok:
        inv, problems = discover_results(ROOT)
        _, rok = validate_results(inv, problems, expected_test_images(), ROOT, OUT, log); ok &= rok
    meta = Path(BREAST_META) if BREAST_META else None
    log(f"BrEaST clinical metadata: {meta if meta else 'not configured'}{' (MISSING)' if meta and not meta.exists() else ''} -> "
        f"{'identifiers will be verified' if meta and meta.exists() else 'one-image-per-patient stays a documented assumption'}")
    log("Raw dataset folders (Dataset_BUSI_with_GT, Ultrasound dataset Iran, BrEaST) are not required: the audit uses the split copies.")
    try:
        import scipy, pandas
        log(f"packages: numpy {np.__version__}, opencv {cv2.__version__}, scipy {scipy.__version__}, pandas {pandas.__version__}")
    except Exception as e: log(f"package problem: {e}"); ok = False
    log("CHECK " + ("PASSED" if ok else "FAILED")); return ok

def audit(log, cap_low=None):
    t0 = time.time()
    log("[0] published per-image results"); inv, problems = discover_results(ROOT)
    P, rok = validate_results(inv, problems, expected_test_images(), ROOT, OUT, log)
    if not rok: raise SystemExit("AUDIT STOPPED: published per-image results failed validation (per_image_validation.csv).")
    rows, feats = build_manifest(log)
    write_csv(OUT / "split_manifest.csv", [{k: v for k, v in r.items() if k != "path"} for r in rows])
    log("[1] split integrity"); integ = integrity(rows, log)
    log("[2] class distribution"); class_distribution(rows, log)
    log("[3] patient identifiers"); pstat, pmap = patient_status(rows, log)
    log("[4] duplicates"); pairs, names, Dp = find_pairs(rows, feats, log)
    calibrate(pairs, names, Dp, feats, log)
    for p in pairs:
        p["tier"] = tier(p)
        for k in ("1", "2"):
            if p[f"image_{k}"] in pmap: p[f"patient_id_{k}"] = pmap[p[f"image_{k}"]]
            elif ds_of(p[f"image_{k}"]) == "breast": p[f"patient_id_{k}"] = "case " + re.sub(r"\D", "", p[f"image_{k}"].split(".")[0]) + " (documented, not verified)"
    reviewed = apply_review(pairs, log)
    keep = [p for p in pairs if p["tier"] != "none" or p["literature_pair"] or p["reviewer_decision"]]
    for p in keep: p["priority"] = priority(p) if relevant(p) else "not cross-subset"
    rank = ["exact", "near_identical", "geometric", "literature", "weak", "none"]
    write_csv(OUT / "duplicate_pairs_review.csv", sorted(keep, key=lambda p: (rank.index(p["tier"]), -p["ssim"])))
    st = {s: sum(1 for p in keep if relevant(p) and p["status"] == s) for s in
          ("confirmed_auto", "confirmed_reviewed", "candidate_pending_review", "rejected_reviewed", "weak_review_only")}
    log(f"  cross-subset / cross-dataset pairs by status: {st}")
    cov = review_sheets(keep, feats, log, cap_low)
    log("[5] leakage by training source"); ov = overlap(keep, rows); agg = leakage_tables(ov, log)
    log("[6] sensitivity of published results"); R, kf = sensitivity(P, rows, keep, ov, pmap, log)
    log("[7] imbalance"); imbalance(rows, log)
    A = assess(integ, ov, pstat, R, reviewed, rok)
    rep = ["STEP 12 AUDIT REPORT", time.strftime("%Y-%m-%d %H:%M"),
           f"basis: {'reviewer decisions applied (see ' + TRAIL_FILE + ')' if reviewed else 'exact matches confirmed automatically; perceptual near-duplicates are high-confidence candidates PENDING visual verification'}",
           f"published per-image results: {len(inv)} files validated (completeness, uniqueness, seed provenance) - see per_image_validation.csv", "",
           "ASSESSMENT BY TEST SET (separate dimensions; overall = FAIL if integrity, direct leakage or verified patient IDs fail)"]
    for a in A:
        rep.append(f"  {a['test_set']:11s} overall {a['overall']:17s} | integrity {a['split_integrity']} | direct leakage {a['leakage_direct_test_to_training']} "
                   f"(confirmed {a['direct_confirmed']}, pending {a['direct_candidates_pending']}) | any train/val overlap {a['overlap_any_train_or_val_study_level']} | "
                   f"patient independence {a['patient_independence']} | max |dDice| M1/M2/C1/C2 {a['performance_max_abs_dDice_M1']}/"
                   f"{a['performance_max_abs_dDice_M2']}/{a['performance_max_abs_dDice_C1']}/{a['performance_max_abs_dDice_C2']}")
        rep.append(f"  {'':11s} reasons: {a['reasons']}")
    rep += ["", "DIRECT TEST-TO-TRAINING LEAKAGE BY TRAINING SOURCE (confirmed / candidates pending; validation overlap confirmed / pending)"]
    rep += [f"  {a['training_source']:10s} -> {a['test_set']:10s} n={a['n_test_images']:4d}: {a['direct_leakage_confirmed']} / {a['direct_leakage_candidates_pending']}; "
            f"val {a['validation_overlap_confirmed']} / {a['validation_overlap_candidates_pending']}" for a in agg]
    rep += ["", f"REVIEW COVERAGE: high-priority pairs {cov['high_total']}, all displayed; lower-priority {cov['lower_total']}, displayed "
            f"{cov['lower_displayed']}, NOT displayed {cov['lower_not_displayed']} (cap {cov['lower_cap']})", "",
            "MEAN DICE (3 seeds): " + " / ".join(s.split(" ")[0] for s in SETS) + "  (multi-source and in-domain models; n = test images)"]
    for (mdl, te), g in R.groupby(["model", "test"]):
        for trn in ("Combined", te):
            q = g[g.train == trn].set_index("set")
            if len(q): rep.append(f"  {mdl:12s} {trn:11s} -> {te:11s} " + " / ".join(f"{q.loc[k, 'dice_mean']:.4f} (n={q.loc[k, 'n_images']})" for k in SETS))
    rep += ["", "KEY FINDINGS (YOLOv8m-seg; S0, C1, C2 use the same images for every model)"] + [f"  {k['set'][:2]} {k['finding']}: {k['value']}" for k in kf]
    rep += ["", f"Confidence intervals: {CI_CONDITIONING}.",
            "CI type per test set: " + "; ".join(f"{NAMES[t]}: {ci_label(t, pmap)}" for t in TESTS),
            f"Thresholds (pre-specified, unchanged): {TH}", f"run time {time.time() - t0:.0f} s"]
    (OUT / "AUDIT_REPORT.txt").write_text("\n".join(rep), encoding="utf-8")
    for l in rep: log(l)
    return A

# ------------------------------------------------------------------------------------------- self-test (synthetic)
def selftest():
    import tempfile, pandas as pd
    global ROOT, COMB, U, BUSUC, OUT, EXPECTED, EXPECTED_CLS, BREAST_META
    EXPECTED_CLS, BREAST_META = None, None
    tmp = Path(tempfile.mkdtemp()); ROOT = tmp; COMB = tmp / "comb"; U = tmp / "uni"; BUSUC = tmp / "busuc"; OUT = tmp / "out"; OUT.mkdir()
    rng = np.random.default_rng(3)
    log = lambda s_: print("[selftest]", s_)
    def img(seed):
        r = np.random.default_rng(seed); g = cv2.GaussianBlur((r.gamma(2, 40, (300, 400))).clip(0, 255).astype(np.uint8), (5, 5), 0)
        cv2.ellipse(g, (int(r.integers(120, 280)), int(r.integers(100, 200))), (int(r.integers(30, 70)), int(r.integers(20, 50))), 0, 0, 360, 25, -1)
        for _ in range(40): cv2.circle(g, (int(r.integers(0, 400)), int(r.integers(0, 300))), int(r.integers(2, 8)), int(r.integers(60, 220)), -1)
        return g
    plan = {}                                  # name -> (split, seed, transform); i % 3: 0 train, 1 val, 2 test
    for i in range(12): plan[f"busi_benign ({i + 1}).png"] = (SPLITS[i % 3], 100 + i, None)
    for i in range(6): plan[f"buiid_{i + 1} Benign Image.png"] = (SPLITS[i % 3], 200 + i, None)
    for i in range(6): plan[f"breast_case{i + 1:03d}.png"] = (SPLITS[i % 3], 300 + i, None)
    plan["busi_benign (13).png"] = ("test", 100, "exact")         # exact copy of benign (1) [train]       -> confirmed direct (BUSI, combined)
    plan["busi_benign (14).png"] = ("test", 101, "bright")        # brightness copy of benign (2) [VAL]    -> candidate, validation only
    plan["busi_benign (15).png"] = ("test", 103, "crop")          # crop + rescale of benign (4) [train]   -> candidate direct
    plan["buiid_7 Benign Image.png"] = ("test", 106, "jpeg")      # re-encoded BUSI benign (7) [train]     -> candidate direct for BUSI-only + combined only
    plan["buiid_8 Benign Image.png"] = ("test", 200, "exact")     # exact copy of buiid_1 [train]          -> confirmed direct, Dice NOT inflated
    plan["busi_benign (318).png"] = ("val", 100, "bright")        # literature pair 1-318 (train-val)
    for name, (sp, sd, tr) in plan.items():
        g = img(sd)
        if tr == "bright": g = np.clip(g.astype(np.int16) + 6, 0, 255).astype(np.uint8)
        if tr == "crop": g = cv2.resize(g[30:270, 40:360], (400, 300))
        if tr == "jpeg": g = cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 92])[1], 0)
        for base in (COMB / sp, U / name.split("_")[0] / sp):
            (base / "images").mkdir(parents=True, exist_ok=True); (base / "labels").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(base / "images" / name), g); (base / "labels" / (Path(name).stem + ".txt")).write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n")
    (BUSUC / "images").mkdir(parents=True); (BUSUC / "labels").mkdir(parents=True)
    for i in range(4):
        g = img(400 + i) if i else img(102)                       # BUS_UC 0 duplicates BUSI benign (3) [TEST]: not a training leak
        if i == 1: g = img(305)                                    # BUS_UC 1 duplicates breast_case006 [TEST]: not a leak either
        cv2.imwrite(str(BUSUC / "images" / f"benign_{i:04d}.png"), g); (BUSUC / "labels" / f"benign_{i:04d}.txt").write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n")
    cnt = {}
    for name, (sp, _, _) in plan.items(): cnt[("combined", sp)] = cnt.get(("combined", sp), 0) + 1; cnt[(name.split("_")[0], sp)] = cnt.get((name.split("_")[0], sp), 0) + 1
    EXPECTED = {**cnt, ("bus_uc", "test"): 4}
    # published-style per-image results (U-Net files deliberately named seed0 in every folder, as on the real drive)
    tests = [n for n, (sp, _, _) in plan.items() if sp == "test"] + [f"benign_{i:04d}.png" for i in range(4)]
    base_rows = {m: [] for m in MODELS}
    for model, cfg in MODELS.items():
        for s in SEEDS:
            rr = []
            for tr_ in TRAINS:
                for n in tests:
                    te = ds_of(n); b0 = 0.75 + 0.02 * (tr_ == "combined") + (0.04 if tr_ == te else 0) + 0.01 * s
                    dice = 0.97 if n in ("busi_benign (13).png", "busi_benign (15).png") else b0 + rng.normal(0, 0.002 if te == "buiid" else 0.01)
                    rr.append(dict(train=tr_, test=te, image=n, H=300, W=400, detected=True, iou=dice - 0.1, dice=dice, hd95=5, asd=1))
            d = ROOT / cfg["dir"].format(s=s); d.mkdir()
            fname = "per_image.csv" if model == "YOLOv8m-seg" else "unet_per_image_seed0.csv"
            pd.DataFrame(rr).to_csv(d / fname, index=False); base_rows[model] += [dict(seed=s, **r) for r in rr]
    (ROOT / BASELINE_DIR).mkdir()
    for model, cfg in MODELS.items(): pd.DataFrame(base_rows[model]).to_csv(ROOT / BASELINE_DIR / cfg["baseline"], index=False)

    # ---- T1: per-image file discovery, completeness and seed provenance
    assert check(log), "check must pass on a valid synthetic tree"
    V = pd.read_csv(OUT / "per_image_validation.csv")
    assert (V.result == "NOTE").sum() == 2 and V[V.result == "NOTE"].check.str.contains("U-Net").all(), "seed-tag mismatch must be reported as NOTE"
    exp = expected_test_images()
    def expect_fail(mutate, what):
        r2 = Path(tempfile.mkdtemp())
        for m in MODELS.values():
            for s in SEEDS: shutil.copytree(ROOT / m["dir"].format(s=s), r2 / m["dir"].format(s=s))
        shutil.copytree(ROOT / BASELINE_DIR, r2 / BASELINE_DIR); mutate(r2)
        inv, pr = discover_results(r2); o2 = Path(tempfile.mkdtemp())
        _, ok_ = validate_results(inv, pr, exp, r2, o2, lambda s_: None)
        assert not ok_, f"validation should fail: {what}"
        log(f"T1 rejected as expected: {what}")
    U0 = lambda r: r / "eval_unet_seed{s}/unet_per_image_seed0.csv"
    expect_fail(lambda r: shutil.copy(str(U0(r)).format(s=0), str(U0(r)).format(s=1)), "seed-0 file reused for seed 1")
    expect_fail(lambda r: (lambda f: pd.read_csv(f).query("not (train == 'busi' and test == 'bus_uc')").to_csv(f, index=False))(str(U0(r)).format(s=2)),
                "missing training source x test set combination")
    expect_fail(lambda r: (lambda f: pd.concat([pd.read_csv(f), pd.read_csv(f).head(1)]).to_csv(f, index=False))(r / "eval_full_seed1/per_image.csv"),
                "duplicated (train, test, image) row")
    expect_fail(lambda r: (lambda f: pd.read_csv(f).iloc[1:].to_csv(f, index=False))(r / "eval_full_seed0/per_image.csv"), "missing test image")
    expect_fail(lambda r: (r / BASELINE_DIR / "baseline_unet_per_image.csv").unlink(), "seed tag differs from folder and no provenance record")
    def corrupt(r):
        f = r / BASELINE_DIR / "baseline_unet_per_image.csv"; b = pd.read_csv(f); b.loc[b.seed == 1, "dice"] += 0.01; b.to_csv(f, index=False)
    expect_fail(corrupt, "seed-1 file does not match the seed-1 re-inference")
    def swap(r):
        a, b = str(U0(r)).format(s=1), str(U0(r)).format(s=2); t_ = a + ".tmp"; os.replace(a, t_); os.replace(b, a); os.replace(t_, b)
    expect_fail(swap, "seed 1 and seed 2 files swapped")
    expect_fail(lambda r: shutil.copy(str(U0(r)).format(s=0), str(r / "eval_unet_seed0/unet_per_image_seed9.csv")), "two candidate files in one folder")

    # ---- run 1: automatic evidence only
    A = {a["test_set"]: a for a in audit(log, cap_low=1)}
    P = pd.read_csv(OUT / "duplicate_pairs_review.csv")
    def pr(a, b):
        q = P[((P.image_1 == a) & (P.image_2 == b)) | ((P.image_1 == b) & (P.image_2 == a))]
        return q.iloc[0] if len(q) else None
    assert pr("busi_benign (1).png", "busi_benign (13).png").status == "confirmed_auto"
    assert pr("buiid_1 Benign Image.png", "buiid_8 Benign Image.png").status == "confirmed_auto"
    for a, b in (("busi_benign (2).png", "busi_benign (14).png"), ("busi_benign (4).png", "busi_benign (15).png"),
                 ("busi_benign (7).png", "buiid_7 Benign Image.png")):
        q = pr(a, b); assert q is not None and q.tier in ("near_identical", "geometric") and q.status == "candidate_pending_review", (a, b, q)
    assert pr("busi_benign (3).png", "benign_0000.png").status == "confirmed_auto"
    flagged_imgs = set(P[P.tier.isin(list(HIGH_TIERS))].image_1) | set(P[P.tier.isin(list(HIGH_TIERS))].image_2)
    assert "busi_benign (5).png" not in flagged_imgs and "breast_case002.png" not in flagged_imgs, "distinct images wrongly flagged"
    # ---- T2: model-specific leakage
    O = pd.read_csv(OUT / "test_overlap_per_image.csv").set_index("image")
    o = O.loc["busi_benign (13).png"]
    assert (o.direct_train_busi, o.direct_train_combined, o.direct_train_buiid, o.direct_train_breast) == ("confirmed", "confirmed", "none", "none")
    o = O.loc["buiid_8 Benign Image.png"]
    assert (o.direct_train_buiid, o.direct_train_combined, o.direct_train_busi) == ("confirmed", "confirmed", "none")
    o = O.loc["buiid_7 Benign Image.png"]
    assert (o.direct_train_busi, o.direct_train_combined, o.direct_train_buiid) == ("candidate", "candidate", "none"), "cross-dataset leakage must follow the training source"
    o = O.loc["busi_benign (14).png"]
    assert all(o[f"direct_train_{s}"] == "none" for s in TRAINS) and o.selection_val_busi == "candidate" and o.study_level_any_trainval == "candidate"
    assert all(O.loc[x].study_level_any_trainval == "none" for x in ("benign_0000.png", "benign_0001.png")), "test-test overlap is not training leakage"
    S = pd.read_csv(OUT / "sensitivity_dice_iou.csv")
    def cell(m, tr, te, k): return S[(S.model == m) & (S.train == tr) & (S.test == te) & (S.set == k)].iloc[0]
    assert cell("YOLOv8m-seg", "BLUID", "BLUID", SETS[1]).n_excluded == 1                     # buiid_8 only
    assert cell("YOLOv8m-seg", "BUSI", "BLUID", SETS[1]).n_excluded == 0
    assert cell("YOLOv8m-seg", "BUSI", "BLUID", SETS[2]).n_excluded == 1                       # buiid_7 candidate
    assert cell("YOLOv8m-seg", "BLUID", "BLUID", SETS[2]).n_excluded == 1
    assert cell("YOLOv8m-seg", "Combined", "BLUID", SETS[2]).n_excluded == 2
    assert cell("YOLOv8m-seg", "BUSI", "BUSI", SETS[3]).n_excluded == 1                        # C1: 13 only (14, 15 pending)
    assert cell("YOLOv8m-seg", "BUSI", "BUSI", SETS[4]).n_excluded == 3                        # C2: 13, 14, 15
    assert cell("YOLOv8m-seg", "BUSI", "BUSI", SETS[4]).dice_mean < cell("YOLOv8m-seg", "BUSI", "BUSI", SETS[0]).dice_mean
    # ---- T3: confirmed leakage with negligible Dice change stays FAIL
    b = A["BLUID"]
    assert b["direct_confirmed"] == 1 and b["performance_max_abs_dDice_M2"] < 0.02 and b["performance_max_abs_dDice_C2"] < 0.02, b
    assert b["leakage_direct_test_to_training"] == "FAIL" and b["overall"] == "FAIL", "negligible Dice change must not downgrade confirmed leakage"
    assert A["BUSI"]["overall"] == "FAIL"
    # ---- T6: BrEaST documented vs verified; CI labels
    assert A["BrEaST-USG"]["patient_independence"] == "CONDITIONAL PASS" and A["BrEaST-USG"]["overall"] == "CONDITIONAL PASS", A["BrEaST-USG"]
    Ps = pd.read_csv(OUT / "patient_identifier_status.csv").set_index("dataset")
    assert "NOT verified" in Ps.loc["BrEaST-USG", "status"] and Ps.loc["BUSI", "patient_independence"] == "NOT VERIFIABLE"
    assert S[S.test == "BrEaST-USG"].ci_type.iloc[0].startswith("image-level") and "assumption" in S[S.test == "BrEaST-USG"].ci_type.iloc[0]
    assert S[S.test == "BUSI"].ci_type.iloc[0].startswith("image-level") and "NOT patient-level" in S[S.test == "BUSI"].ci_type.iloc[0]
    # ---- T7: CI conditioning label
    assert (S.ci_conditioning == CI_CONDITIONING).all() and "three trained seeds" in CI_CONDITIONING and "fixed original split" in CI_CONDITIONING
    assert (pd.read_csv(OUT / "sensitivity_key_findings.csv").ci_conditioning == CI_CONDITIONING).all()
    # ---- T5: review coverage (lower-priority cap 1 in this run)
    I = pd.read_csv(OUT / "review_sheet_index.csv")
    hi = I[I.priority == "high"]; lo = I[I.priority == "lower"]
    assert len(hi) >= 5 and hi.displayed.all(), "every high-priority pair must be displayed"
    assert len(lo) >= 2 and lo.displayed.sum() == 1 and (~lo.displayed).sum() == len(lo) - 1
    rep = (OUT / "AUDIT_REPORT.txt").read_text(encoding="utf-8")
    assert f"NOT displayed {len(lo) - 1} (cap 1)" in rep, "undisplayed count must be reported"
    # ---- T4: reviewer override + audit trail
    pid = lambda a, b: pr(a, b).pair_id
    write_csv(OUT / REVIEW_FILE, [dict(pair_id=pid("busi_benign (2).png", "busi_benign (14).png"), image_1="busi_benign (14).png", decision="duplicate", reviewer="AMA", date="2026-12-16", note="same lesion"),
                                  dict(pair_id=pid("busi_benign (4).png", "busi_benign (15).png"), decision="not_duplicate", reviewer="AMA", note="different lesion"),
                                  dict(pair_id=pid("buiid_1 Benign Image.png", "buiid_8 Benign Image.png"), decision="not_duplicate", reviewer="AMA", note="test override")])
    A2 = {a["test_set"]: a for a in audit(log)}
    O2 = pd.read_csv(OUT / "test_overlap_per_image.csv").set_index("image")
    assert O2.loc["busi_benign (14).png"].study_level_any_trainval == "confirmed", "reviewed duplicate must become confirmed"
    assert O2.loc["busi_benign (15).png"].study_level_any_trainval == "none", "rejected pair must leave the exclusion sets"
    assert O2.loc["buiid_8 Benign Image.png"].direct_train_buiid == "none" and A2["BLUID"]["leakage_direct_test_to_training"] == "CONDITIONAL PASS"
    T = pd.read_csv(OUT / TRAIL_FILE)
    last = T[T.run == T.run.max()]
    assert last.override_of_exact_match.sum() == 1 and last.changed_from_automatic.sum() == 3 and T.run.nunique() >= 2, "audit trail incomplete"
    assert len(T.review_file_sha256.dropna().unique()) >= 1
    write_csv(OUT / REVIEW_FILE, [dict(pair_id=pid("busi_benign (2).png", "busi_benign (14).png"), image_1="busi_benign (5).png", decision="duplicate")])
    try: audit(log); raise AssertionError("review row naming the wrong images accepted")
    except SystemExit: log("T4 rejected as expected: review row names images that are not in the pair")
    write_csv(OUT / REVIEW_FILE, [dict(pair_id="P999999", decision="duplicate")])
    try: audit(log); raise AssertionError("invalid review file accepted")
    except SystemExit: log("T4 rejected as expected: unknown pair_id")
    (OUT / REVIEW_FILE).unlink()
    # ---- T6b: BrEaST verified against metadata -> PASS; a patient spanning subsets -> FAIL
    meta = tmp / "breast_meta.csv"
    pd.DataFrame(dict(CaseID=[f"case{i:03d}" for i in range(1, 7)], Patient_ID=[f"P{i}" for i in range(1, 7)])).to_csv(meta, index=False)
    BREAST_META = meta
    A3 = {a["test_set"]: a for a in audit(log)}
    assert A3["BrEaST-USG"]["patient_independence"] == "PASS" and A3["BrEaST-USG"]["overall"] == "PASS", A3["BrEaST-USG"]
    S3 = pd.read_csv(OUT / "sensitivity_dice_iou.csv")
    assert S3[S3.test == "BrEaST-USG"].ci_type.iloc[0].startswith("patient-clustered")
    pd.DataFrame(dict(CaseID=[f"case{i:03d}" for i in range(1, 7)], Patient_ID=["P1", "P2", "P1", "P4", "P5", "P6"])).to_csv(meta, index=False)
    rows_ = [dict(image=n, dataset=n.split("_")[0], split=sp) for n, (sp, _, _) in plan.items()]
    ps_, _ = patient_status(rows_, lambda s_: None)
    assert next(p for p in ps_ if p["dataset"] == "BrEaST-USG")["patient_independence"] == "FAIL", "patient in train and test must FAIL"
    BREAST_META = None
    # ---- literature mapping
    lp = literature_pairs(); assert ("busi_benign (1).png", "busi_benign (318).png") in lp and ("busi_benign (42).png", "busi_malignant (51).png") in lp
    assert all("normal" not in a and "normal" not in b for a, b in lp)
    print("[selftest] T1 per-image discovery/completeness/seed provenance (8 failure cases rejected); T2 model-specific leakage incl. "
          "cross-dataset and validation-only overlap; T3 confirmed leakage with negligible Dice change -> FAIL; T4 perceptual matches "
          "pending until reviewed, reviewer override + audit trail + invalid review files rejected; T5 all high-priority pairs displayed, "
          "undisplayed lower-priority count reported; T6 BrEaST documented vs verified (PASS / FAIL) and CI labels; T7 CI conditioning "
          "label; exact / re-encoded / brightness / crop / cross-dataset / BUS_UC duplicates detected, distinct images not flagged\nSELFTEST PASSED")

def main():
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true"); g.add_argument("--check", action="store_true"); g.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    if a.selftest: return selftest()
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / ("check_log.txt" if a.check else "audit_log.txt"), "w", encoding="utf-8")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"step12 {time.strftime('%Y-%m-%d %H:%M')} | {'check' if a.check else 'audit'} | root {ROOT} | thresholds {TH}")
    if not check(log): raise SystemExit("CHECK FAILED - fix the items above first.")
    if a.audit: audit(log)

if __name__ == "__main__":
    main()
