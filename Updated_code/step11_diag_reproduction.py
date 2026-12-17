"""
Diagnostic for the failed YOLO reproduction gate of step11 (9,718 of 11,760 records differed by ~1e-4 in Dice).

Hypothesis: step4 called model.val() on each test set BEFORE predicting its images; validation can change the state
of the model object (e.g. precision, fused layers), so predictions made after val() can differ slightly from
predictions made by a fresh model. step5/step8 (NCCF) never called val() and reproduced exactly.

Four variants are run for two models (seed 0: BUSI-only and multi-source) on the three public test sets (170 images)
and compared with eval_full_seed0/per_image.csv (detection identical and |delta Dice| <= 1e-6):
  A  fresh model, predict only                                   (what step11 did)
  B  step4 order: for each test set, val() on that set, then predict
  C  fresh model, predict with half=True
  D  val() once on BUSI, then predict all sets (state after any val)
The model state (parameter dtype, fused, cudnn flags) is logged before and after val().
No file outside eval_R2_3_R2_5/diag is written; nothing is trained.

Usage: python step11_diag_reproduction.py
"""
import sys, csv, time
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step11_thresholds_polygons_timing as S

MODELS = ("busi", "combined")
SETS = ("busi", "buiid", "breast")
OUT = S.OUT / "diag"

def state(model, tag, log):
    import torch
    p = next(model.model.parameters())
    fused = getattr(model.model, "is_fused", lambda: "n/a")()
    log(f"    state {tag:22s}: param dtype {p.dtype}, device {p.device}, fused {fused}, "
        f"cudnn.benchmark {torch.backends.cudnn.benchmark}, cudnn.deterministic {torch.backends.cudnn.deterministic}")

def predict_set(model, t, half=False):
    idir, ldir = S.test_dirs(t); rows = {}
    for ip in S.images(idir):
        H, W = cv2.imread(str(ip)).shape[:2]; gt = S.load_gt(ldir / (ip.stem + ".txt"), H, W)
        kw = dict(S.PRED_KW); kw["half"] = half
        r = model.predict(str(ip), conf=S.DEFAULT[0], iou=S.DEFAULT[1], **kw)[0]
        pred = np.zeros((H, W), bool)
        if r.masks is not None: pred = (r.masks.data.cpu().numpy() > 0.5).any(0)
        rows[ip.name] = S.metrics(pred, gt, H, W)
    return rows

def compare(rows, ref, name, t):
    n = bad_det = bad_dice = 0; worst = 0.0
    for im, r in rows.items():
        p = ref.get((name, t, im))
        if p is None: continue
        n += 1; d = abs(float(p["dice"]) - r["dice"]); worst = max(worst, d)
        bad_det += (str(p["detected"]) == "True") != r["detected"]; bad_dice += d > S.TOL
    return n, bad_det, bad_dice, worst

def main():
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "diag_log.txt", "w", encoding="utf-8")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
    ref = {(r["train"], r["test"], r["image"]): r for r in csv.DictReader(open(S.ROOT / "eval_full_seed0/per_image.csv"))}
    yamls = {t: S.fix_yaml(S.U / f"{t}.yaml", OUT / "yaml" / f"{t}.yaml") for t in SETS}
    res = []
    for name in MODELS:
        w = S.yolo_w(0, name); log(f"model seed0 {name}: {w}")
        for var in ("A", "B", "C", "D"):
            t0 = time.time(); model = YOLO(str(w)); state(model, f"{var} fresh", log)
            if var == "D":
                model.val(data=str(yamls["busi"]), **S.VAL_KW); state(model, "D after val(busi)", log)
            for t in SETS:
                if var == "B":
                    model.val(data=str(yamls[t]), **S.VAL_KW); state(model, f"B after val({t})", log)
                rows = predict_set(model, t, half=(var == "C"))
                n, bd, bdi, worst = compare(rows, ref, name, t)
                res.append(dict(model=name, variant=var, test=t, n=n, detection_mismatch=bd, dice_mismatch_gt_1e6=bdi, max_abs_dice_diff=worst))
                log(f"  {var} {name:8s} -> {t:6s}: n={n:3d} detection mismatches {bd:3d} | Dice > 1e-6: {bdi:3d} | max |dDice| {worst:.2e}")
            log(f"  variant {var} done in {time.time() - t0:.0f} s")
    S.write_csv(OUT / "diag_reproduction.csv", res)
    log("\nSummary (all three public test sets):")
    for name in MODELS:
        for var in ("A", "B", "C", "D"):
            g = [r for r in res if r["model"] == name and r["variant"] == var]
            log(f"  {name:8s} {var}: {sum(r['n'] for r in g)} images | detection mismatches {sum(r['detection_mismatch'] for r in g)} | "
                f"Dice > 1e-6 {sum(r['dice_mismatch_gt_1e6'] for r in g)} | max {max(r['max_abs_dice_diff'] for r in g):.2e}")
    log("A variant that gives 0 / 0 identifies the state in which the published per-image results were produced.")

if __name__ == "__main__":
    main()
