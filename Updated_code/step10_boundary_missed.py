"""
Step 10 - Boundary metrics and missed lesions (Reviewer 2, comment 6). Analysis of the existing per-image results;
no model is run.

Background: when no lesion is predicted, IoU = Dice = 0, whereas HD95/ASD are undefined and were averaged over detected
images only. If missed lesions are harder (smaller, lower contrast), detected-only boundary means are optimistic, and
more so for models that miss more lesions. Three complementary summaries are reported:
  1. detected-only HD95% / ASD% (as in the manuscript) with the detection rate and number of missed images per seed;
  2. penalised HD95% / ASD%: a missed lesion is assigned the image diagonal (100%) - a conservative upper bound;
  3. common-detection subset: images detected in every run of every training source of the same architecture on that
     test set (to compare training sources), or in all six runs of the two architectures (YOLO-vs-U-Net comparisons),
     so that the compared models are evaluated on exactly the same images.
Direction of the bias: for images that YOLOv8m-seg missed in at least one seed, the Dice and HD95% of the
U-Net (which detected nearly all of them) are compared with those on the images YOLOv8m-seg always detected.
Paired tests (Table 12 comparisons): seed-averaged per-image HD95% of YOLOv8m-seg vs U-Net on the common subset and
with penalisation, two-sided Wilcoxon signed-rank test, Holm across the seven comparisons; bootstrap 95% CI (2,000).

Inputs: per-image CSVs (columns train,test,image,H,W,detected,iou,dice,hd95,asd), three seeds per model.
Usage: python step10_boundary_missed.py --yolo y0.csv y1.csv y2.csv --unet u0.csv u1.csv u2.csv --out out_dir
"""
import argparse, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon

NAMES = {"busi": "BUSI", "buiid": "BLUID", "breast": "BrEaST-USG", "bus_uc": "BUS_UC", "combined": "Combined"}
T12 = [("busi", "busi"), ("buiid", "buiid"), ("breast", "breast"), ("combined", "busi"), ("combined", "buiid"),
       ("combined", "breast"), ("combined", "bus_uc")]

def load(paths, model):
    out = []
    for k, p in enumerate(paths):
        d = pd.read_csv(p); d["seed"] = k; d["model"] = model; out.append(d)
    d = pd.concat(out, ignore_index=True)
    d["detected"] = d["detected"].astype(str).str.lower().eq("true")
    diag = np.hypot(d.H, d.W)
    d["hd95_pct"] = np.where(d.detected, 100 * d.hd95 / diag, np.nan)
    d["asd_pct"] = np.where(d.detected, 100 * d.asd / diag, np.nan)
    d["hd95_pct_pen"] = np.where(d.detected, d.hd95_pct, 100.0)
    d["asd_pct_pen"] = np.where(d.detected, d.asd_pct, 100.0)
    return d

def msd(v): v = np.asarray(v, float); return float(np.mean(v)), float(np.std(v, ddof=1))

def boot(v, n=2000, seed=0):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; rng = np.random.default_rng(seed)
    m = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj

def main(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D = pd.concat([load(a.yolo, "YOLOv8m-seg"), load(a.unet, "U-Net")], ignore_index=True)
    key = ["model", "train", "test"]
    # common subsets: (i) within an architecture, images detected in every run of every training source on a test set
    #                 (used to compare training sources); (ii) per YOLO-vs-U-Net comparison, images detected in all six runs
    allruns = D.groupby(["model", "test", "image"]).detected.all()
    common = {(m, t): set(allruns.loc[(m, t)][allruns.loc[(m, t)]].index) for m, t in {(a, b) for a, b, _ in allruns.index}}
    # 1 + 2 + 3: summary per model, training source and test set
    rows = []
    for (m, tr, te), g in D.groupby(key):
        per_seed = g.groupby("seed")
        r = dict(model=m, train=NAMES[tr], test=NAMES[te], n_images=g.image.nunique(),
                 missed_per_seed="/".join(str(int((~s.detected).sum())) for _, s in per_seed))
        for lab, col in (("detection_rate", "detected"), ("hd95_pct_detected_only", "hd95_pct"), ("hd95_pct_penalised", "hd95_pct_pen"),
                         ("asd_pct_detected_only", "asd_pct"), ("asd_pct_penalised", "asd_pct_pen"), ("dice", "dice")):
            r[lab], r[lab + "_sd"] = msd(per_seed[col].mean())
        gc = g[g.image.isin(common[(m, te)])]
        r["n_common_subset"] = gc.image.nunique()
        r["hd95_pct_common_subset"], r["hd95_pct_common_subset_sd"] = msd(gc.groupby("seed").hd95_pct.mean())
        r["dice_common_subset"], r["dice_common_subset_sd"] = msd(gc.groupby("seed").dice.mean())
        rows.append(r)
    S = pd.DataFrame(rows); S.to_csv(out / "boundary_metrics_missed_lesions.csv", index=False)
    # rank changes among training sources on each test set (YOLO), detected-only vs penalised vs common subset
    rk = []
    for (m, te), g in S.groupby(["model", "test"]):
        for col in ("hd95_pct_detected_only", "hd95_pct_penalised", "hd95_pct_common_subset"):
            order = g.sort_values(col).train.tolist()
            rk.append(dict(model=m, test=te, summary=col, best_to_worst=" < ".join(order)))
    pd.DataFrame(rk).to_csv(out / "ranking_by_summary.csv", index=False)
    # direction of the bias: images missed by YOLO in >= 1 seed vs always detected; U-Net metrics on both groups
    bias = []
    for (tr, te), g in D[D.model == "YOLOv8m-seg"].groupby(["train", "test"]):
        miss = g.groupby("image").detected.all(); missed = set(miss[~miss].index)
        if not missed: continue
        u = D[(D.model == "U-Net") & (D.train == tr) & (D.test == te)]
        ua = u.groupby("image").agg(dice=("dice", "mean"), hd=("hd95_pct", "mean"), det=("detected", "mean"))
        bias.append(dict(train=NAMES[tr], test=NAMES[te], n_missed_by_yolo=len(missed), n_always_detected=len(miss) - len(missed),
                         unet_dice_on_missed=ua.loc[list(missed), "dice"].mean(), unet_dice_on_detected=ua.drop(list(missed)).dice.mean(),
                         unet_hd95_pct_on_missed=ua.loc[list(missed), "hd"].mean(), unet_hd95_pct_on_detected=ua.drop(list(missed)).hd.mean(),
                         unet_detection_on_missed=ua.loc[list(missed), "det"].mean()))
    B = pd.DataFrame(bias); B.to_csv(out / "bias_direction_yolo_missed_images.csv", index=False)
    # pooled over all pairs (image-level): weights = images
    pool = []
    for (tr, te), g in D[D.model == "YOLOv8m-seg"].groupby(["train", "test"]):
        miss = g.groupby("image").detected.all()
        u = D[(D.model == "U-Net") & (D.train == tr) & (D.test == te)].groupby("image").agg(dice=("dice", "mean"), hd=("hd95_pct", "mean"))
        u["yolo_missed"] = ~miss.reindex(u.index).values; pool.append(u)
    P = pd.concat(pool)
    pooled = dict(n_missed=int(P.yolo_missed.sum()), n_detected=int((~P.yolo_missed).sum()),
                  unet_dice_missed=P[P.yolo_missed].dice.mean(), unet_dice_detected=P[~P.yolo_missed].dice.mean(),
                  unet_hd95_missed=P[P.yolo_missed].hd.mean(), unet_hd95_detected=P[~P.yolo_missed].hd.mean())
    pd.DataFrame([pooled]).to_csv(out / "bias_direction_pooled.csv", index=False)
    # paired YOLO vs U-Net HD95% (Table 12 comparisons)
    pr = []
    for tr, te in T12:
        y = D[(D.model == "YOLOv8m-seg") & (D.train == tr) & (D.test == te)]
        u = D[(D.model == "U-Net") & (D.train == tr) & (D.test == te)]
        both = pd.concat([y, u]).groupby("image").detected.all(); pair_common = set(both[both].index)
        for lab, col, subset in (("detected-only (common subset)", "hd95_pct", pair_common), ("penalised (all images)", "hd95_pct_pen", None)):
            ya, ua = y.groupby("image")[col].mean(), u.groupby("image")[col].mean()
            ims = sorted(set(ya.index) & set(ua.index) if subset is None else subset)
            d = (ya.loc[ims] - ua.loc[ims]).values
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            pr.append(dict(comparison=f"{NAMES[tr]} -> {NAMES[te]}", summary=lab, n_images=len(ims), yolo=ya.loc[ims].mean(), unet=ua.loc[ims].mean(),
                           diff_yolo_minus_unet=d.mean(), ci_lo=boot(d)[0], ci_hi=boot(d)[1], p=p))
    Q = pd.DataFrame(pr)
    for lab in Q.summary.unique():
        i = Q.summary == lab; Q.loc[i, "p_holm"] = holm(Q.loc[i, "p"].values)
    Q.to_csv(out / "yolo_vs_unet_hd95_paired.csv", index=False)
    with open(out / "SUMMARY_R2_6.txt", "w", encoding="utf-8") as f:
        f.write(__doc__ + "\n")
        f.write(S.round(3).to_string(index=False) + "\n\n" + pd.DataFrame(rk).to_string(index=False) + "\n\n")
        f.write(B.round(3).to_string(index=False) + "\n\npooled: " + str({k: round(v, 3) for k, v in pooled.items()}) + "\n\n")
        f.write(Q.round(4).to_string(index=False) + "\n")
    print(open(out / "SUMMARY_R2_6.txt", encoding="utf-8").read()[len(__doc__):])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", nargs=3, required=True); ap.add_argument("--unet", nargs=3, required=True); ap.add_argument("--out", default="eval_R2_6")
    main(ap.parse_args())
