"""
Step 7: Collect ALL results (YOLO seeds, U-Net seeds, NCCF) into the final, paper-ready tables + statistics.
Run after steps 3-6. Reads whatever seeds exist.
Output folder: Paper 2/paper_results/
   results_for_paper.xlsx (one sheet per table) + the same tables as CSV + stats_summary.txt
Statistics (all pre-specified):
  * mean +- SD over training seeds for every metric (training variability);
  * per-image Dice averaged over seeds, then paired Wilcoxon signed-rank test (image-level variability),
    with Holm correction within each family of comparisons, rank-biserial effect size and 95% bootstrap CI
    of the mean paired difference;
  * A->B degradation computed per seed against the matched internal (A) result of the target dataset.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(r"D:/PhD/sable maam proposal 2025/Paper 2")
OUT  = ROOT / "paper_results"
DS   = ["busi", "buiid", "breast"]
NAME = {"busi": "BUSI", "buiid": "BLUID", "breast": "BrEaST-USG", "combined": "Combined", "bus_uc": "BUS_UC"}
METRICS = ["mAP50", "mAP50_95", "P", "R", "IoU", "Dice", "HD95_px", "ASD_px", "HD95_pct_diag", "detection_rate", "infer_ms"]

def load(prefix):
    mats, pis = [], []
    for d in sorted(ROOT.glob(f"{prefix}_seed*")):
        s = int(d.name.split("seed")[-1])
        if (d / "matrix.csv").exists() and (d / "per_image.csv").exists():
            m = pd.read_csv(d / "matrix.csv"); m["seed"] = s; mats.append(m)
            p = pd.read_csv(d / "per_image.csv"); p["seed"] = s; pis.append(p)
    if not mats: return None, None, []
    return pd.concat(mats), pd.concat(pis), sorted({int(x) for x in pd.concat(mats).seed})

def msd(series, nd=3):
    v = pd.to_numeric(series, errors="coerce").dropna()
    if v.empty: return ""
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else f"{v.mean():.{nd}f}"

def summarise(mat, rows, cols=METRICS):
    out = []
    for tr, te in rows:
        sub = mat[(mat.train == tr) & (mat.test == te)]
        r = {"Train": NAME[tr], "Test": NAME[te], "n_images": int(sub.n.iloc[0]) if len(sub) else "", "seeds": len(sub)}
        for c in cols:
            if c in sub: r[c] = msd(sub[c], 1 if c in ("HD95_px", "ASD_px", "HD95_pct_diag", "infer_ms") else 3)
        out.append(r)
    return pd.DataFrame(out)

def seed_avg_dice(pi, tr, te):
    sub = pi[(pi.train == tr) & (pi.test == te)]
    return sub.groupby("image").dice.mean()

def paired(a, b, label, family, n_boot=2000):
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna(); d = (j.a - j.b).values
    nz = d[d != 0]
    p = wilcoxon(nz).pvalue if len(nz) > 0 else 1.0
    from scipy.stats import rankdata
    rk = rankdata(np.abs(nz)); rbc = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum() if len(nz) else 0.0
    rng = np.random.default_rng(0); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return dict(family=family, comparison=label, n_images=len(d), mean_A=j.a.mean(), mean_B=j.b.mean(), mean_diff=d.mean(),
                CI95_lo=np.percentile(bs, 2.5), CI95_hi=np.percentile(bs, 97.5), median_diff=np.median(d),
                wilcoxon_p=p, rank_biserial=rbc)

def holm(df):
    df = df.copy(); df["p_holm"] = np.nan
    for f, g in df.groupby("family"):
        order = g.wilcoxon_p.sort_values().index; m = len(order); prev = 0
        for i, idx in enumerate(order):
            prev = max(prev, min(1.0, (m - i) * df.at[idx, "wilcoxon_p"])); df.at[idx, "p_holm"] = prev
    return df

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ym, yp, ys = load("eval_full"); um, up, us = load("eval_unet")
    if ym is None: raise SystemExit("No YOLO results (eval_full_seed*) found.")
    log = [f"YOLO seeds: {ys}", f"U-Net seeds: {us if um is not None else 'none'}"]
    tables = {}
    tables["T_A_internal"] = summarise(ym, [(d, d) for d in DS] + [("combined", d) for d in []])
    tables["T_B_cross"] = summarise(ym, [(a, b) for a in DS for b in DS if a != b])
    tables["T_C_combined"] = summarise(ym, [("combined", d) for d in DS])
    tables["T_D_BUS_UC"] = summarise(ym, [(d, "bus_uc") for d in DS + ["combined"]])
    # degradation per seed (B vs matched A of the target dataset)
    deg = []
    for s in ys:
        m = ym[ym.seed == s]
        for a in DS:
            for b in DS:
                if a == b: continue
                A = m[(m.train == b) & (m.test == b)].iloc[0]; B = m[(m.train == a) & (m.test == b)].iloc[0]
                deg.append(dict(seed=s, pair=f"{NAME[a]}→{NAME[b]}", **{k: 100 * (A[k] - B[k]) / A[k] for k in ("mAP50", "Dice", "IoU")}))
    deg = pd.DataFrame(deg)
    per_seed = deg.groupby("seed")[["mAP50", "Dice", "IoU"]].mean()
    t = deg.groupby("pair")[["mAP50", "Dice", "IoU"]].agg(lambda x: msd(x, 1)).reset_index()
    t.loc[len(t)] = ["Mean over 6 pairs"] + [msd(per_seed[k], 1) for k in ("mAP50", "Dice", "IoU")]
    tables["T_B_degradation_pct"] = t
    log.append("Mean A->B degradation % (mean ± SD over seeds): " + ", ".join(f"{k} {msd(per_seed[k],1)}" for k in per_seed))
    # statistics
    st = []
    for d in DS:
        st.append(paired(seed_avg_dice(yp, "combined", d), seed_avg_dice(yp, d, d), f"YOLO Combined vs {NAME[d]}-only on {NAME[d]}", "C vs A"))
    pooled_c = pd.concat([seed_avg_dice(yp, "combined", d) for d in DS]); pooled_a = pd.concat([seed_avg_dice(yp, d, d) for d in DS])
    st.append(paired(pooled_c, pooled_a, "YOLO Combined vs single-source (pooled 3 test sets)", "C vs A (pooled)"))
    for d in DS:
        st.append(paired(seed_avg_dice(yp, "combined", "bus_uc"), seed_avg_dice(yp, d, "bus_uc"), f"YOLO Combined vs {NAME[d]}-only on BUS_UC", "BUS_UC"))
    if um is not None:
        tables["T_UNet_internal"] = summarise(um, [(d, d) for d in DS], ["IoU", "Dice", "HD95_px", "ASD_px", "HD95_pct_diag", "detection_rate", "infer_ms"])
        tables["T_UNet_cross"] = summarise(um, [(a, b) for a in DS for b in DS if a != b], ["IoU", "Dice", "HD95_px", "ASD_px", "HD95_pct_diag"])
        tables["T_UNet_combined"] = summarise(um, [("combined", d) for d in DS], ["IoU", "Dice", "HD95_px", "ASD_px", "HD95_pct_diag", "detection_rate"])
        tables["T_UNet_BUS_UC"] = summarise(um, [(d, "bus_uc") for d in DS + ["combined"]], ["IoU", "Dice", "HD95_px", "ASD_px", "HD95_pct_diag", "detection_rate"])
        for tr, te in [(d, d) for d in DS] + [("combined", d) for d in DS] + [("combined", "bus_uc")]:
            st.append(paired(seed_avg_dice(yp, tr, te), seed_avg_dice(up, tr, te), f"YOLO vs U-Net: {NAME[tr]}→{NAME[te]}", "YOLO vs U-Net"))
    stats = holm(pd.DataFrame(st)); tables["Stats_paired_Wilcoxon"] = stats.round(4)
    njs = sorted((ROOT / "eval_NCCF").glob("nccf_summary_combined_seed*.json"))
    if njs:
        allj = [json.load(open(f)) for f in njs]; rows = []
        for k in allj[0]:
            vals = [j[k]["image_mean"] for j in allj if k in j]
            med = [j[k].get("median", np.nan) for j in allj if k in j]
            rows.append(dict(metric=k, seeds=len(vals), image_mean=msd(pd.Series(vals)), median=msd(pd.Series(med)),
                             n_images=allj[0][k]["n"]))
        tables["T_E_NCCF"] = pd.DataFrame(rows)
    for k, v in tables.items(): v.to_csv(OUT / f"{k}.csv", index=False)
    try:
        with pd.ExcelWriter(OUT / "results_for_paper.xlsx") as xw:
            for k, v in tables.items(): v.to_excel(xw, sheet_name=k[:31], index=False)
        log.append("Excel written.")
    except Exception as e:
        log.append(f"Excel not written ({e}); CSV files are complete.")
    for k, v in tables.items(): log += ["", f"== {k} ==", v.to_string(index=False)]
    (OUT / "stats_summary.txt").write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log)); print("\nsaved:", OUT)
