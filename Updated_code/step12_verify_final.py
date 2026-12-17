"""
Step 12 - independent verification of the final audit run (read-only; nothing is modified).

Checks, using code independent of step12_split_leakage_audit.py:
  1. the finalised decisions file (91 pairs, valid decisions, author recorded as reviewer);
  2. every decision was applied to the right pair with the right final status;
  3. recount of BUSI/BLUID/BrEaST-USG/BUS_UC test images overlapping training or validation images, per training source,
     from the reviewed pair list, against test_overlap_per_image.csv and the expected values;
  4. evidence categories of the affected test images (exact / geometric same image / same lesion, different view);
  5. recomputation of S0, M1, M2, C1, C2 Dice and IoU (mean, SD over seeds, n) from the six PUBLISHED per-image files,
     against sensitivity_dice_iou.csv;
  6. the published per-image files are unchanged (SHA-256 against per_image_inventory.csv);
  7. the audit trail keeps every earlier run and the latest run used the finalised decisions file.
Writes step12_final_verification.txt and .csv in eval_R1_5_R2_2.

Usage (environment torch_oct, code folder):  python step12_verify_final.py
"""
import csv, hashlib, re, sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:/PhD/sable maam proposal 2025/Paper 2 Yolo8")
EV = ROOT / "eval_R1_5_R2_2"
PUBLISHED = {("YOLOv8m-seg", s): ROOT / f"eval_full_seed{s}/per_image.csv" for s in (0, 1, 2)}
PUBLISHED.update({("U-Net", s): ROOT / f"eval_unet_seed{s}/unet_per_image_seed0.csv" for s in (0, 1, 2)})
# expected values: audit run 2 (2026-12-16 06:40) and an independent reconstruction of the original split
EXPECTED = dict(pairs=91, duplicate=79, same_lesion_different_view=8, not_duplicate=4,
                busi_direct=32, busi_val_only=6, busi_union=38, other_sets_overlap=0,
                cat_geometric_same_image=30, cat_same_lesion=2, cat_exact=0, val_only_geometric=6)
NM = {"busi": "BUSI", "buiid": "BLUID", "breast": "BrEaST-USG", "bus_uc": "BUS_UC", "combined": "Combined"}
CONF = {"confirmed_auto", "confirmed_reviewed"}
ALLOWED = {"duplicate", "same_lesion_different_view", "not_duplicate", "unsure"}

checks = []
def add(name, ok, detail=""):
    checks.append(dict(check=name, result="PASS" if ok else "FAIL", detail=str(detail)[:500]))
    print(f"  {'PASS' if ok else 'FAIL'} {name} ({str(detail)[:160]})", flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dsname(n):
    p = n.split("_", 1)[0]
    return p if p in ("busi", "buiid", "breast") else "bus_uc"

def main(ev=EV, published=PUBLISHED, expected=EXPECTED):
    print(f"step12 final verification {time.strftime('%Y-%m-%d %H:%M')} | {ev}")
    need = ["duplicate_review_decisions.csv", "duplicate_pairs_review.csv", "test_overlap_per_image.csv",
            "sensitivity_dice_iou.csv", "duplicate_review_audit_trail.csv", "per_image_inventory.csv"]
    miss = [f for f in need if not (ev / f).exists()]
    if miss: sys.exit(f"MISSING in {ev}: {miss} - run the audit first")

    # 1. decisions file
    D = pd.read_csv(ev / "duplicate_review_decisions.csv", dtype=str).fillna("")
    D["decision"] = D.decision.str.strip().str.lower()
    vc = D.decision.value_counts().to_dict()
    add("decisions file: 91 unique pairs", len(D) == expected["pairs"] and D.pair_id.is_unique, f"{len(D)} rows")
    add("decisions file: only allowed decisions", set(D.decision) <= ALLOWED, vc)
    add("decisions file: 79 duplicate / 8 same lesion / 4 not duplicate",
        (vc.get("duplicate", 0), vc.get("same_lesion_different_view", 0), vc.get("not_duplicate", 0)) ==
        (expected["duplicate"], expected["same_lesion_different_view"], expected["not_duplicate"]), vc)
    add("decisions file: author recorded as reviewer", D.reviewer.str.contains("Al-Hejri").all(), D.reviewer.iloc[0])

    # 2. decisions applied
    R = pd.read_csv(ev / "duplicate_pairs_review.csv", dtype=str).fillna("")
    Ri = R.set_index("pair_id")
    bad = []
    for _, d in D.iterrows():
        if d.pair_id not in Ri.index: bad.append(f"{d.pair_id} absent"); continue
        r = Ri.loc[d.pair_id]
        if {d.image_1, d.image_2} != {r.image_1, r.image_2}: bad.append(f"{d.pair_id} images differ")
        want = {"duplicate": "confirmed_reviewed", "same_lesion_different_view": "confirmed_reviewed", "not_duplicate": "rejected_reviewed"}.get(d.decision)
        if want and r.status != want: bad.append(f"{d.pair_id} status {r.status} != {want}")
    add("every decision applied to the same pair with the expected final status", not bad, bad[:5] or "91/91")
    rel = R[(R.split_1 != R.split_2) | (R.dataset_1 != R.dataset_2)]
    pend = rel[rel.status == "candidate_pending_review"]
    add("no cross-subset or cross-dataset candidate left pending", len(pend) == 0, f"{len(pend)} pending")

    # 3. independent recount
    C = R[R.status.isin(CONF)]
    rows = []
    for _, r in C.iterrows():
        for a, sa, b, sb, db in ((r.image_1, r.split_1, r.image_2, r.split_2, r.dataset_2), (r.image_2, r.split_2, r.image_1, r.split_1, r.dataset_1)):
            if sa == "test" and sb in ("train", "val") and db != "BUS_UC":
                rows.append(dict(test=a, partner=b, psplit=sb, pds=db, pair_id=r.pair_id))
    L = pd.DataFrame(rows, columns=["test", "partner", "psplit", "pds", "pair_id"])
    direct = set(L[L.psplit == "train"].test); val = set(L[L.psplit == "val"].test)
    busi = lambda s: {x for x in s if x.startswith("busi_")}
    other = {x for x in direct | val if not x.startswith("busi_")}
    add("BUSI test images overlapping the training subset = 32", len(busi(direct)) == expected["busi_direct"], len(busi(direct)))
    add("BUSI test images overlapping the validation subset only = 6", len(busi(val - direct)) == expected["busi_val_only"], len(busi(val - direct)))
    add("BUSI test images overlapping training or validation = 38", len(busi(direct | val)) == expected["busi_union"], len(busi(direct | val)))
    add("no BLUID, BrEaST-USG or BUS_UC test image overlaps a training or validation image", len(other) == expected["other_sets_overlap"], sorted(other)[:5])
    O = pd.read_csv(ev / "test_overlap_per_image.csv", dtype=str).fillna("").set_index("image")
    mism = []
    for x in O.index:
        for src, ok_src in (("busi", lambda q: q.pds == "BUSI"), ("buiid", lambda q: q.pds == "BLUID"),
                            ("breast", lambda q: q.pds == "BrEaST-USG"), ("combined", lambda q: True)):
            mine = any(ok_src(q) for q in L[(L.test == x) & (L.psplit == "train")].itertuples())
            if (O.loc[x, f"direct_train_{src}"] == "confirmed") != mine: mism.append(f"{x}/{src}")
        if (O.loc[x, "study_level_any_trainval"] == "confirmed") != (x in direct | val): mism.append(f"{x}/study")
    add("recount agrees with test_overlap_per_image.csv for every test image and training source", not mism, mism[:5] or f"{len(O)} images")

    # 4. evidence categories
    cat = dict(zip(D.pair_id, D.get("evidence_category", D.decision)))
    def strongest(pids):
        cs = [cat.get(p, "") for p in pids]
        if any(c.startswith("exact") for c in cs): return "exact"
        if any(c.startswith("geometric") or c.startswith("published") for c in cs): return "same image (geometric or published pair)"
        return "same lesion, different view"
    cd = pd.Series({x: strongest(L[(L.test == x) & (L.psplit == "train")].pair_id) for x in busi(direct)}).value_counts().to_dict()
    cv = pd.Series({x: strongest(L[L.test == x].pair_id) for x in busi(val - direct)}).value_counts().to_dict()
    add("training overlap: 30 same image (recropped/rescaled), 2 same lesion different view, 0 exact",
        (cd.get("same image (geometric or published pair)", 0), cd.get("same lesion, different view", 0), cd.get("exact", 0)) ==
        (expected["cat_geometric_same_image"], expected["cat_same_lesion"], expected["cat_exact"]), cd)
    add("validation-only overlap: 6 same image", cv.get("same image (geometric or published pair)", 0) == expected["val_only_geometric"], cv)
    exact_pairs = R[(R.tier == "exact")]
    tx = exact_pairs[((exact_pairs.split_1 == "test") & exact_pairs.split_2.isin(["train", "val"])) | ((exact_pairs.split_2 == "test") & exact_pairs.split_1.isin(["train", "val"]))]
    add("no exact (pixel-identical) pair links a test image to a training or validation image", len(tx) == 0,
        exact_pairs[exact_pairs.split_1 != exact_pairs.split_2][["pair_id", "split_1", "split_2"]].values.tolist())
    Cx = C[C.split_1 != C.split_2]
    lc = Cx[(Cx.image_1.str.contains("benign") != Cx.image_2.str.contains("benign")) & Cx.image_1.str.startswith("busi_") & Cx.image_2.str.startswith("busi_")]
    add("BUSI duplicate pairs across subsets with conflicting benign/malignant labels = 7", len(lc) == 7, lc.pair_id.tolist())
    lw = C[(C.split_1 == C.split_2) & (C.image_1.str.contains("benign") != C.image_2.str.contains("benign")) & C.image_1.str.startswith("busi_") & C.image_2.str.startswith("busi_")]
    print(f"  INFO label-conflicting confirmed pairs within one subset (automatic exact matches only, not reviewed): {len(lw)}")

    # 5. recompute sensitivity from the published per-image files
    P = pd.concat([pd.read_csv(f).assign(model=m, seed=s) for (m, s), f in published.items()], ignore_index=True)
    S = pd.read_csv(ev / "sensitivity_dice_iou.csv"); S["k"] = S.set.str[:2]
    def excl(t, k):
        own = {x for x in L[(L.psplit == "train")].test if t == "combined" or
               (L[(L.test == x) & (L.psplit == "train")].pds == NM[t]).any()}
        return {"S0": set(), "M1": own, "M2": own, "C1": direct | val, "C2": direct | val}[k]
    worst, nbad, cells = 0.0, [], 0
    for (m, t, e), g in P.groupby(["model", "train", "test"]):
        for k in ("S0", "M1", "M2", "C1", "C2"):
            h = g[~g.image.isin(excl(t, k))]; ps = h.groupby("seed").agg(d=("dice", "mean"), i=("iou", "mean"))
            r = S[(S.model == m) & (S.train == NM[t]) & (S.test == NM[e]) & (S.k == k)]
            if len(r) != 1: nbad.append(f"{m}/{t}/{e}/{k} missing"); continue
            r = r.iloc[0]; cells += 1
            dev = max(abs(ps.d.mean() - r.dice_mean), abs(ps.i.mean() - r.iou_mean), abs(ps.d.std(ddof=1) - r.dice_sd_seeds))
            worst = max(worst, dev)
            if h.image.nunique() != r.n_images or dev > 1e-9: nbad.append(f"{m}/{t}->{e}/{k}: n {h.image.nunique()} vs {r.n_images}, dev {dev:.1e}")
    add("S0/M1/M2/C1/C2 Dice, IoU, SD and n recomputed from the published per-image files", not nbad and cells == 160, f"{cells} cells, max deviation {worst:.1e}; {nbad[:3]}")
    busiC2 = S[(S.test == "BUSI") & (S.k == "C2")].n_images.unique().tolist(); busiM2 = S[(S.test == "BUSI") & (S.k == "M2") & S.train.isin(["BUSI", "Combined"])].n_images.unique().tolist()
    add("BUSI n: C2 = 62 for every model, M2 = 68 for BUSI-only and multi-source", busiC2 == [62] and busiM2 == [68], f"C2 {busiC2}, M2 {busiM2}")
    other_change = S[S.test != "BUSI"].pivot_table(index=["model", "train", "test"], columns="k", values="dice_mean")
    add("BLUID, BrEaST-USG and BUS_UC results identical in every set", float(other_change.sub(other_change.S0, axis=0).abs().max().max()) == 0.0)

    # 6. published files unchanged
    inv = pd.read_csv(ev / "per_image_inventory.csv", dtype=str)
    ch = [f"{m} seed {s}" for (m, s), f in published.items()
          if sha(f) != inv[(inv.model == m) & (inv.seed == str(s))].sha256.iloc[0]]
    add("published per-image files unchanged since the audit read them", not ch, ch or "6/6 identical")

    # 7. audit trail
    T = pd.read_csv(ev / "duplicate_review_audit_trail.csv", dtype=str).fillna("")
    runs = T.run.unique().tolist(); last = T[T.run == runs[-1]]
    add("audit trail keeps earlier runs", len(runs) >= 2, f"{len(runs)} runs: {runs}")
    add("latest run used the finalised decisions file", (last.review_file_sha256 == sha(ev / "duplicate_review_decisions.csv")).all(),
        f"latest file hash {sha(ev / 'duplicate_review_decisions.csv')[:12]}")
    add("latest run records the author as reviewer", last[last.reviewer_decision != ""].reviewer.str.contains("Al-Hejri").all())
    log = (ev / "audit_log.txt").read_text(encoding="utf-8") if (ev / "audit_log.txt").exists() else ""
    m = re.search(r"candidate pairs: (\d+) \(of (\d+)\)", log)
    info = f"candidate pairs compared with SSIM and ORB: {m.group(1)} of {m.group(2)} possible pairs" if m else "audit_log.txt line not found"
    print("  INFO " + info)
    near = int((R.tier == "near_identical").sum())
    print(f"  INFO pairs meeting the near-identical criterion (any subsets): {near}")

    ok = all(c["result"] == "PASS" for c in checks)
    with open(ev / "step12_final_verification.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["check", "result", "detail"]); w.writeheader(); w.writerows(checks)
    (ev / "step12_final_verification.txt").write_text(
        "\n".join([f"STEP 12 FINAL VERIFICATION {time.strftime('%Y-%m-%d %H:%M')}", info,
                   f"near-identical pairs: {near}", ""] + [f"{c['result']} {c['check']} ({c['detail']})" for c in checks] +
                  ["", "VERIFICATION " + ("PASSED" if ok else "FAILED")]), encoding="utf-8")
    print("VERIFICATION " + ("PASSED" if ok else "FAILED")); return ok

if __name__ == "__main__":
    sys.exit(0 if main() else 1)
