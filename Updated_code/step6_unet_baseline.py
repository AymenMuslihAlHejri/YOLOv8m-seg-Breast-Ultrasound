"""
Step 6: U-Net baseline (ResNet-34 encoder, ImageNet-pretrained) trained on EXACTLY the same unified splits
as YOLOv8m-seg, and evaluated with EXACTLY the same metric code (imported from step4_full_eval.py).

  - Binary lesion segmentation (class-agnostic). SAME budget as YOLOv8m-seg: input 640x640, batch 8, up to 100 epochs,
    early stopping (patience 20); model selected on validation Dice. Adam lr 1e-4 + cosine schedule, BCE + soft Dice, AMP.
  - Augmentation chosen to mirror the YOLO settings: h-flip 0.5, v-flip 0.3, rotation +-15 deg, scale 0.7-1.3,
    translation +-10 %, brightness/contrast +-20 %.
  - Trains 4 models per seed (busi, buiid, breast, combined) and evaluates each on busi/buiid/breast test + BUS_UC.
Requirements (once):  pip install segmentation-models-pytorch
Usage:  python step6_unet_baseline.py [seed]        (run for seeds 0, 1, 2)
Output: Paper 2/eval_unet_seed{seed}/matrix.csv and per_image.csv  (same columns as step4; mAP columns empty)
"""
import sys, os, csv, time, random
import numpy as np, cv2, torch
from pathlib import Path
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from step4_full_eval import iou_dice, hd95_asd, load_gt, boot_ci, build_bus_uc, ROOT, U, UCDIR, DS, IMG_EXTS

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
IMG, BATCH, EPOCHS, PATIENCE, LR = 640, 8, 100, 20, 1e-4
RUNS = ROOT / f"unet_runs_seed{SEED}"
OUT  = ROOT / f"eval_unet_seed{SEED}"
SRC_COMBINED = ROOT / "yolo_data/segmentation/combined"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
DEV = "cuda" if torch.cuda.is_available() else "cpu"
cv2.setNumThreads(2); torch.set_num_threads(4)   # limit CPU threads (runs in parallel with YOLO; keeps CPU temperature down)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def split_dirs(name, split):
    base = SRC_COMBINED if name == "combined" else U / name
    return base / split / "images", base / split / "labels"

def list_pairs(img_dir, lbl_dir):
    return [(p, lbl_dir / (p.stem + ".txt")) for p in sorted(img_dir.iterdir())
            if p.suffix.lower() in IMG_EXTS and (lbl_dir / (p.stem + ".txt")).exists()]

class SegDS(torch.utils.data.Dataset):
    def __init__(self, pairs, train): self.pairs, self.train = pairs, train
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i):
        ip, lp = self.pairs[i]
        img = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]
        m = load_gt(lp, H, W).astype(np.uint8)
        img = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
        m = cv2.resize(m, (IMG, IMG), interpolation=cv2.INTER_NEAREST)
        if self.train:
            if random.random() < 0.5: img, m = img[:, ::-1], m[:, ::-1]
            if random.random() < 0.3: img, m = img[::-1], m[::-1]
            A = cv2.getRotationMatrix2D((IMG / 2, IMG / 2), random.uniform(-15, 15), random.uniform(0.7, 1.3))
            A[:, 2] += np.random.uniform(-0.1, 0.1, 2) * IMG
            img = cv2.warpAffine(np.ascontiguousarray(img), A, (IMG, IMG), flags=cv2.INTER_LINEAR, borderValue=0)
            m = cv2.warpAffine(np.ascontiguousarray(m), A, (IMG, IMG), flags=cv2.INTER_NEAREST, borderValue=0)
            img = np.clip(img.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-0.2, 0.2) * 255, 0, 255)
        x = (np.asarray(img, np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()).float(), torch.from_numpy(np.ascontiguousarray(m)[None].astype(np.float32))

def make_model():
    import segmentation_models_pytorch as smp
    return smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1).to(DEV)

def loss_fn(logits, y):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits); inter = (p * y).sum((1, 2, 3)); s = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    return bce + (1 - (2 * inter + 1) / (s + 1)).mean()

@torch.no_grad()
def val_dice(model, dl):
    model.eval(); d = []
    for x, y in dl:
        p = (torch.sigmoid(model(x.to(DEV))) > 0.5).float(); y = y.to(DEV)
        inter = (p * y).sum((1, 2, 3)); s = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
        d += torch.where(s > 0, 2 * inter / s.clamp(min=1), torch.ones_like(s)).tolist()
    return float(np.mean(d))

def train(name):
    best, done = RUNS / f"{name}_best.pt", RUNS / f"{name}_DONE.txt"
    if best.exists() and done.exists(): return best      # only skip models whose training finished
    RUNS.mkdir(parents=True, exist_ok=True); set_seed(SEED)
    tr, va = list_pairs(*split_dirs(name, "train")), list_pairs(*split_dirs(name, "val"))
    g = torch.Generator(); g.manual_seed(SEED)
    dl_tr = torch.utils.data.DataLoader(SegDS(tr, True), BATCH, shuffle=True, num_workers=0, drop_last=True, generator=g)
    dl_va = torch.utils.data.DataLoader(SegDS(va, False), BATCH, shuffle=False, num_workers=0)
    model = make_model(); opt = torch.optim.Adam(model.parameters(), LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS); scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    best_d, wait, t0 = -1, 0, time.time()
    for ep in range(EPOCHS):
        model.train()
        for x, y in dl_tr:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV, enabled=DEV == "cuda"): l = loss_fn(model(x.to(DEV)), y.to(DEV))
            scaler.scale(l).backward(); scaler.step(opt); scaler.update()
        sched.step(); d = val_dice(model, dl_va)
        if d > best_d: best_d, wait = d, 0; torch.save(model.state_dict(), best)
        else: wait += 1
        print(f"  [{name} seed{SEED}] epoch {ep+1:3d}  val Dice={d:.4f}  best={best_d:.4f}")
        if wait >= PATIENCE: print("  early stop"); break
    print(f"  {name}: trained in {(time.time()-t0)/60:.1f} min (train={len(tr)}, val={len(va)})")
    done.write_text(f"best val Dice {best_d:.4f}\n")
    return best

@torch.no_grad()
def evaluate(model, name, tgt, img_dir, lbl_dir, per_img):
    model.eval(); iou_l, dice_l, hd_l, asd_l, hdn_l, det, times = [], [], [], [], [], 0, []
    pairs = list_pairs(img_dir, lbl_dir)
    for ip, lp in pairs:
        img = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]
        gt = load_gt(lp, H, W)
        x = (cv2.resize(img, (IMG, IMG)).astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x.transpose(2, 0, 1).copy()).float()[None].to(DEV)
        if DEV == "cuda": torch.cuda.synchronize()
        t = time.time(); prob = torch.sigmoid(model(x))[0, 0]
        if DEV == "cuda": torch.cuda.synchronize()
        times.append((time.time() - t) * 1000)
        pred = cv2.resize(prob.float().cpu().numpy(), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
        detected = bool(pred.any()); det += detected
        iou, dice = iou_dice(pred, gt); hd, asd = hd95_asd(pred, gt) if detected else (np.nan, np.nan)
        iou_l.append(iou); dice_l.append(dice); hd_l.append(hd); asd_l.append(asd)
        hdn_l.append(100 * hd / np.hypot(H, W) if detected else np.nan)
        per_img.append([name, tgt, ip.name, H, W, detected, iou, dice, hd, asd])
    ok = ~np.isnan(hd_l); lo, hi = boot_ci(dice_l)
    return dict(train=name, test=tgt, n=len(pairs), detection_rate=det / len(pairs), mAP50="", mAP50_95="", P="", R="",
                IoU=float(np.mean(iou_l)), Dice=float(np.mean(dice_l)), Dice_CI95_lo=lo, Dice_CI95_hi=hi,
                Dice_detected_only=float(np.mean(np.array(dice_l)[ok])) if ok.any() else np.nan,
                HD95_px=float(np.nanmean(hd_l)) if ok.any() else np.nan, ASD_px=float(np.nanmean(asd_l)) if ok.any() else np.nan,
                HD95_pct_diag=float(np.nanmean(hdn_l)) if ok.any() else np.nan, infer_ms=float(np.median(times[5:] or times)))

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); build_bus_uc()
    targets = {d: (U / d / "test/images", U / d / "test/labels") for d in DS}
    targets["bus_uc"] = (UCDIR / "images", UCDIR / "labels")
    rows, per_img = [], []
    for name in list(DS) + ["combined"]:
        w = train(name); model = make_model(); model.load_state_dict(torch.load(w, map_location=DEV))
        for tgt, (i, l) in targets.items():
            r = evaluate(model, name, tgt, i, l, per_img); rows.append(r)
            print(f"UNet {name:9s}->{tgt:7s} n={r['n']:3d} Dice={r['Dice']:.3f} [{r['Dice_CI95_lo']:.3f},{r['Dice_CI95_hi']:.3f}] "
                  f"IoU={r['IoU']:.3f} HD95={r['HD95_px']:.1f}px ({r['HD95_pct_diag']:.1f}% diag) det={r['detection_rate']:.2f} {r['infer_ms']:.1f}ms")
        del model; torch.cuda.empty_cache()
    with open(OUT / "matrix.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    with open(OUT / "per_image.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow("train test image H W detected iou dice hd95 asd".split()); wr.writerows(per_img)
    print("saved:", OUT)
