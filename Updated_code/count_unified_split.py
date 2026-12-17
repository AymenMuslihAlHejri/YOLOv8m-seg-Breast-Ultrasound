"""Counts images per dataset / split / class in the UNIFIED partition (class id = first token of each YOLO label)."""
from pathlib import Path
SEG = Path(r"D:/PhD/sable maam proposal 2025/Paper 2/yolo_data")
rows = []
for ds, base in [("BUSI", SEG/"unified/busi"), ("BLUID", SEG/"unified/buiid"), ("BrEaST-USG", SEG/"unified/breast"),
                 ("Combined", SEG/"segmentation/combined")]:
    for sp in ("train", "val", "test"):
        cnt = {0: 0, 1: 0}
        for f in (base/sp/"labels").glob("*.txt"):
            line = f.read_text().strip().split()
            if line: cnt[int(line[0])] += 1
        rows.append((ds, sp, cnt[0], cnt[1], cnt[0] + cnt[1]))
print(f"{'Dataset':<12}{'Split':<7}{'Benign':>8}{'Malig.':>8}{'Total':>8}")
for r in rows: print(f"{r[0]:<12}{r[1]:<7}{r[2]:>8}{r[3]:>8}{r[4]:>8}")
