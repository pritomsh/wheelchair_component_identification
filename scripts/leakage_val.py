"""Val-vs-train leakage check + all-model evaluation on full vs leakage-free validation set."""
import csv, shutil, sys
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, str(Path(__file__).parent))
from leakage_check import list_images, label_of, small_vec, phash, md5, load_cfg, class_counts

data, root, out = "data/custom31.yaml", "data", Path("results/val")
W = Path("weights")
models = {f"v{n}": W / f"yolov{n}.pt" for n in (8, 9, 10, 11, 12, 26)}
out.mkdir(parents=True, exist_ok=True)
cfg, base, dirs, names = load_cfg(data, root)
tr, va = list_images(dirs["train"]), list_images(dirs["val"])
Ft, Fv = np.array([small_vec(p) for p in tr]), np.array([small_vec(p) for p in va])
Ht, Hv = np.array([phash(p) for p in tr]), np.array([phash(p) for p in va])
Mt = {md5(p) for p in tr}
C = Fv @ Ft.T
Dh = Hv @ (1 - Ht).T + (1 - Hv) @ Ht.T
rows = []
for i, p in enumerate(va):
    j = int(C[i].argmax()); corr = float(C[i, j]); ph = int(Dh[i].min())
    ident = md5(p) in Mt or corr >= 0.98
    cand = (not ident) and (corr >= 0.70 or ph <= 12)
    rows.append((p.name, tr[j].name, round(corr, 3), ph, "IDENTICAL" if ident else "CANDIDATE" if cand else "distinct"))
with open(out / "val_leakage_pairs.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["val_image", "closest_train_image", "pixel_corr", "phash_dist", "tier"]); w.writerows(rows)
ident = {r[0] for r in rows if r[4] == "IDENTICAL"}
ncand = sum(r[4] == "CANDIDATE" for r in rows)
clean = [p for p in va if p.name not in ident]
ci, cl = out / "val_clean" / "images", out / "val_clean" / "labels"
shutil.rmtree(out / "val_clean", ignore_errors=True); ci.mkdir(parents=True); cl.mkdir(parents=True)
for p in clean:
    shutil.copy2(p, ci / p.name)
    if label_of(p).exists(): shutil.copy2(label_of(p), cl / label_of(p).name)
yaml.safe_dump({"path": str((out / "val_clean").resolve()), "train": "images", "val": "images", "test": "images", "names": names}, open(out / "data_val_clean.yaml", "w"), sort_keys=False)
yaml.safe_dump({"path": str(base), "train": cfg["train"], "val": cfg["val"], "test": cfg["test"], "names": names}, open(out / "data_full.yaml", "w"), sort_keys=False)
cf, cc = class_counts(va), class_counts(clean)
summ = [f"Val images: {len(va)}; identical to a train frame: {len(ident)} ({100*len(ident)/len(va):.1f}%); unreviewed candidates: {ncand}",
        f"Leakage-free val: {len(clean)} images; annotations {sum(cf.values())} -> {sum(cc.values())}"]
print("\n".join(summ))
from ultralytics import YOLO
res = []
for k, pth in models.items():
    m = YOLO(str(pth)); r = {}
    for tag, y in (("full", out / "data_full.yaml"), ("clean", out / "data_val_clean.yaml")):
        s = "val" if tag == "full" else "test"
        v = m.val(data=str(y), split=s, imgsz=640, plots=False, verbose=False, device="cpu", project=str(out / "runs"), name=f"{k}_{tag}", exist_ok=True)
        r[tag] = [float(v.box.map50), float(v.box.map), float(v.box.mp), float(v.box.mr)]
    d = [b - a for a, b in zip(r["full"], r["clean"])]
    res.append([k] + [round(x, 4) for x in r["full"] + r["clean"] + d])
    summ.append(f"  {k:4s} mAP50 {r['full'][0]:.3f} -> {r['clean'][0]:.3f} ({d[0]:+.3f})   mAP50-95 {r['full'][1]:.3f} -> {r['clean'][1]:.3f} ({d[1]:+.3f})")
    print(summ[-1])
with open(out / "val_sensitivity.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "mAP50_full", "mAP50-95_full", "P_full", "R_full", "mAP50_clean", "mAP50-95_clean", "P_clean", "R_clean", "d_mAP50", "d_mAP50-95", "d_P", "d_R"])
    w.writerows(res)
open(out / "summary_val.txt", "w").write("\n".join(summ) + "\n")
