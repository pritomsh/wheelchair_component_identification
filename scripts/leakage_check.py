"""
leakage_check.py  -  data leakage check for the wheelchair dataset (YOLO format).

Answers Reviewer 2: are near-identical frames shared between training/validation and test,
how many, and how much do they change the reported performance?

USAGE
  1) Find duplicates (CPU only, ~1 minute):
       python leakage_check.py --data custom31.yaml --root /path/to/wheelchair31classes

  2) Open leakage_out/review_*.jpg. For each numbered pair marked "CANDIDATE", decide whether
     it is the same scene from essentially the same viewpoint. Write "yes" or "no" in the
     'confirmed' column of leakage_out/leakage_pairs.csv (identical frames are pre-filled "yes").

  3) Re-run with your decisions and the trained models to measure the effect on performance:
       python leakage_check.py --data custom31.yaml --root /path/to/wheelchair31classes \
           --reviewed leakage_out/leakage_pairs.csv \
           --models v8=best_v8.pt v9=best_v9.pt v10=best_v10.pt v11=best_v11.pt v12=best_v12.pt v26=best_v26.pt

HOW DUPLICATES ARE FOUND
  - MD5: byte-identical files.
  - Pixel correlation: every image is shrunk to 64x36 greyscale and compared with every other.
    This works across resolutions, so the same frame saved once at 416x234 and once at 1024x576
    is still found. Correlation >= 0.98 (or same MD5) = IDENTICAL FRAME.
  - Perceptual hash (pHash, 64 bits): a second, independent similarity measure.
  - Pairs that are not identical but have correlation >= 0.70 or pHash distance <= 12 are
    CANDIDATE near-duplicates (same scene, camera moved slightly) for manual review.

OUTPUTS (leakage_out/)
  summary.txt          numbers to quote in the paper and response letter
  leakage_pairs.csv    each test image, its closest train/val image, scores, tier, 'confirmed'
  review_01.jpg ...    numbered side-by-side pairs for manual review
  test_clean/          test set with leaked images removed (+ data_clean.yaml)
  sensitivity.csv      metrics on full vs leakage-free test set (only with --models)
"""
import argparse, csv, hashlib, re, shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------- helpers
def load_cfg(data, root):
    cfg = yaml.safe_load(open(data))
    if root:
        base = Path(root)
    else:
        base = Path(cfg.get("path", ""))
        if not base.is_absolute():
            base = Path(data).parent / base
        if not base.exists():
            base = Path(data).parent
    dirs = {s: (base / cfg[s]) for s in SPLITS}
    names = cfg["names"] if isinstance(cfg["names"], dict) else dict(enumerate(cfg["names"]))
    return cfg, base.resolve(), dirs, names


def list_images(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT and not p.name.startswith("._"))


def label_of(img):
    return img.parent.parent / "labels" / (img.stem + ".txt")


def family(name):
    """File-name family, e.g. 'vlcsnap', 'additional', 'additional-TIME'."""
    if re.search(r"\d{4}-\d{2}-\d{2}-\d{2}h\d{2}m\d{2}s", name):
        return name.split("-")[0] + "-TIME"
    return re.sub(r"[-_]?\d+$", "", Path(name).stem)


def seq_number(name):
    m = re.search(r"-(\d{3,})$", Path(name).stem)
    return int(m.group(1)) if m else None


def small_vec(p):
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def phash(p):
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8]
    return (d > np.median(d)).ravel().astype(np.uint8)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def tile(path, text, w=320, h=180):
    im = cv2.resize(cv2.imread(str(path)), (w, h))
    cv2.rectangle(im, (0, 0), (w, 18), (255, 255, 255), -1)
    cv2.putText(im, text[:52], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return im


def class_counts(imgs):
    c = Counter()
    for p in imgs:
        lf = label_of(p)
        if lf.exists():
            for line in open(lf):
                if line.strip():
                    c[int(line.split()[0])] += 1
    return c


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset yaml (train/val/test/names)")
    ap.add_argument("--root", default=None, help="dataset folder, if the yaml 'path' is from another machine")
    ap.add_argument("--identical", type=float, default=0.98, help="pixel correlation for an identical frame")
    ap.add_argument("--cand-corr", type=float, default=0.70, help="pixel correlation for a candidate near-duplicate")
    ap.add_argument("--cand-phash", type=int, default=12, help="pHash distance for a candidate near-duplicate")
    ap.add_argument("--reviewed", default=None, help="leakage_pairs.csv with the 'confirmed' column filled in")
    ap.add_argument("--models", nargs="*", default=[], help="label=weights.pt pairs for the performance check")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="leakage_out")
    args = ap.parse_args()

    cfg, base, dirs, names = load_cfg(args.data, args.root)
    out = Path(args.out); out.mkdir(exist_ok=True)
    imgs = {s: list_images(dirs[s]) for s in SPLITS}
    L = []
    say = lambda s="": (L.append(s), print(s))

    # ---- 1. inventory
    say("1. DATASET INVENTORY")
    for s in SPLITS:
        sizes = Counter(cv2.imread(str(p)).shape[1::-1] for p in imgs[s])
        fams = Counter(family(p.name) for p in imgs[s])
        unlabeled = [p.name for p in imgs[s] if not label_of(p).exists()]
        say(f"  {s:5s}: {len(imgs[s])} images | sizes {dict((f'{w}x{h}', n) for (w, h), n in sizes.items())}"
            f" | families {dict(fams)} | without label file: {len(unlabeled)} {unlabeled[:3]}")

    # ---- 2. sequence numbers (VLC snapshot counter = capture order)
    say("\n2. CAPTURE-ORDER ANALYSIS (files numbered in the order they were saved)")
    seq = defaultdict(lambda: defaultdict(list))
    for s in SPLITS:
        for p in imgs[s]:
            n = seq_number(p.name)
            if n is not None:
                seq[family(p.name)][s].append(n)
    for fam, by in seq.items():
        parts = [f"{s} {min(v)}-{max(v)} (n={len(v)})" for s, v in by.items()]
        say(f"  {fam}: " + "; ".join(parts))
        dev_nums = set(by.get("train", []) + by.get("val", []))
        te = by.get("test", [])
        if te and dev_nums:
            for w in (1, 3, 5):
                k = sum(any((t + d) in dev_nums for d in range(-w, w + 1) if d) for t in te)
                say(f"     test frames with a train/val frame within +/-{w} positions: {k}/{len(te)}")

    # ---- 3. similarity
    say("\n3. DUPLICATE DETECTION")
    feats = {s: np.array([small_vec(p) for p in imgs[s]]) for s in SPLITS}
    hashes = {s: np.array([phash(p) for p in imgs[s]]) for s in SPLITS}
    md5s = {s: [md5(p) for p in imgs[s]] for s in SPLITS}

    dev = imgs["train"] + imgs["val"]
    dev_split = ["train"] * len(imgs["train"]) + ["val"] * len(imgs["val"])
    Fd, Hd, Md = np.vstack([feats["train"], feats["val"]]), np.vstack([hashes["train"], hashes["val"]]), md5s["train"] + md5s["val"]
    Ft, Ht = feats["test"], hashes["test"]
    C = Ft @ Fd.T
    Dh = Ht @ (1 - Hd).T + (1 - Ht) @ Hd.T
    md5_dev = defaultdict(list)
    for j, m in enumerate(Md):
        md5_dev[m].append(j)

    rows = []
    for i, p in enumerate(imgs["test"]):
        j = int(C[i].argmax())
        same_md5 = bool(md5_dev.get(md5s["test"][i]))
        if same_md5:
            j = md5_dev[md5s["test"][i]][0]
        corr, ph = float(C[i, j]), int(Dh[i].min())
        if same_md5 or corr >= args.identical:
            tier = "IDENTICAL"
        elif corr >= args.cand_corr or ph <= args.cand_phash:
            tier = "CANDIDATE"
        else:
            tier = "distinct"
        rows.append(dict(test_image=p.name, closest_image=dev[j].name, closest_split=dev_split[j],
                         pixel_corr=round(corr, 3), phash_dist=ph, md5_match=same_md5, tier=tier,
                         confirmed="yes" if tier == "IDENTICAL" else ""))

    n_test = len(rows)
    ident = [r for r in rows if r["tier"] == "IDENTICAL"]
    cand = [r for r in rows if r["tier"] == "CANDIDATE"]
    say(f"  Test images: {n_test}")
    say(f"  IDENTICAL frame in train/val: {len(ident)} ({100 * len(ident) / n_test:.1f}%)"
        f"  [train {sum(r['closest_split'] == 'train' for r in ident)}, val {sum(r['closest_split'] == 'val' for r in ident)};"
        f" byte-identical files {sum(r['md5_match'] for r in ident)}]")
    pair_types = Counter(f"test {family(r['test_image'])} <-> {r['closest_split']} {family(r['closest_image'])}" for r in ident)
    for k, v in pair_types.most_common():
        say(f"     {v:3d}  {k}")
    say(f"  CANDIDATE near-duplicates for manual review: {len(cand)}")
    gap = [r["pixel_corr"] for r in rows if 0.85 <= r["pixel_corr"] < args.identical]
    say(f"  Test images with correlation between 0.85 and {args.identical}: {len(gap)}"
        " (0 means identical frames are clearly separated from the rest)")

    # within-split duplicates (information only)
    for s in ("train", "test"):
        Cs = feats[s] @ feats[s].T
        np.fill_diagonal(Cs, -1)
        say(f"  Within {s}: {(Cs.max(1) >= args.identical).sum()} images have an identical twin in the same split")
    Cv = feats["val"] @ feats["train"].T
    say(f"  Validation images with an identical frame in train: {(Cv.max(1) >= args.identical).sum()}/{len(imgs['val'])}")

    # ---- 4. review sheets + csv
    order = sorted(range(n_test), key=lambda i: (rows[i]["tier"] != "IDENTICAL", rows[i]["tier"] != "CANDIDATE", -rows[i]["pixel_corr"]))
    review = [i for i in order if rows[i]["tier"] != "distinct"]
    for n, i in enumerate(review, 1):
        rows[i]["pair_no"] = n
    test_by_name = {p.name: p for p in imgs["test"]}
    dev_by_name = {(sp, p.name): p for sp, p in zip(dev_split, dev)}
    per_page = 24
    for page in range(0, len(review), per_page):
        tiles = []
        for i in review[page:page + per_page]:
            r = rows[i]
            a = tile(test_by_name[r["test_image"]], f"#{r['pair_no']} {r['tier']} TEST {r['test_image']}")
            b = tile(dev_by_name[(r["closest_split"], r["closest_image"])],
                     f"r={r['pixel_corr']} pH={r['phash_dist']} {r['closest_split'].upper()} {r['closest_image']}")
            tiles.append(np.hstack([a, b, np.full((180, 10, 3), 255, np.uint8)]))
        while len(tiles) % 3:
            tiles.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)])
        cv2.imwrite(str(out / f"review_{page // per_page + 1:02d}.jpg"), sheet)

    if args.reviewed:  # take the user's decisions
        dec = {r["test_image"]: r.get("confirmed", "").strip().lower() for r in csv.DictReader(open(args.reviewed))}
        for r in rows:
            if r["tier"] != "IDENTICAL" and r["test_image"] in dec:
                r["confirmed"] = dec[r["test_image"]]

    fields = ["pair_no", "test_image", "closest_image", "closest_split", "pixel_corr", "phash_dist", "md5_match", "tier", "confirmed"]
    with open(out / "leakage_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i in order:
            w.writerow({k: rows[i].get(k, "") for k in fields})

    confirmed = {r["test_image"] for r in rows if r["confirmed"] == "yes"}
    unreviewed = sum(1 for r in rows if r["tier"] == "CANDIDATE" and r["confirmed"] == "")
    say(f"\n4. LEAKAGE-FREE TEST SET")
    say(f"  Removed: {len(confirmed)} test images ({100 * len(confirmed) / n_test:.1f}%) "
        f"= {len(ident)} identical + {len(confirmed) - len(ident)} confirmed near-duplicates")
    if unreviewed:
        say(f"  NOTE: {unreviewed} candidates not reviewed yet -> fill 'confirmed' in leakage_pairs.csv and re-run with --reviewed")
    clean = [p for p in imgs["test"] if p.name not in confirmed]
    ci, cl = out / "test_clean" / "images", out / "test_clean" / "labels"
    shutil.rmtree(out / "test_clean", ignore_errors=True)
    ci.mkdir(parents=True); cl.mkdir(parents=True)
    for p in clean:
        shutil.copy2(p, ci / p.name)
        if label_of(p).exists():
            shutil.copy2(label_of(p), cl / label_of(p).name)
    yaml.safe_dump({"path": str((out / "test_clean").resolve()), "train": "images", "val": "images",
                    "test": "images", "names": names}, open(out / "data_clean.yaml", "w"), sort_keys=False)
    yaml.safe_dump({"path": str(base), "train": cfg["train"], "val": cfg["val"], "test": cfg["test"],
                    "names": names}, open(out / "data_full.yaml", "w"), sort_keys=False)
    cf, cc = class_counts(imgs["test"]), class_counts(clean)
    say(f"  Leakage-free test set: {len(clean)} images; annotations {sum(cf.values())} -> {sum(cc.values())}")
    lost = [f"{names[k]} ({cf[k]}->{cc[k]})" for k in names if cf[k] and cc[k] < cf[k]]
    say("  Classes losing test annotations: " + (", ".join(lost) if lost else "none"))

    # ---- 5. performance on full vs leakage-free test set
    if args.models:
        from ultralytics import YOLO
        say("\n5. EFFECT ON PERFORMANCE (test split)")
        res_rows = []
        for item in args.models:
            label, path = item.split("=", 1)
            model, res = YOLO(path), {}
            for tag, y in (("full", out / "data_full.yaml"), ("clean", out / "data_clean.yaml")):
                m = model.val(data=str(y), split="test", imgsz=args.imgsz, plots=False, verbose=False,
                              project=str(out / "runs"), name=f"{label}_{tag}", exist_ok=True)
                res[tag] = [float(m.box.map50), float(m.box.map), float(m.box.mp), float(m.box.mr)]
            d = [b - a for a, b in zip(res["full"], res["clean"])]
            res_rows.append([label] + [round(x, 4) for x in res["full"] + res["clean"] + d])
            say(f"  {label:5s} mAP50 {res['full'][0]:.3f} -> {res['clean'][0]:.3f} ({d[0]:+.3f})   "
                f"mAP50-95 {res['full'][1]:.3f} -> {res['clean'][1]:.3f} ({d[1]:+.3f})")
        with open(out / "sensitivity.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "mAP50_full", "mAP50-95_full", "P_full", "R_full", "mAP50_clean", "mAP50-95_clean",
                        "P_clean", "R_clean", "d_mAP50", "d_mAP50-95", "d_P", "d_R"])
            w.writerows(res_rows)

    open(out / "summary.txt", "w").write("\n".join(L) + "\n")
    print(f"\nAll outputs in {out}/")


if __name__ == "__main__":
    main()
