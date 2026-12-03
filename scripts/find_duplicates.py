"""
Find near-duplicate images (e.g. brightened copies, possibly flipped/rotated) and report label conflicts.

How it works:
  Each image -> small grayscale thumbnail -> subtract its own mean, divide by its own norm.
  The dot product of two such vectors is the Pearson correlation, which is unchanged by any brightness/contrast
  change of the form a*x + b. To also catch flipped/rotated copies, every image is compared in all 8 orientations.
  Pairs above CORR_THRESH are reported, with their labels, so you can see which duplicates disagree.

Outputs (in output_dir):
  duplicate_pairs.csv     every pair with correlation, brightness ratio, labels, same_label
  duplicate_groups.csv    connected groups of duplicates (use as `groups` for GroupKFold!)
  duplicates_sheet_*.png  side-by-side pairs, label conflicts first, for a quick visual check
"""
import os

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw

LABEL_COL = "label"      # name of the label column in your train csv; change if different
SMALL = 32               # thumbnail size used for matching
CORR_THRESH = 0.95       # lower to ~0.9 if the brightening is non-linear (gamma, clipping)
PAIRS_PER_SHEET = 20
THUMB = 160


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_small(path):
    im = Image.open(path).convert("L").resize((SMALL, SMALL), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def normalise(v):
    v = v - v.mean(axis=1, keepdims=True)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)


def orientations(imgs):
    """All 8 flips/rotations of a stack of (N, H, W) images."""
    out = []
    for k in range(4):
        r = np.rot90(imgs, k, axes=(1, 2))
        out += [r, r[:, :, ::-1]]
    return out


def find_pairs(imgs, dev):
    n = len(imgs)
    base = torch.from_numpy(normalise(imgs.reshape(n, -1))).to(dev)
    best = {}                                    # (i, j) with i < j -> best correlation over orientations
    for oi, o in enumerate(orientations(imgs)):
        q = torch.from_numpy(normalise(np.ascontiguousarray(o).reshape(n, -1))).to(dev)
        for s in range(0, n, 1024):
            sim = q[s:s + 1024] @ base.T         # (chunk, n) Pearson correlations
            rows = torch.arange(s, min(s + 1024, n), device=dev)
            sim[torch.arange(len(rows)), rows] = -1       # ignore self-match
            ii, jj = torch.where(sim > CORR_THRESH)
            for a, b in zip(ii.tolist(), jj.tolist()):
                i, j = s + a, b
                key = (min(i, j), max(i, j))
                best[key] = max(best.get(key, -1), float(sim[a, b]))
    return best


def groups_from_pairs(n, pairs):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        parent[find(i)] = find(j)
    return [find(i) for i in range(n)]


def make_sheets(pairs_df, img_dir, out_dir, ext):
    for s in range(0, len(pairs_df), PAIRS_PER_SHEET):
        chunk = pairs_df.iloc[s:s + PAIRS_PER_SHEET]
        cols = 2
        rows = int(np.ceil(len(chunk) / cols))
        cell_w, cell_h = THUMB * 2 + 10, THUMB + 18
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
        draw = ImageDraw.Draw(sheet)
        for k, (_, r) in enumerate(chunk.iterrows()):
            x, y = (k % cols) * cell_w, (k // cols) * cell_h
            for m, key in enumerate(("id_a", "id_b")):
                im = Image.open(os.path.join(img_dir, r[key] + ext)).convert("RGB").resize((THUMB, THUMB))
                sheet.paste(im, (x + m * (THUMB + 10), y))
            color = "red" if not r["same_label"] else "black"
            draw.text((x + 2, y + THUMB + 2),
                      f"{r['id_a'][-5:]} [{r['label_a']}]  vs  {r['id_b'][-5:]} [{r['label_b']}]  r={r['corr']:.3f}",
                      fill=color)
        path = os.path.join(out_dir, f"duplicates_sheet_{s // PAIRS_PER_SHEET + 1}.png")
        sheet.save(path)
        print("saved", path)


def find_duplicates():
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    ext = ".png"
    img_dir = os.path.join(d["root"], d["train_img_dir"])
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(d["root"], d["train_csv"]))
    imgs = np.stack([load_small(os.path.join(img_dir, i + ext)) for i in df["id"]])
    print(f"{len(df)} images loaded")

    best = find_pairs(imgs, device())
    rows = []
    for (i, j), c in best.items():
        rows.append({
            "id_a": df["id"][i], "id_b": df["id"][j], "corr": c,
            "brightness_ratio": float(imgs[i].mean() / (imgs[j].mean() + 1e-8)),
            "label_a": df[LABEL_COL][i], "label_b": df[LABEL_COL][j],
            "same_label": df[LABEL_COL][i] == df[LABEL_COL][j],
        })
    pairs = pd.DataFrame(rows)
    if pairs.empty:
        print(f"No pairs above correlation {CORR_THRESH}. Try lowering CORR_THRESH.")
        return
    pairs = pairs.sort_values(["same_label", "corr"], ascending=[True, False]).reset_index(drop=True)
    pairs.to_csv(os.path.join(out_dir, "duplicate_pairs.csv"), index=False)

    gid = groups_from_pairs(len(df), [(df.index[df["id"] == a][0], df.index[df["id"] == b][0])
                                      for a, b in zip(pairs["id_a"], pairs["id_b"])])
    df["group"] = gid
    sizes = df["group"].map(df["group"].value_counts())
    df[sizes > 1].sort_values("group").to_csv(os.path.join(out_dir, "duplicate_groups.csv"), index=False)

    n_conflict = int((~pairs["same_label"]).sum())
    print(f"\n{len(pairs)} duplicate pairs, {n_conflict} with DIFFERENT labels")
    print(f"{int((sizes > 1).sum())} images belong to a duplicate group "
          f"({100 * (sizes > 1).mean():.1f}% of the training set)")

    make_sheets(pairs.head(100), img_dir, out_dir, ext)


if __name__ == "__main__":
    main()
