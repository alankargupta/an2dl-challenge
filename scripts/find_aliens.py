"""
Find aliens in the SPAGHETTI-1 training set.

Method (run it, review the sheets, edit the lists below, rerun):
  1. Embed every image with a pretrained ConvNeXt-V2 (cached after the first run).
  2. PU learning: known aliens = positives, everything else = unlabeled (treated as negative).
     A class-balanced logistic regression on the embeddings is scored OUT-OF-FOLD, so no image
     is scored by a model that was trained on it.
  3. An unsupervised anomaly score (kNN distance + Isolation Forest) runs alongside to catch
     alien types that none of your seeds resemble.
  4. Leave-one-out check: hide each known alien, see where it ranks. Tells you if the method works.
  5. Contact sheets: top PU candidates and top unsupervised candidates, known aliens excluded.

Review loop: look at the sheets, add confirmed aliens to CONFIRMED_IDS, confirmed non-aliens to
NOT_ALIEN_IDS, rerun. 3-4 rounds is usually enough.
"""
import os

import numpy as np
import pandas as pd
import timm
import torch
import yaml
from PIL import Image, ImageDraw
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Labels you maintain between rounds
# ----------------------------------------------------------------------------
# The 13 aliens Nico found by hand
SEED_IDS = [
    "train_00053", "train_00058", "train_00063", "train_00073", "train_00079",
    "train_00085", "train_00095", "train_00103", "train_00112", "train_00126",
    "train_00136", "train_00167", "train_00274",
]
CONFIRMED_IDS = ["train_00876", "train_02993", "train_02928", "train_04102", "train_04174", "train_03284", "train_04168", "train_01096", "train_01423", "train_03035", "train_00809", "train_02039", "train_03841", "train_01910", "train_02967", "train_03130", "train_00665", "train_00774", "train_03734", "train_03999", "train_01922", "train_01872", "train_01859", "train_01664", "train_03757", "train_02247", "train_01953", "train_01496", "train_02853", "train_04110", "train_00968", "train_01978", "train_02088", "train_03536", "train_00521", "train_02557", "train_00483", "train_01799", "train_01066", "train_01230", "train_01386", "train_00227", "train_00415", "train_00146", "train_03942", "train_00391", "train_00536", "train_03849", "train_02988", "train_03194", "train_03042", "train_01556", "train_02576", "train_01578", "train_03396", "train_01076", "train_02493", "train_03507", "train_02751", "train_02819", "train_01877", "train_02073", "train_01833", "train_00818", "train_00235", "train_00579", "train_02676", "train_00279", "train_01504", "train_03449", "train_01853", "train_02208", "train_03876", "train_00745", "train_03248", "train_01640", "train_03363", "train_02954", "train_03882", "train_00566", "train_03936", "train_02345", "train_02666", "train_03689", "train_02518", "train_02103", "train_00162", "train_01685", "train_00429", "train_00559", "train_03740", "train_02526", "train_03701", "train_02013", "train_00900", "train_02098", "train_02859", "train_02660", "train_02372", "train_02118", "train_01701", "train_04135", "train_01040", "train_03570", "train_03176", "train_01937", "train_03897", "train_02813", "train_01278", "train_02795", "train_01047", "train_03822", "train_02684", "train_01265", "train_03786", "train_01335", "train_02614", "train_03076", "train_02975", "train_01488", "train_01237", "train_03674", "train_02193", "train_03666", "train_00400", "train_00141", "train_00495", "train_00378", "train_00845", "train_02377", "train_02168", "train_02453", "train_01314", "train_02870", "train_01102", "train_03403", "train_00799", "train_03633", "train_04148", "train_04054", "train_00531", "train_02500", "train_03030", "train_02153", "train_02142", "train_01178", "train_01220", "train_00526", "train_03594", "train_01513", "train_03227", "train_00676", "train_02894", "train_00650", "train_01035", "train_03052", "train_01891", "train_03295", "train_01615", "train_00835", "train_02842", "train_02830", "train_00985", "train_00331", "train_03273", "train_00738", "train_04047", "train_02757", "train_03768", "train_02281", "train_02314", "train_00475", "train_01194", "train_02033", "train_01438", "train_03471", "train_01409", "train_00436", "train_04205", "train_02404", "train_00610", "train_03047", "train_04229", "train_03085", "train_01307", "train_02998", "train_04010", "train_03855", "train_01430", "train_03530", "train_02266", "train_02773", "train_03321", "train_01242"]   # aliens you confirmed from the sheets in earlier rounds
NOT_ALIEN_IDS = ["train_00356", "train_01174",  "train_03611",  "train_01427", "train_00345",  "train_00938" ]    # candidates you reviewed and rejected (get extra weight as negatives)

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
MODEL_NAME = "convnextv2_base.fcmae_ft_in22k_in1k"
RESIZE = 224          # fixed size so batches can be stacked; set None to keep native resolution
TOP_N = 200           # PU candidates on the contact sheets
ANOMALY_N = 100       # unsupervised candidates on their own sheets
PER_SHEET = 50        # 10 columns x 5 rows
THUMB = 128
LR_C = 0.05           # logistic regression regularisation (small = stronger, 13 positives is few)
NEG_WEIGHT_REVIEWED = 5.0
RUN_LOO_CHECK = True
SEED = 0


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------------------------------------------------------
# Embeddings
# ----------------------------------------------------------------------------
@torch.no_grad()
def embed(model, paths, device, batch_size=32):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    feats = []
    print("embed", paths)

    for i in range(0, len(paths), batch_size):
        imgs = []
        for p in paths[i:i + batch_size]:
            im = Image.open(p).convert("RGB")
            if RESIZE:
                im = im.resize((RESIZE, RESIZE), Image.BILINEAR)
            imgs.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255)
        x = (torch.stack(imgs) - mean) / std
        f = model(x.to(device)).float().cpu()
        feats.append(torch.nn.functional.normalize(f, dim=1))
        print(f"embedding {min(i + batch_size, len(paths))}/{len(paths)}", end="\r")
    print()
    return torch.cat(feats)


def get_features(paths, out_dir):
    cache = os.path.join("/kaggle/input/models/alankargupta22/first-alien/pytorch/default/1", f"feats_{MODEL_NAME.split('.')[0]}_{RESIZE}.pt")
    if os.path.exists(cache):
        feats = torch.load(cache)
        if len(feats) == len(paths):
            print("loaded cached embeddings", cache)
            return feats
    device = get_device()
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(device).eval()
    print("feat", paths[1])
    feats = embed(model, paths, device)
    torch.save(feats, cache)
    return feats


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def fit_lr(X, y, w=None):
    return LogisticRegression(C=LR_C, class_weight="balanced", max_iter=3000).fit(X, y, sample_weight=w)


def pu_scores(X, pos_idx, reviewed_neg_idx):
    """Out-of-fold probability of 'alien' for every image."""
    n = len(X)
    y = np.zeros(n, dtype=int)
    y[pos_idx] = 1
    w = np.ones(n)
    w[reviewed_neg_idx] = NEG_WEIGHT_REVIEWED
    score = np.zeros(n)
    k = max(2, min(5, len(pos_idx)))
    for tr, te in StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED).split(X, y):
        score[te] = fit_lr(X[tr], y[tr], w[tr]).predict_proba(X[te])[:, 1]
    return score


def anomaly_scores(feats):
    """Unsupervised: rank-average of kNN distance and Isolation Forest on PCA-reduced embeddings."""
    Z = PCA(n_components=min(50, feats.shape[1], feats.shape[0] - 1), random_state=SEED).fit_transform(feats)
    knn = NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z)[0][:, 1:].mean(axis=1)   # skip self
    iso = -IsolationForest(n_estimators=300, random_state=SEED).fit(Z).score_samples(Z)
    return (rankdata(knn) + rankdata(iso)) / (2 * len(Z))


def leave_one_out_check(X, pos_idx, reviewed_neg_idx):
    """Hide one known alien (plus 20% of the other images), train on the rest, rank the hidden alien
    among the hidden images. Rank percentile near 0 = found near the top = method generalises."""
    n = len(X)
    pos_idx = np.array(pos_idx)
    others = np.setdiff1d(np.arange(n), pos_idx)
    pcts = []
    for hidden in pos_idx:
        _, test_neg = train_test_split(others, test_size=0.2, random_state=SEED)
        test = np.concatenate([[hidden], test_neg])
        train = np.setdiff1d(np.arange(n), test)
        y = np.isin(train, np.setdiff1d(pos_idx, [hidden])).astype(int)
        w = np.where(np.isin(train, reviewed_neg_idx), NEG_WEIGHT_REVIEWED, 1.0)
        p = fit_lr(X[train], y, w).predict_proba(X[test])[:, 1]
        rank = (p > p[0]).sum() + 1
        pcts.append(100 * rank / len(test))
    print("\nLeave-one-out: where each hidden alien ranks (percent from the top, lower is better)")
    print("  " + "  ".join(f"{p:.1f}" for p in pcts))
    print(f"  median {np.median(pcts):.1f}%   mean {np.mean(pcts):.1f}%   "
          f"found in top 5%: {sum(p <= 5 for p in pcts)}/{len(pcts)}\n")


# ----------------------------------------------------------------------------
# Contact sheets
# ----------------------------------------------------------------------------
def make_sheets(df, img_dir, out_dir, ext, score_col, prefix):
    cols, rows = 10, PER_SHEET // 10
    for s in range(0, len(df), PER_SHEET):
        chunk = df.iloc[s:s + PER_SHEET]
        sheet = Image.new("RGB", (cols * THUMB, rows * (THUMB + 16)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, (_, r) in enumerate(chunk.iterrows()):
            x, y = (k % cols) * THUMB, (k // cols) * (THUMB + 16)
            img = Image.open(os.path.join(img_dir, r["id"] + ext)).convert("RGB")
            sheet.paste(img.resize((THUMB, THUMB)), (x, y))
            draw.text((x + 2, y + THUMB + 2), f"{r['id'].replace('train_', '')} {r[score_col]:.2f}", fill="black")
        path = os.path.join(out_dir, f"{prefix}_{s // PER_SHEET + 1}.png")
        sheet.save(path)
        print("saved", path)


# ----------------------------------------------------------------------------
def find_aliens(cfg):
   
    d = cfg["data"]
    print(d)
    ext = ".png"
    img_dir = os.path.join(d["root"], d["train_img_dir"])
    print(d["root"],"hell",d["train_img_dir"])
    print(os.path)
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(d["root"], d["train_csv"]))
    paths = [os.path.join(img_dir, i + ext) for i in df["id"]]
    print("*****", paths[1])

    feats = get_features(paths, out_dir)
    X = StandardScaler().fit_transform(feats.numpy())

    known = sorted(set(SEED_IDS) | set(CONFIRMED_IDS))
    pos_idx = df.index[df["id"].isin(known)].tolist()
    neg_idx = df.index[df["id"].isin(NOT_ALIEN_IDS)].tolist()
    print(f"{len(pos_idx)} known aliens, {len(neg_idx)} reviewed non-aliens, {len(df)} images total")

    if RUN_LOO_CHECK and len(pos_idx) >= 3:
        leave_one_out_check(X, pos_idx, neg_idx)

    df["pu_score"] = pu_scores(X, pos_idx, neg_idx)
    df["anomaly_score"] = anomaly_scores(feats.numpy())
    df["known_alien"] = df["id"].isin(known)
    df["reviewed_not_alien"] = df["id"].isin(NOT_ALIEN_IDS)

    df = df.sort_values("pu_score", ascending=False).reset_index(drop=True)
    df.to_csv(os.path.join(out_dir, "alien_candidates.csv"), index=False)

    # Don't waste review time on aliens you already know or candidates you already rejected
    todo = df[~df["known_alien"] & ~df["reviewed_not_alien"]]

    pu_top = todo.sort_values("pu_score", ascending=False).head(TOP_N)
    make_sheets(pu_top, img_dir, out_dir, ext, "pu_score", "aliens_sheet")

    anom_top = (todo[~todo["id"].isin(pu_top["id"])]
                .sort_values("anomaly_score", ascending=False).head(ANOMALY_N))
    make_sheets(anom_top, img_dir, out_dir, ext, "anomaly_score", "anomaly_sheet")

    print("\nNext: open the sheets, add confirmed aliens to CONFIRMED_IDS and rejected ones to NOT_ALIEN_IDS, rerun.")


if __name__ == "__main__":
    main()
