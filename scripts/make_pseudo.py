# Turns confident test predictions into extra training data (pseudo-labels).
# Needs submissions/probs.csv from predict(cfg). Writes <output_dir>/pseudo.csv.
# Balanced: per class, keep the most confident images, in the same
# class proportions as train.csv (instead of one global threshold).

import os
import pandas as pd

N_TOTAL = 4000      # total pseudo images (= pseudo_max in train.py)
MIN_CONF = 0.50     # never keep images the model is less sure about than this


def make_pseudo(cfg, n_total=N_TOTAL, min_conf=MIN_CONF):
    d = cfg["data"]
    probs = pd.read_csv(os.path.join(cfg["output_dir"], "submissions", "probs.csv"))
    p = probs.drop(columns="id")

    df = pd.DataFrame({
        "id": probs["id"],
        "label": p.values.argmax(axis=1),
        "conf": p.max(axis=1),
    })
    df = df[df["conf"] >= min_conf]

    # class proportions of the real training data
    train = pd.read_csv(os.path.join(d["root"], d["train_csv"]))
    share = train["label"].value_counts(normalize=True)

    parts = []
    for c, s in share.items():
        n_c = int(round(s * n_total))
        top = df[df["label"] == c].nlargest(n_c, "conf")   # most confident first
        parts.append(top)
    pseudo = pd.concat(parts)[["id", "label"]]

    out_path = os.path.join(cfg["output_dir"], "pseudo.csv")
    pseudo.to_csv(out_path, index=False)

    print(f"Kept {len(pseudo)} of {len(probs)} test images (balanced, conf >= {min_conf})")
    print(pseudo["label"].value_counts().sort_index())
    return out_path