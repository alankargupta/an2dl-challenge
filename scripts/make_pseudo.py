# Turns confident test predictions into extra training data (pseudo-labels).
# Needs submissions/probs.csv from predict(cfg). Writes <output_dir>/pseudo.csv.

import os
import pandas as pd

THRESHOLD = 0.95  # only keep predictions the model is at least this sure about


def make_pseudo(cfg, threshold=THRESHOLD):
    probs = pd.read_csv(os.path.join(cfg["output_dir"], "submissions", "probs.csv"))
    p = probs.drop(columns="id")

    confidence = p.max(axis=1)
    label = p.values.argmax(axis=1)
    keep = confidence >= threshold

    pseudo = pd.DataFrame({"id": probs["id"][keep], "label": label[keep]})
    out_path = os.path.join(cfg["output_dir"], "pseudo.csv")
    pseudo.to_csv(out_path, index=False)

    print(f"Kept {len(pseudo)} of {len(probs)} test images (confidence >= {threshold})")
    print(pseudo["label"].value_counts().sort_index())
    return out_path