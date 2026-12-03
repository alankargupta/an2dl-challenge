# This code splits the train dataset, once, before training:
#   1. make_split: one fixed 80/20 split (train_split.csv / val_split.csv), used by normal runs
#   2. make_folds: 5 stratified folds (folds.csv), used by k-fold runs (cfg["train"]["fold"] = 0..4)
# It is not called during training, so all team mates use exactly the same splits.
# Run it with: python -m utils.split_utils

import os
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split, StratifiedKFold

N_FOLDS = 5


def load_clean_train(cfg):
    # train.csv without the alien images (if we have a list of them)
    d = cfg["data"]
    df = pd.read_csv(os.path.join(d["root"], d["train_csv"]))
    removed_path = os.path.join(d["root"], d["splits_dir"], "removed_ids.csv")
    if os.path.exists(removed_path):
        removed = pd.read_csv(removed_path)["id"]
        df = df[~df["id"].isin(removed)]
    return df.reset_index(drop=True)


def make_split(cfg):
    d = cfg["data"]
    splits_dir = os.path.join(d["root"], d["splits_dir"])
    df = load_clean_train(cfg)

    train_df, val_df = train_test_split(
        df,
        test_size=d["val_fraction"],
        stratify=df["label"],
        random_state=d["seed"],
    )

    os.makedirs(splits_dir, exist_ok=True)
    train_df.to_csv(os.path.join(splits_dir, "train_split.csv"), index=False)
    val_df.to_csv(os.path.join(splits_dir, "val_split.csv"), index=False)
    print(f"train: {len(train_df)}  val: {len(val_df)}")


def make_folds(cfg):
    # Every image gets a fold number 0..4. For fold k: val = images with fold k, train = all others.
    # Stratified = every fold has the same class proportions as the full dataset.
    d = cfg["data"]
    splits_dir = os.path.join(d["root"], d["splits_dir"])
    df = load_clean_train(cfg)

    df["fold"] = -1
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=d["seed"])
    for k, (_, val_idx) in enumerate(skf.split(df, df["label"])):
        df.loc[val_idx, "fold"] = k

    os.makedirs(splits_dir, exist_ok=True)
    df.to_csv(os.path.join(splits_dir, "folds.csv"), index=False)
    print("images per fold:", df["fold"].value_counts().sort_index().tolist())


if __name__ == "__main__":
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)
    make_split(cfg)
    make_folds(cfg)
