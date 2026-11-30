# This Code is for splitting the train dataset into 80/20
# It needs to be run once before the training process and is not called during the execution of the code
# to ensure all team mates use the same split and we have comparable results testing different models
# Run it with: python -m utils.split_utils

import os
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def make_split(cfg):
    d = cfg["data"]
    df = pd.read_csv(os.path.join(d["root"], d["train_csv"]))
    splits_dir = os.path.join(d["root"], d["splits_dir"])

    # Drop the alien images, if we have a list of them
    removed_path = os.path.join(splits_dir, "removed_ids.csv")
    if os.path.exists(removed_path):
        removed = pd.read_csv(removed_path)["id"]
        df = df[~df["id"].isin(removed)]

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


if __name__ == "__main__":
    with open("config/config.yaml") as f:
        make_split(yaml.safe_load(f))