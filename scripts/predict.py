import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.data_utils import GalaxyDataset, EXT
from models.model1 import build_model
from scripts.train import get_device


def predict(cfg):
    d = cfg["data"]
    device = get_device()
    test_dir = os.path.join(d["root"], d["test_img_dir"])

    # The test set has no CSV, so we build the id list from the file names
    ids = sorted(f[:-len(EXT)] for f in os.listdir(test_dir) if f.endswith(EXT))
    if cfg["train"]["debug"]:
        ids = ids[:64]  # only 2 batches when testing on the local machine
    loader = DataLoader(GalaxyDataset(pd.DataFrame({"id": ids}), test_dir),
                        batch_size=cfg["train"]["batch_size"], num_workers=2)

    model = build_model(pretrained=False)
    ckpt = os.path.join(cfg["output_dir"], "checkpoints", "best.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()

    all_ids, all_preds = [], []
    with torch.no_grad():
        for imgs, batch_ids in tqdm(loader, desc="Predict"):
            all_preds += model(imgs.to(device)).argmax(dim=1).cpu().tolist()
            all_ids += list(batch_ids)

    out_dir = os.path.join(cfg["output_dir"], "submissions")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "submission.csv")
    pd.DataFrame({"id": all_ids, "label": all_preds}).to_csv(out_path, index=False)
    print(f"Saved {len(all_ids)} predictions to {out_path}")