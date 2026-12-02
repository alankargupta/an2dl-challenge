import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.data_utils import GalaxyDataset, EXT
from models.model1 import build_model
from scripts.train import get_device


def predict_tta(model, imgs):
    # Average the class probabilities over 8 orientations (4 rotations x with/without flip)
    probs = 0
    for flip in (False, True):
        x = torch.flip(imgs, dims=[3]) if flip else imgs
        for k in range(4):
            probs = probs + model(torch.rot90(x, k, dims=[2, 3])).softmax(dim=1)
    return probs / 8


def predict(cfg):
    d = cfg["data"]
    device = get_device()
    use_amp = device == "cuda"
    test_dir = os.path.join(d["root"], d["test_img_dir"])

    # The test set has no CSV, so we build the id list from the file names
    ids = sorted(f[:-len(EXT)] for f in os.listdir(test_dir) if f.endswith(EXT))
    if cfg["train"]["debug"]:
        ids = ids[:64]  # only 2 batches when testing on the local machine
    loader = DataLoader(GalaxyDataset(pd.DataFrame({"id": ids}), test_dir),
                        batch_size=cfg["train"]["batch_size"], num_workers=4)

    model = build_model(pretrained=False)
    ckpt = os.path.join(cfg["output_dir"], "checkpoints", "best.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()

    all_ids, all_preds = [], []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        for imgs, batch_ids in tqdm(loader, desc="Predict (TTA)", mininterval=30):
            all_preds += predict_tta(model, imgs.to(device)).argmax(dim=1).cpu().tolist()
            all_ids += list(batch_ids)

    out_dir = os.path.join(cfg["output_dir"], "submissions")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "submission.csv")
    pd.DataFrame({"id": all_ids, "label": all_preds}).to_csv(out_path, index=False)
    print(f"Saved {len(all_ids)} predictions to {out_path}")