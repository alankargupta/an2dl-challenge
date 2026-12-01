import os

import pandas as pd
import torch

from torch.utils.data import DataLoader
from tqdm import tqdm
from timm.data import resolve_model_data_config
from utils.data_utils import GalaxyDataset, EXT, get_transforms
from utils.model_utils import build_model
from scripts.train import get_device

def predict(cfg):
    d = cfg["data"]
    t = cfg["train"]

    device = get_device()

    test_dir = os.path.join(d["root"], d["test_img_dir"])

    # Retrieve test image IDs
    ids = sorted(f[:-len(EXT)]
        for f in os.listdir(test_dir)
        if f.endswith(EXT)
    )

    # Debug mode
    if t["debug"]:
        ids = ids[:64]

    # Build the selected model
    model = build_model(model_name=cfg["model"]["name"], pretrained=False)

    # Load the best checkpoint
    ckpt = os.path.join(cfg["output_dir"], "checkpoints", "best.pt")

    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))

    model = model.to(device)
    model.eval()

    # Retrieve model-specific preprocessing
    data_config = resolve_model_data_config(model)

    test_transform = get_transforms(train=False, data_config=data_config)

    # Create test dataset
    test_dataset = GalaxyDataset(df=pd.DataFrame({"id": ids}), img_dir=test_dir, transform=test_transform)

    # Create DataLoader
    loader = DataLoader(test_dataset, batch_size=t["batch_size"], shuffle=False, num_workers=2, pin_memory=(device == "cuda"))

    all_ids = []
    all_preds = []

    # Inference
    with torch.inference_mode():
        for imgs, batch_ids in tqdm(loader, desc="Predict"):
            imgs = imgs.to(device, non_blocking=(device == "cuda"))
            logits = model(imgs)
            predictions = logits.argmax(dim=1)
            all_preds.extend(predictions.cpu().tolist())
            all_ids.extend(list(batch_ids))

    # Validate predictions
    assert len(all_ids) == len(ids)
    assert len(all_preds) == len(ids)
    assert len(set(all_ids)) == len(ids)
    assert all(0 <= p < 10 for p in all_preds)

    # Create output directory
    out_dir = os.path.join(cfg["output_dir"], "submissions")

    os.makedirs(out_dir, exist_ok=True)

    filename = (
        "submission_debug.csv"
        if t["debug"]
        else "submission.csv"
    )

    out_path = os.path.join(out_dir, filename)

    # Save submission
    submission = pd.DataFrame({"id": all_ids, "label": all_preds})

    submission.to_csv(out_path, index=False)

    print(f"Saved {len(all_ids)} predictions " f"to {out_path}")
