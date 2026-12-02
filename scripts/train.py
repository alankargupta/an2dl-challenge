import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

from utils.data_utils import GalaxyDataset
from utils.metrics import weighted_f1, report
from models.model1 import build_model, NUM_CLASSES
from scripts.eval import evaluate


def get_device():
    if torch.cuda.is_available():
        return "cuda"   # Kaggle GPU
    if torch.backends.mps.is_available():
        return "mps"    # Mac
    return "cpu"


def train(cfg):
    d, t = cfg["data"], cfg["train"]
    device = get_device()
    use_amp = device == "cuda"  # mixed precision only on the Kaggle GPU
    splits_dir = os.path.join(d["root"], d["splits_dir"])
    img_dir = os.path.join(d["root"], d["train_img_dir"])
    test_dir = os.path.join(d["root"], d["test_img_dir"])

    train_df = pd.read_csv(os.path.join(splits_dir, "train_split.csv"))
    val_df = pd.read_csv(os.path.join(splits_dir, "val_split.csv"))

    # Optional pseudo-labels: confident test predictions used as extra training data
    pseudo_df = None
    if t.get("pseudo_csv"):
        pseudo_df = pd.read_csv(t["pseudo_csv"])
        n_max = t.get("pseudo_max", 4000)  # cap, otherwise epochs get much longer
        if len(pseudo_df) > n_max:
            pseudo_df = pseudo_df.sample(n_max, random_state=d["seed"])
        print(f"Using {len(pseudo_df)} pseudo-labeled test images")

    # Class weights: rare classes count more in the loss (computed on the real train split only)
    counts = torch.bincount(torch.tensor(train_df["label"].values), minlength=NUM_CLASSES)
    class_weights = (len(train_df) / (NUM_CLASSES * counts)).float().to(device)

    epochs = t["epochs"]
    if t["debug"]:
        train_df = train_df.sample(64, random_state=d["seed"])
        val_df = val_df.sample(32, random_state=d["seed"])
        if pseudo_df is not None:
            pseudo_df = pseudo_df.head(32)
        epochs = t["debug_epochs"]

    train_set = GalaxyDataset(train_df, img_dir, train=True)
    if pseudo_df is not None:
        # pseudo images live in the test folder, so they get their own dataset
        train_set = ConcatDataset([train_set, GalaxyDataset(pseudo_df, test_dir, train=True)])

    train_loader = DataLoader(train_set, batch_size=t["batch_size"], shuffle=True, num_workers=4)
    val_loader = DataLoader(GalaxyDataset(val_df, img_dir),
                            batch_size=t["batch_size"], num_workers=4)

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=t["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = os.path.join(cfg["output_dir"], "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_f1 = -1.0  # so the first epoch is always saved

    for epoch in range(1, epochs + 1):
        # --- train ---
        model.train()
        total_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} train", mininterval=30):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
        scheduler.step()

        # --- validate ---
        y_true, y_pred = evaluate(model, val_loader, device)
        f1 = weighted_f1(y_true, y_pred)
        print(f"Epoch {epoch}: loss {total_loss / len(train_loader):.4f}  val F1 {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_true, best_pred = y_true, y_pred
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best.pt"))
            print("  saved new best model")

    print(f"Best val weighted F1: {best_f1:.4f}")
    report(best_true, best_pred)