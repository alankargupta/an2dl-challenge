import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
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
    splits_dir = os.path.join(d["root"], d["splits_dir"])
    img_dir = os.path.join(d["root"], d["train_img_dir"])

    train_df = pd.read_csv(os.path.join(splits_dir, "train_split.csv"))
    val_df = pd.read_csv(os.path.join(splits_dir, "val_split.csv"))

    # Class weights: rare classes count more in the loss (computed on the full train split)
    counts = torch.bincount(torch.tensor(train_df["label"].values), minlength=NUM_CLASSES)
    #class_weights = (len(train_df) / (NUM_CLASSES * counts)).float().to(device)

    #use less aggressive class weights to avoid overfitting on rare classes
    class_weights = torch.sqrt(len(train_df) / (NUM_CLASSES * counts))

    class_weights = class_weights / class_weights.mean()

    class_weights = class_weights.to(device)    
    epochs = t["epochs"]
    if t["debug"]:
        train_df = train_df.sample(64, random_state=d["seed"])
        val_df = val_df.sample(32, random_state=d["seed"])
        epochs = t["debug_epochs"]

    train_loader = DataLoader(GalaxyDataset(train_df, img_dir, train=True),
                              batch_size=t["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(GalaxyDataset(val_df, img_dir),
                            batch_size=t["batch_size"], num_workers=0)

    model = build_model().to(device)
    
    # Different learning rates for backbone and classifier
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for name, p in model.named_parameters()
                        if not name.startswith("classifier.")],
                "lr": 1e-5  # Smaller LR: preserve pretrained features
            },
            {
                "params": model.classifier.parameters(),
                "lr": 1e-4  # Higher LR: train the new classifier faster
            }
        ],
        weight_decay=0.05
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=t["label_smoothing"]
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_dir = os.path.join(cfg["output_dir"], "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_f1 = -1.0  # so the first epoch is always saved

    for epoch in range(1, epochs + 1):
        # --- train ---
        model.train()
        total_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} train"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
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