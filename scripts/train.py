import os
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from utils.data_utils import GalaxyDataset
from utils.metrics import weighted_f1, report
from scripts.eval import evaluate
from models.model1 import build_model, param_groups, NUM_CLASSES




def get_device():
    if torch.cuda.is_available():
        return "cuda"   # Kaggle GPU
    if torch.backends.mps.is_available():
        return "mps"    # Mac
    return "cpu"


def load_split(cfg):
    # fold = None -> the fixed 80/20 split, saved as best.pt
    # fold = k    -> fold k of folds.csv is validation, the other 4 folds are training
    d, t = cfg["data"], cfg["train"]
    splits_dir = os.path.join(d["root"], d["splits_dir"])
    fold = t.get("fold")                       # was hard-coded to None
    if fold is None:
        train_df = pd.read_csv(os.path.join(splits_dir, "train_split.csv"))
        val_df = pd.read_csv(os.path.join(splits_dir, "val_split.csv"))
        return train_df, val_df, "best.pt"
    folds = pd.read_csv(os.path.join(splits_dir, "folds.csv"))
    prefix = "pl_" if t.get("pseudo_csv") else ""     # pseudo-label models get their own file names
    return folds[folds["fold"] != fold], folds[folds["fold"] == fold], f"{prefix}fold{fold}.pt"


def train(cfg):
    d, t = cfg["data"], cfg["train"]
    device = get_device()
    use_amp = device == "cuda"  # mixed precision only on the Kaggle GPU
    img_dir = os.path.join(d["root"], d["train_img_dir"])

    train_df, val_df, ckpt_name = load_split(cfg)
    print(f"Training {ckpt_name}: train {len(train_df)}  val {len(val_df)}")

    # Class weights: rare classes count more in the loss (computed on the full train split)
    counts = torch.bincount(torch.tensor(train_df["label"].values), minlength=NUM_CLASSES).clamp(min=1)
    class_weights = ((len(train_df) / (NUM_CLASSES * counts)) ** 0.5).float().to(device)

    epochs = t["epochs"]
    if t["debug"]:
        train_df = train_df.sample(64, random_state=d["seed"])
        val_df = val_df.sample(32, random_state=d["seed"])
        epochs = t["debug_epochs"]

    train_ds = GalaxyDataset(train_df, img_dir, train=True)
    if t.get("pseudo_csv"):
            pseudo_df = pd.read_csv(t["pseudo_csv"], dtype={"id": str})
            test_dir = os.path.join(d["root"], d["test_img_dir"])
            train_ds = ConcatDataset([train_ds, GalaxyDataset(pseudo_df, test_dir, train=True)])
            print(f"+ {len(pseudo_df)} pseudo-labelled test images")
    train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True, num_workers=4)
    val_loader = DataLoader(GalaxyDataset(val_df, img_dir),
                            batch_size=t["batch_size"], num_workers=4)

    model = build_model().to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(t["ema_decay"]), use_buffers=True)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=t["label_smoothing"])

    optimizer = torch.optim.AdamW(param_groups(
        model, t["head_lr"], t["backbone_lr"], t["layer_decay"], t["weight_decay"]))
    wu = min(t["warmup_epochs"], max(epochs - 1, 1))
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=wu)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - wu, 1))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[wu])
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
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update_parameters(model) # update the EMA weights after every step
            total_loss += loss.item()
        scheduler.step()

        # --- validate (raw model only printed for comparison, the EMA model decides what is saved) ---
        y_true, raw_pred = evaluate(model, val_loader, device)
        _, ema_pred = evaluate(ema.module, val_loader, device)
        raw_f1, ema_f1 = weighted_f1(y_true, raw_pred), weighted_f1(y_true, ema_pred)
        print(f"Epoch {epoch}: loss {total_loss / len(train_loader):.4f}  "
            f"val F1 raw {raw_f1:.4f}  EMA {ema_f1:.4f}")

        f1, y_pred, src = (raw_f1, raw_pred, model) if raw_f1 >= ema_f1 else (ema_f1, ema_pred, ema.module)
        if f1 > best_f1:
            best_f1, best_true, best_pred = f1, y_true, y_pred
            torch.save(src.state_dict(), os.path.join(ckpt_dir, ckpt_name))
            print(f"  saved new best to {ckpt_name} ({'raw' if src is model else 'EMA'})")

    print(f"Best val weighted F1 (EMA, {ckpt_name}): {best_f1:.4f}")
    report(best_true, best_pred)
