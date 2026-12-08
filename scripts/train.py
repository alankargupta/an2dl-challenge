import os
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.data_utils import GalaxyDataset
from utils.metrics import weighted_f1, report
from scripts.eval import evaluate
# from models.model1 import build_model, param_groups, NUM_CLASSES
from models.model_dual import build_model, param_groups, NUM_CLASSES   # was models.model1

EMA_DECAY = 0.998  # EMA weights = average over roughly the last 1 / (1 - 0.998) = 500 steps (~5 epochs)


def get_device():
    if torch.cuda.is_available():
        return "cuda"   # Kaggle GPU
    if torch.backends.mps.is_available():
        return "mps"    # Mac
    return "cpu"


def load_split(cfg):
    # fold = None -> the fixed 80/20 split, saved as best.pt (same as before)
    # fold = k    -> fold k of folds.csv is validation, the other 4 folds are training, saved as fold{k}.pt
    d = cfg["data"]
    splits_dir = os.path.join(d["root"], d["splits_dir"])
    fold = None
    if fold is None:
        train_df = pd.read_csv(os.path.join(splits_dir, "train_split.csv"))
        val_df = pd.read_csv(os.path.join(splits_dir, "val_split.csv"))
        return train_df, val_df, "best.pt"
    folds = pd.read_csv(os.path.join(splits_dir, "folds.csv"))
    train_df = folds[folds["fold"] != fold]
    val_df = folds[folds["fold"] == fold]
    return train_df, val_df, f"fold{fold}.pt"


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

    train_loader = DataLoader(GalaxyDataset(train_df, img_dir, train=True),
                              batch_size=t["batch_size"], shuffle=True, num_workers=4)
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
