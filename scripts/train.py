import os
import pandas as pd
import torch
import torch.nn as nn
import time

from torch.utils.data import DataLoader
from tqdm import tqdm
from timm.data import resolve_model_data_config
from utils.data_utils import GalaxyDataset, get_transforms
from utils.metrics import weighted_f1, report
from utils.model_utils import build_model, NUM_CLASSES
from scripts.eval import evaluate
from sklearn.metrics import accuracy_score, f1_score
from utils.plot_utils import save_training_plots

best_f1 = -1.0
history = []

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def train(cfg):
    d = cfg["data"]
    t = cfg["train"]
    m = cfg["model"]

    device = get_device()

    print(f"Device: {device}")
    print(f"Model: {m['name']}")

    # Reproducibility
    torch.manual_seed(d["seed"])

    if device == "cuda":
        torch.cuda.manual_seed_all(d["seed"])

    # Dataset paths
    splits_dir = os.path.join(d["root"], d["splits_dir"])
    img_dir = os.path.join(d["root"], d["train_img_dir"])

    # Load dataset splits
    train_df = pd.read_csv(os.path.join(splits_dir, "train_split.csv"))

    val_df = pd.read_csv(os.path.join(splits_dir, "val_split.csv"))

    # Remove identified noise images
    removed_path = os.path.join(d["root"], "removed_ids.csv")

    if os.path.isfile(removed_path):
        removed_df = pd.read_csv(removed_path, dtype={"id": str})
        removed_ids = set(removed_df["id"].dropna().str.strip().str.replace(r"\.png$", "", regex=True))
        train_before = len(train_df)
        val_before = len(val_df)
        train_df = train_df[~train_df["id"].isin(removed_ids)].reset_index(drop=True)
        val_df = val_df[~val_df["id"].isin(removed_ids)].reset_index(drop=True)
        print(f"Noise IDs: {len(removed_ids)}")
        print(f"Removed training images: "f"{train_before - len(train_df)}")
        print(f"Removed validation images: "f"{val_before - len(val_df)}")
        print("Clean training class distribution:")
        print(train_df["label"].value_counts().sort_index())
    else:
        print("No removed_ids.csv found")

    # Compute class weights on the full training split
    counts = torch.bincount(torch.tensor(train_df["label"].values), minlength=NUM_CLASSES)

    assert (counts > 0).all(), "Missing training classes"

    alpha = t.get("class_weight_alpha", 1.0)

    class_weights = (len(train_df) / (NUM_CLASSES * counts)).float().pow(alpha).to(device)

    print("Class weight alpha:", alpha)
    print("Class weights:", class_weights.cpu().tolist())

    # Debug mode
    epochs = t["epochs"]

    if t["debug"]:
        train_df = train_df.sample(64, random_state=d["seed"])
        val_df = val_df.sample(32, random_state=d["seed"])
        epochs = t["debug_epochs"]

    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")

    # Build model
    model = build_model(model_name=m["name"], pretrained=m["pretrained"]).to(device)

    # Configure training strategy
    mode = m.get("training_mode", "full")

    if m["name"] == "dinov3" and mode != "full":
        from models.dinov3 import configure_training
        model = configure_training(model, mode)
    elif mode != "full":
        raise ValueError(f"Unsupported training mode: {mode}")

    print(f"Training mode: {mode}")

    # Model-specific preprocessing
    data_config = resolve_model_data_config(model)

    print("Data configuration:", data_config)

    train_transform = get_transforms(train=True, data_config=data_config)

    val_transform = get_transforms(train=False, data_config=data_config)

    # Datasets
    train_dataset = GalaxyDataset(df=train_df, img_dir=img_dir, transform=train_transform)

    val_dataset = GalaxyDataset(df=val_df, img_dir=img_dir, transform=val_transform)

    # DataLoaders
    num_workers = t.get("num_workers", 2)

    train_loader = DataLoader(train_dataset, batch_size=t["batch_size"], shuffle=True, num_workers=num_workers, pin_memory=(device == "cuda"))

    val_loader = DataLoader(val_dataset, batch_size=t["batch_size"], shuffle=False, num_workers=num_workers, pin_memory=(device == "cuda"))

    # Loss function
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=t["label_smoothing"])
    
    # Discriminative learning rates
    head = model.get_classifier()

    head_ids = {
        id(p) for p in head.parameters()
    }

    backbone_params = [
        p for p in model.parameters()
        if p.requires_grad and id(p) not in head_ids
    ]

    head_params = [
        p for p in head.parameters()
        if p.requires_grad
    ]

    backbone_lr = float(t.get("backbone_lr", t["lr"]))
    head_lr = float(t.get("head_lr", t["lr"]))

    optimizer = torch.optim.AdamW(
        [
            {
                "params": backbone_params,
                "lr": backbone_lr,
                "name": "backbone"
            },
            {
                "params": head_params,
                "lr": head_lr,
                "name": "head"
            }
        ],
        weight_decay=0.05
    )

    for group in optimizer.param_groups:
        print(
            f"Optimizer group: {group['name']} | "
            f"LR: {group['lr']:.2e} | "
            f"Parameters: "
            f"{sum(p.numel() for p in group['params']):,}"
        )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Checkpoint directory
    ckpt_dir = os.path.join(cfg["output_dir"], "checkpoints")

    os.makedirs(ckpt_dir, exist_ok=True)

    best_f1 = -1.0

    
    # Training loop
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]
        current_head_lr = optimizer.param_groups[-1]["lr"]
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if mode == "linear":
            model.eval()
            model.get_classifier().train()
        else:
            model.train()
        total_loss = 0.0
        correct = 0
        total_samples = 0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} train"):
            imgs = imgs.to(device, non_blocking=(device == "cuda"))
            labels = labels.to(device, non_blocking=(device == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            predictions = logits.detach().argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)
        train_loss = total_loss / len(train_loader)
        train_accuracy = correct / total_samples
        train_seconds = (time.perf_counter() - epoch_start)
        scheduler.step()
        # Validation
        val_start = time.perf_counter()
        y_true, y_pred = evaluate(model, val_loader, device)
        val_seconds = (time.perf_counter() - val_start)
        val_accuracy = accuracy_score(y_true, y_pred)
        f1 = weighted_f1(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0)
        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / 1024**2
            if device == "cuda"
            else None
        )

        # Store epoch metrics
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_accuracy": val_accuracy,
            "val_weighted_f1": f1,
            "val_macro_f1": macro_f1,
            "lr": current_lr,
            "backbone_lr": current_lr,
            "head_lr": current_head_lr,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "peak_vram_mb": peak_vram_mb
        })

        print(f"Epoch {epoch}/{epochs} | "f"Loss: {train_loss:.4f} | "f"Train Acc: {train_accuracy:.4f} | "f"Val Acc: {val_accuracy:.4f} | "f"Weighted F1: {f1:.4f} | "f"Macro F1: {macro_f1:.4f}")

        # Save best model
        if f1 > best_f1:
            best_f1 = f1
            best_true = y_true
            best_pred = y_pred
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best.pt") )
            print("Saved new best model")

        # Update metrics and plots after every epoch
        save_training_plots( history=history, output_dir=cfg["output_dir"], y_true=best_true, y_pred=best_pred, model_name=m["name"])

    print(f"Best validation weighted F1: {best_f1:.4f}")
    report(best_true, best_pred)
    print(f"Plots and metrics saved to "f"{cfg['output_dir']}")
    print(f"Best validation weighted F1: {best_f1:.4f}")
    report(best_true, best_pred)