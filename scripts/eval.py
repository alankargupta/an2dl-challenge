import torch
from tqdm import tqdm


def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Eval"):
            y_pred += model(imgs.to(device)).argmax(dim=1).cpu().tolist()
            y_true += labels.tolist()
    return y_true, y_pred