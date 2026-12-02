import os
import yaml
import timm
import torch
import pandas as pd
from PIL import Image, ImageDraw

# The 13 aliens Nico found by hand
SEED_IDS = [
    "train_00053", "train_00058", "train_00063", "train_00073", "train_00079",
    "train_00085", "train_00095", "train_00103", "train_00112", "train_00126",
    "train_00136", "train_00167", "train_00274",
]
MODEL_NAME = "convnextv2_base.fcmae_ft_in22k_in1k"
TOP_N = 200        # how many candidates go on the contact sheets
PER_SHEET = 50     # 10 columns x 5 rows
THUMB = 128


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def embed(model, paths, device, batch_size=32):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    feats = []
    for i in range(0, len(paths), batch_size):
        imgs = [torch.from_numpy(
                    __import__("numpy").asarray(Image.open(p).convert("RGB"))
                ).permute(2, 0, 1).float() / 255 for p in paths[i:i + batch_size]]
        x = (torch.stack(imgs) - mean) / std
        f = model(x.to(device)).float().cpu()
        feats.append(torch.nn.functional.normalize(f, dim=1))
        print(f"{min(i + batch_size, len(paths))}/{len(paths)}", end="\r")
    return torch.cat(feats)


def make_sheets(df, img_dir, out_dir, ext):
    cols, rows = 10, PER_SHEET // 10
    for s in range(0, len(df), PER_SHEET):
        chunk = df.iloc[s:s + PER_SHEET]
        sheet = Image.new("RGB", (cols * THUMB, rows * (THUMB + 16)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, (_, r) in enumerate(chunk.iterrows()):
            x, y = (k % cols) * THUMB, (k // cols) * (THUMB + 16)
            img = Image.open(os.path.join(img_dir, r["id"] + ext)).convert("RGB")
            sheet.paste(img.resize((THUMB, THUMB)), (x, y))
            draw.text((x + 2, y + THUMB + 2), f"{r['id'][6:]} {r['score']:.2f}", fill="black")
        path = os.path.join(out_dir, f"aliens_sheet_{s // PER_SHEET + 1}.png")
        sheet.save(path)
        print("saved", path)


def main():
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    ext = ".png"
    img_dir = os.path.join(d["root"], d["train_img_dir"])
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(d["root"], d["train_csv"]))
    paths = [os.path.join(img_dir, i + ext) for i in df["id"]]

    device = get_device()
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(device).eval()
    feats = embed(model, paths, device)

    seed_idx = df.index[df["id"].isin(SEED_IDS)].tolist()
    sims = feats @ feats[seed_idx].T          # similarity of every image to every seed alien
    df["score"] = sims.max(dim=1).values.numpy()

    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df.to_csv(os.path.join(out_dir, "alien_candidates.csv"), index=False)
    make_sheets(df.iloc[200:400], img_dir, out_dir, ext)


if __name__ == "__main__":
    main()