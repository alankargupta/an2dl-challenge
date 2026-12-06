import os
import random
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

IMG_SIZE = 336  # native resolution, no downscaling
EXT = ".png"
MEAN = [0.485, 0.456, 0.406]  # ImageNet values, because the model was pre-trained on ImageNet
STD = [0.229, 0.224, 0.225]


class ChannelGain:
    # Scale R, G, B separately, to imitate the colour tints in the test set
    def __init__(self, low=0.6, high=1.4):
        self.low, self.high = low, high

    def __call__(self, x):
        gains = torch.empty(3, 1, 1).uniform_(self.low, self.high)
        return (x * gains).clamp(0, 1)


class FakeArtifact:
    # Sometimes add a coloured band or a noisy half, like the artifacts in the test set
    def __init__(self, p=0.2):
        self.p = p

    def __call__(self, x):
        if random.random() > self.p:
            return x
        x = x.clone()
        _, h, w = x.shape
        color = torch.rand(3, 1, 1)
        if random.random() < 0.5:
            # coloured band, 15-30% of the image wide, with a soft colour gradient
            bw = random.randint(int(0.15 * w), int(0.3 * w))
            start = random.randint(0, w - bw)
            band = color * torch.linspace(0.5, 1.0, bw).view(1, 1, bw)
            x[:, :, start:start + bw] = 0.3 * x[:, :, start:start + bw] + 0.7 * band
        else:
            # one half of the image replaced by coloured noise
            noise = torch.rand(3, h // 2, w) * color
            x[:, : h // 2, :] = noise
        if random.random() < 0.5:
            x = x.transpose(1, 2)  # so bands/halves are horizontal or vertical
        return x

class RandomDihedral:
    # random 90-degree rotation + optional flip: lossless, no black corners
    def __call__(self, x):
        x = torch.rot90(x, random.randint(0, 3), dims=(1, 2))
        if random.random() < 0.5:
            x = x.flip(2)
        return x
    
def get_transforms(train):
    if train:
        return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(1.0, 1.0)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.4, hue=0.1),
        transforms.ToTensor(),
        RandomDihedral(),
        ChannelGain(),
        FakeArtifact(p=0.1),
        transforms.Normalize(MEAN, STD),
])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),  # images are already 256x256
        transforms.Normalize(MEAN, STD),
    ])


class GalaxyDataset(Dataset):
    def __init__(self, df, img_dir, train=False):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.has_labels = "label" in self.df.columns  # the test set has no labels
        self.transform = get_transforms(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img_id = self.df.loc[i, "id"]
        img = Image.open(os.path.join(self.img_dir, img_id + EXT)).convert("RGB")
        img = self.transform(img)
        if self.has_labels:
            return img, int(self.df.loc[i, "label"])
        return img, img_id