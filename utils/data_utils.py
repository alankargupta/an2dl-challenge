import os
import random
import torch

from torchvision.transforms import functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

EXT = ".png"

class RandomDiscreteRotation:

    def __init__(self, step=45):
        if not isinstance(step, int) or step <= 0 or 360 % step != 0:
            raise ValueError("Step must be a positive divisor of 360")

        self.angles = list(range(0, 360, step))

    def __call__(self, img):
        angle = random.choice(self.angles)

        if angle == 0:
            return img

        interpolation = (
            transforms.InterpolationMode.NEAREST
            if angle % 90 == 0
            else transforms.InterpolationMode.BILINEAR
        )

        return TF.rotate(
            img,
            angle=angle,
            interpolation=interpolation,
            expand=False,
            fill=0
        )
    
class RandomRotate90:
    def __call__(self, img):
        angle = random.choice([0, 90, 180, 270])
        return TF.rotate(img, angle)

class ChannelGain:

    def __init__(self, low=0.6, high=1.4):
        self.low = low
        self.high = high

    def __call__(self, x):
        gains = torch.empty(3, 1, 1).uniform_(
            self.low, self.high
        )

        return (x * gains).clamp(0, 1)

class FakeArtifact:

    def __init__(self, p=0.2):
        self.p = p

    def __call__(self, x):

        if random.random() > self.p:
            return x

        x = x.clone()

        _, h, w = x.shape
        color = torch.rand(3, 1, 1)

        if random.random() < 0.5:

            bw = random.randint(
                int(0.15 * w),
                int(0.30 * w)
            )

            start = random.randint(0, w - bw)

            band = color * torch.linspace(
                0.5, 1.0, bw
            ).view(1, 1, bw)

            x[:, :, start:start + bw] = (
                0.3 * x[:, :, start:start + bw]
                + 0.7 * band
            )

        else:

            noise = torch.rand(
                3, h // 2, w
            ) * color

            x[:, :h // 2, :] = noise

        if random.random() < 0.5:
            x = x.transpose(1, 2)

        return x
    

def get_transforms(train, data_config):

    image_size = data_config["input_size"][1:]
    mean = data_config["mean"]
    std = data_config["std"]

    interpolation = transforms.InterpolationMode(
        data_config.get("interpolation", "bicubic")
    )

    if train:

        operations = [

            transforms.RandomResizedCrop(
                image_size,
                scale=(0.7, 1.0),
                ratio=(1.0, 1.0),
                interpolation=interpolation
            ),

            transforms.RandomHorizontalFlip(p=0.5),

            transforms.RandomVerticalFlip(p=0.5),

            transforms.RandomRotation(
                180,
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=0
            ),

            transforms.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.4,
                hue=0.1
            ),

            transforms.ToTensor(),

            ChannelGain(
                low=0.6,
                high=1.4
            ),

            FakeArtifact(p=0.2),

            transforms.Normalize(mean, std)
        ]

    else:

        operations = [

            transforms.Resize(
                image_size,
                interpolation=interpolation
            ),

            transforms.ToTensor(),

            transforms.Normalize(mean, std)
        ]

    return transforms.Compose(operations)


class GalaxyDataset(Dataset):
    def __init__(self, df, img_dir, transform):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.has_labels = "label" in self.df.columns
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img_id = self.df.loc[i, "id"]
        img_path = os.path.join(self.img_dir, img_id + EXT)

        with Image.open(img_path) as image:
            img = image.convert("RGB")

        img = self.transform(img)

        if self.has_labels:
            return img, int(self.df.loc[i, "label"])

        return img, img_id