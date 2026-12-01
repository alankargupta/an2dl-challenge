import os

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

EXT = ".png"


def get_transforms(train, data_config):
    image_size = data_config["input_size"][1:]
    mean = data_config["mean"]
    std = data_config["std"]

    interpolation = transforms.InterpolationMode(data_config.get("interpolation", "bicubic"))

    operations = [transforms.Resize(image_size, interpolation=interpolation)]

    if train:
        operations.extend([transforms.RandomHorizontalFlip(p=0.5), transforms.RandomVerticalFlip(p=0.5)])

    operations.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])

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