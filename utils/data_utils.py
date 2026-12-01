import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 256  # native resolution, no downscaling
EXT = ".png"
MEAN = [0.485, 0.456, 0.406]  # ImageNet values, because the model was pre-trained on ImageNet
STD = [0.229, 0.224, 0.225]


def get_transforms(train):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(1.0, 1.0)),  # zoom, but never stretch
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(180),  # galaxies have no "up"
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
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