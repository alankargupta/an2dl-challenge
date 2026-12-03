import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 224
EXT = ".png"
MEAN = [0.485, 0.456, 0.406]  # ImageNet values, because the model was pre-trained on ImageNet
STD = [0.229, 0.224, 0.225]



def get_transforms(train):

    if train:
        return transforms.Compose([

            # Random crop: slightly different framing
            transforms.RandomResizedCrop(
                IMG_SIZE,
                scale=(0.85, 1.0)
            ),

            # Random horizontal and vertical flips
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),

            # Random rotation between -180 and +180 degrees
            transforms.RandomRotation(degrees=180),

            # Slight brightness and contrast variations
            # Applied only to some images
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.10,
                        contrast=0.30
                    )
                ],
                p=0.3
            ),

            # Convert image to tensor
            transforms.ToTensor(),

            # Randomly erase a small region
            # Applied with low probability
            transforms.RandomErasing(
                p=0.10,
                scale=(0.01, 0.03),
                ratio=(0.5, 2.0),
                value=0.0
            ),

            # Normalize using ImageNet statistics
            transforms.Normalize(MEAN, STD)
        ])

    else:
        return transforms.Compose([
            transforms.Resize(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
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