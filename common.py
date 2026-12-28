import os, random
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

CLASSES = ["Normal", "Void", "Horizontal", "Vertical", "Edge", "Particle"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


class RandomRot90:
    """只用來做對照實驗，證明 90° 旋轉會傷害準確率（不安全）"""
    def __call__(self, img):
        return img.rotate(90 * random.randint(0, 3))


def get_tf(img_size, aug, in_ch):
    tfs = [T.Resize((img_size, img_size))]
    if aug in ("safe", "rot90"):
        tfs += [
            T.RandomHorizontalFlip(),          # 不改變線條方向
            T.RandomVerticalFlip(),            # 不改變線條方向
            T.RandomAffine(degrees=10, translate=(0.05, 0.05), fill=128),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    if aug == "rot90":
        tfs.append(RandomRot90())              # 會把 Horizontal <-> Vertical
    if in_ch == 3:
        tfs.append(T.Grayscale(num_output_channels=3))  # 灰階複製成 3 通道
    tfs.append(T.ToTensor())
    if in_ch == 3:
        tfs.append(T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
    else:
        tfs.append(T.Normalize([0.5], [0.5]))
    return T.Compose(tfs)


class AOIDataset(Dataset):
    def __init__(self, df, img_dir, tf):
        self.ids = df["ID"].tolist()
        if "Label" in df:
            self.labels = df["Label"].fillna(-1).astype(int).tolist()
        else:
            self.labels = [-1] * len(df)
        self.img_dir, self.tf = img_dir, tf

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.img_dir, self.ids[i])).convert("L")
        return self.tf(img), self.labels[i]
