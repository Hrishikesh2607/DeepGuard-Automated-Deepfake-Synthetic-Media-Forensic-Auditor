from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

def build_transforms(mean, std, train, size=224):
    if train:
        return T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomResizedCrop(size, scale=(0.85,1.0), ratio=(0.95,1.05)),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean,std)])

class FaceFrameDataset(Dataset):
    def __init__(self, manifest="data/manifest.csv", split="train", transform=None):
        df= pd.read_csv(manifest)
        df= df[df.split == split]
        self.samples=[]
        for r in df.itertuples():
            for p in sorted(Path(r.faces_dir).glob("*.jpg")):
                self.samples.append((str(p), int(r.label), r.video_id))
        self.transform= transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label,vid= self.samples[i]
        img= Image.open(path).convert("RGB")
        if self.transform:
            img= self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32), vid
