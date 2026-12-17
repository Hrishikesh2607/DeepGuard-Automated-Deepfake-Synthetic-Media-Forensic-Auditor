import pandas as pd, torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from src.ml.model import build_model
from src.ml.dataset import FaceFrameDataset, build_transforms
from src.ml.train import predict, metrics, device, BATCH, WORKERS

ckpt = torch.load("models/xception_best.pth", map_location=device)
model = build_model(pretrained=False).to(device)
model.load_state_dict(ckpt["state_dict"])

ds = FaceFrameDataset(split="test", transform=build_transforms(ckpt["mean"], ckpt["std"], train=False))
preds = predict(model, DataLoader(ds, batch_size=BATCH, num_workers=WORKERS))
print({k: round(v, 4) for k, v in metrics(preds).items()})

vid = preds.groupby("video_id").agg(label=("label", "first"), prob=("prob", "mean")).reset_index()
man = pd.read_csv("data/manifest.csv")[["video_id", "method"]]
vid = vid.merge(man, on="video_id")
vid.to_csv("models/test_video_preds.csv", index=False)

real = vid[vid.label == 0]
for m in sorted(vid[vid.label == 1].method.unique()):
    sub = pd.concat([real, vid[vid.method == m]])
    print(f"{m:16s} video AUC: {roc_auc_score(sub.label, sub.prob):.4f}")