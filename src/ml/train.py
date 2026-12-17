import time
from pathlib import Path
import numpy as np, pandas as pd, timm, torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, log_loss, roc_curve
from src.ml.model import build_model, freeze_backbone, unfreeze_all
from src.ml.dataset import FaceFrameDataset, build_transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"
BATCH, WORKERS = 32, 4            # WORKERS=0 on Windows if loading errors
Path("models").mkdir(exist_ok=True)

def compute_eer(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)

@torch.no_grad()
def predict(model, loader):
    model.eval()
    rows = []
    for x, y, vids in loader:
        with torch.autocast(device_type=device, enabled=use_amp):
            logits = model(x.to(device, non_blocking=True)).squeeze(1)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        rows += list(zip(vids, y.numpy().astype(int), probs))
    return pd.DataFrame(rows, columns=["video_id", "label", "prob"])

def metrics(df):
    vid = df.groupby("video_id").agg(label=("label", "first"), prob=("prob", "mean")).reset_index()
    return {
        "frame_auc": roc_auc_score(df.label, df.prob),
        "video_auc": roc_auc_score(vid.label, vid.prob),
        "video_logloss": log_loss(vid.label, np.clip(vid.prob, 1e-6, 1 - 1e-6)),
        "video_eer": compute_eer(vid.label, vid.prob),
    }

def run_stage(name, model, train_loader, val_loader, epochs, lr, loss_fn, best, history, patience=3):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)   # needs torch >= 2.3
    bad = 0
    for ep in range(epochs):
        model.train(); t0 = time.time(); total = n = 0
        for step, (x, y, _) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=use_amp):
                loss = loss_fn(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(y); n += len(y)
            if step % 50 == 0:
                print(f"  [{name} ep{ep}] step {step}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
        m = metrics(predict(model, val_loader))
        m.update(stage=name, epoch=ep, train_loss=total / n, secs=round(time.time() - t0))
        history.append(m)
        print(f"{name} ep{ep}: train_loss {m['train_loss']:.4f} | val video AUC {m['video_auc']:.4f} "
              f"frame AUC {m['frame_auc']:.4f} logloss {m['video_logloss']:.4f} EER {m['video_eer']:.4f}", flush=True)
        if m["video_auc"] > best["auc"]:
            best["auc"], bad = m["video_auc"], 0
            torch.save({"state_dict": model.state_dict(), "mean": best["mean"], "std": best["std"], "val": m},
                       "models/xception_best.pth")
            print("  saved new best")
        else:
            bad += 1
            if bad >= patience:
                print("  early stop"); break

if __name__ == "__main__":
    model = build_model().to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    mean, std = cfg["mean"], cfg["std"]
    mk = lambda split, train: DataLoader(
        FaceFrameDataset(split=split, transform=build_transforms(mean, std, train)),
        batch_size=BATCH, shuffle=train, num_workers=WORKERS, pin_memory=True, drop_last=train)
    train_loader, val_loader = mk("train", True), mk("val", False)

    n_fake = sum(y for _, y, _ in train_loader.dataset.samples)
    n_real = len(train_loader.dataset) - n_fake
    pos_weight = torch.tensor([n_real / n_fake], device=device)   # ~1.0 if balanced
    print(f"train frames: real={n_real} fake={int(n_fake)} pos_weight={pos_weight.item():.2f}")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best, history = {"auc": -1, "mean": mean, "std": std}, []
    freeze_backbone(model)                                   # stage 1: head only
    run_stage("head", model, train_loader, val_loader, epochs=2, lr=1e-3, loss_fn=loss_fn, best=best, history=history)
    unfreeze_all(model)                                      # stage 2: full network
    run_stage("full", model, train_loader, val_loader, epochs=8, lr=1e-4, loss_fn=loss_fn, best=best, history=history)
    pd.DataFrame(history).to_csv("models/history.csv", index=False)
    print("best val video AUC:", best["auc"])