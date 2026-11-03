import torch
import timm
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from src.ml.model import build_model
from src.ml.dataset import FaceFrameDataset, build_transform

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    mean, std = cfg["mean"], cfg["std"]
    print("normalization:", mean, std)

    train_ds = FaceFrameDataset(
        split="train", transform=build_transform(mean, std, train=True)
    )
    val_ds = FaceFrameDataset(
        split="val", transform=build_transform(mean, std, train=False)
    )
    test_ds = FaceFrameDataset(
        split="test", transform=build_transform(mean, std, train=False)
    )
    print("frames  train/val/test:", len(train_ds), len(val_ds), len(test_ds))

    n_fake = sum(y for _, y, _ in train_ds.samples)
    n_real = len(train_ds) - n_fake
    print(
        f"train real={n_real} fake={int(n_fake)}  -> pos_weight={n_real / n_fake:.2f}"
    )

    loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
    x, y, vids = next(iter(loader))
    print("batch:", x.shape, y.shape)

    grid = (
        x[:16] * torch.tensor(std).view(1, 3, 1, 1)
        + torch.tensor(mean).view(1, 3, 1, 1)
    ).clamp(0, 1)
    save_image(grid, "data/aug_check.png", nrow=8)

    x, y = x.to(device), y.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.train()
    for step in range(40):
        opt.zero_grad()
        loss = loss_fn(model(x).squeeze(1), y)
        loss.backward()
        opt.step()
        if step % 5 == 0:
            print(f"step {step:02d}  loss {loss.item():.4f}")