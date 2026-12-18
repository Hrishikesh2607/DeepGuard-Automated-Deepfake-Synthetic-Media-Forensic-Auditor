from pathlib import Path
import pandas as pd, torch
from PIL import Image
from tqdm import tqdm
from src.ml.model import build_model
from src.ml.dataset import build_transforms

device="cuda" if torch.cuda.is_available() else "cpu"
ckpt= torch.load("models/xception_best.pth", map_location=device)
model= build_model(pretrained=False).to(device)
model.load_state_dict(ckpt["state_dict"]); model.eval()
tf= build_transforms(ckpt["mean"], ckpt["std"], train=False)

out= Path("data/features"); out.mkdir(parents=True, exist_ok=True)
df= pd.read_csv("data/manifest.csv")

@torch.no_grad()
def main():
    for r in tqdm(list(df.itertuples())):
        dest= out / f"{r.video_id}.pt"
        if dest.exists(): continue
        files= sorted(Path(r.faces_dir).glob("*.jpg"))
        x= torch.stack([tf(Image.open(f).convert("RGB")) for f in files]).to(device)
        feats,logits=[],[]
        for chunk in x.split(64):
            pooled= model.forward_head(model.forward_features(chunk), pre_logits=True)
            feats.append(pooled.cpu())
            logits.append(model.get_classifier()(pooled).squeeze(1).cpu())
        torch.save({"feats": torch.cat(feats), "logits": torch.cat(logits),
                    "files": [f.name for f in files]}, dest)

if __name__=="__main__":
    main()