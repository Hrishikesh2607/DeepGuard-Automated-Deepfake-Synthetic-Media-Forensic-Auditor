import random,sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, log_loss
from torch.utils.data import Dataset, DataLoader
from src.ml.metrics import compute_eer

SEQ, STRIDE, K= 16,8,4
device= "cuda" if torch.cuda.is_available() else "cpu"

def load(split):
    man= pd.read_csv("data/manifest.csv")
    out=[]
    for r in man[man.split == split].itertuples():
        d= torch.load(f"data/features/{r.video_id}.pt")
        out.append((r.video_id, int(r.label), d["feats"], d["logits"]))
    return out

class TemporalNet(nn.Module):
    def __init__(self, d_in=2048, d_proj=256, hidden=128):
        super().__init__()
        self.proj= nn.Sequential(nn.Dropout(0.5), nn.Linear(d_in,d_proj), nn.ReLU(), nn.Dropout(0.3))
        self.rnn= nn.LSTM(d_proj, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.3)
        self.head= nn.Linear(hidden*4,1)
    def forward(self,x):
        h,_= self.rnn(self.proj(x))
        return self.head(torch.cat([h.mean(1), h.max(1).values],1)).squeeze(1)

class TrainSeqs(Dataset):
    def __init__(self,videos): self.v= videos
    def __len__(self): return len(self.v)*K
    def __getitem__(self, i):
        _,y,f,_=self.v[i%len(self.v)]
        s= random.randint(0, len(f)-SEQ)
        return f[s:s +SEQ] + 0.05 * torch.randn(SEQ, f.shape[1]), torch.tensor(float(y))

@torch.no_grad()
def evaluate(model, videos, shuffle_frames=False):
    model.eval(); rows=[]
    for vid,y,f,_ in videos:
        starts= list(range(0,len(f)-SEQ+1,STRIDE))
        x= torch.stack([f[s:s+SEQ] for s in starts])
        if shuffle_frames:
            x=x[:,torch.randperm(SEQ)]
        p= torch.sigmoid(model(x.to(device))).mean().item()
        rows.append((vid,y,p))
    d= pd.DataFrame(rows, columns=["video_id", "label", "prob"])
    return d, {"auc": roc_auc_score(d.label, d.prob),
               "logloss": log_loss(d.label, d.prob.clip(1e-6, 1 - 1e-6)),
               "eer": compute_eer(d.label, d.prob)}

def cnn_baseline(videos):
    y= [v[1] for v in videos]; p=[torch.sigmoid(v[3]).mean().item() for v in videos]
    return roc_auc_score(y,p)

def train():
    tr,va= load("train"), load("val")
    print(f"videos train/val: {len(tr)}/{len(va)} | CNN-mean baseline val AUC: {cnn_baseline(va):.4f}")
    model= TemporalNet().to(device)
    opt= torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loader= DataLoader(TrainSeqs(tr), batch_size=64, shuffle=True)
    loss_fn, best, bad= nn.BCEWithLogitsLoss(), -1, 0
    for ep in range(40):
        model.train(); tot=n=0
        for x,y in loader:
            x,y= x.to(device), y.to(device)
            opt.zero_grad(); loss=loss_fn(model(x),y); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item()*len(y); n += len(y)
        _,m= evaluate(model,va)
        print(f"ep{ep:02d} train_loss {tot/n:.4f} | val AUC {m['auc']:.4f} logloss {m['logloss']:.4f} EER {m['eer']:.4f}")
        if m["auc"] > best:
            best,bad= m["auc"], 0; torch.save(model.state_dict(), "models/lstm_best.pth")
        else:
            bad += 1
            if bad >=6: print("early stop"); break
    print("best val AUC:",best)

def test():
    te= load("test")
    model= TemporalNet().to(device); model.load_state_dict(torch.load("models/lstm_best.pth", map_location=device))
    d,m= evaluate(model,te)
    print("LSTM test:", {k: round(v,4) for k,v in m.items()})
    print("CNN-mean baseline test AUC:",round(cnn_baseline(te),4))
    print("LSTM with shuffled frames AUC:", round(evaluate(model,te,shuffle_frames=True)[1]["auc"],4))
    d.to_csv("models/test_video_preds_lstm.csv", index=False)

if __name__=="__main__":
    train() if sys.argv[1:] == ["train"] else test()