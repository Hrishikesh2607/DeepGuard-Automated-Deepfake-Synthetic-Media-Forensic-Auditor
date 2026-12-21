import json, sys, tempfile, time
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from PIL import Image
from src.core.extract import extract_faces
from src.ml.model import build_model
from src.ml.dataset import build_transforms
from src.ml.temporal import TemporalNet, SEQ, STRIDE
from src.ml.gradcam import gradcam, overlay

DEVICE= "cuda" if torch.cuda.is_available() else "cpu"
SCORE_SOURCE= "lstm"
LOW, HIGH= 0.3, 0.7

@lru_cache(maxsize=1)
def load_models():
    ckpt= torch.load("models/xception_best.pth", map_location=DEVICE, weights_only=False)
    cnn= build_model(pretrained=False).to(DEVICE)
    cnn.load_state_dict(ckpt["state_dict"]); cnn.eval()
    lstm= TemporalNet().to(DEVICE)
    lstm.load_state_dict(torch.load("models/lstm_best.pth", map_location=DEVICE)); lstm.eval()
    return cnn, lstm, build_transforms(ckpt["mean"], ckpt["std"], train=False)

def verdict(s):
    return "likely_manipulated" if s>=HIGH else "likely_authentic" if s<=LOW else "inconclusive"

def segments(ts, probs, thr=0.5):
    segs, cur=[], None
    for t,p in zip(ts, probs):
        if p>=thr:
            cur= cur or {"start_s":t, "end_s":t, "peak_prob":p}
            cur["end_s"], cur["peak_prob"]= t, max(cur["peak_prob"],p)
        elif cur:
            segs.append(cur); cur=None
    if cur: segs.append(cur)
    return [{k:round(float(v),3) for k,v in s.items()} for s in segs]

def analyze_video(video_path, out_dir, max_faces=40, top_k=6):
    video_path, out_dir= Path(video_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cnn, lstm, tf= load_models()
    warnings=[]

    cap= cv2.VideoCapture(str(video_path))
    fps= cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()

    with tempfile.TemporaryDirectory() as tmp:
        extract_faces(video_path, tmp, max_faces=max_faces)
        files= sorted(Path(tmp).glob("*.jpg"))
        faces=[cv2.imread(str(f)) for f in files]
        frame_idx= [int(f.stem) for f in files]
    if not faces:
        result= {"status": "no_face_detected", "video":video_path.name, "warnings": ["No face found."]}
        (out_dir / "result.json").write_text(json.dumps(result, indent=2))
        return result
    ts= [round(i / fps,3) for i in frame_idx]

    x= torch.stack([tf(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in faces]).to(DEVICE)
    with torch.no_grad():
        pooled= torch.cat([cnn.forward_head(cnn.forward_features(c), pre_logits=True) for c in x.split(32)])
        cnn_probs= torch.sigmoid(cnn.get_classifier()(pooled).squeeze(1)).cpu().numpy()
    smooth= pd.Series(cnn_probs).rolling(5, center=True, min_periods=1).mean().values

    windows, lstm_score=[], None
    if len(pooled) >= SEQ:
        starts= list(range(0, len(pooled)-SEQ+1, STRIDE))
        with torch.no_grad():
            wp= torch.sigmoid(lstm(torch.stack([pooled[s:s+SEQ] for s in starts]))).cpu().numpy()
        windows= [{"start_s":ts[s], "end_s": ts[s+SEQ-1], "prob": round(float(p),4)} for s,p in zip(starts, wp)]
        lstm_score= float(wp.mean())
    else:
        warnings.append(f"Only {len(pooled)} faces found (<{SEQ}); temporal model skipped, CNN score used.")

    cnn_score=float(cnn_probs.mean())
    use_lstm= SCORE_SOURCE == "lstm" and lstm_score is not None
    score= lstm_score if use_lstm else cnn_score

    top= np.argsort(-cnn_probs)[:top_k].tolist()
    cams, _= gradcam(cnn, x[top])
    heat_paths={}
    for i,cam in zip(top,cams):
        p= out_dir / f"heatmap_{frame_idx[i]:06d}.jpg"
        cv2.imwrite(str(p), np.hstack([faces[i], overlay(faces[i], cam)]))
        heat_paths[i]= str(p)

    if ts[-1] < 60:
        warnings.append(f"Analyzed the first {ts[-1]:.1f}s of the video only (max_faces={max_faces}).")
    result={
        "status": "ok", "video":video_path.name, "fps": round(fps,2),
        "frames_analyzed": len(faces), "analyzed_until_s": ts[-1],
        "manipulation_score": round(score,4), "verdict": verdict(score),
        "score_source": "lstm" if use_lstm else "cnn",
        "cnn_score": round(cnn_score,4), 
        "lstm_score": None if lstm_score is None else round(lstm_score,4),
        "frames": [{"frame_index": frame_idx[i], "timestamp_s": ts[i],
                    "cnn_prob": round(float(cnn_probs[i]),4), "smoothed_prob": round(float(smooth[i]),4),
                    "heatmap_path": heat_paths.get(i)} for i in range(len(faces))],
        "windows": windows,
        "suspicious_segments": segments(ts, smooth),
        "warnings": warnings,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result

if __name__ == "__main__":
    t0= time.time()
    r= analyze_video(sys.argv[1], sys.argv[2])
    print(json.dumps({k: v for k,v in r.items() if k not in ("frames", "windows")}, indent=2))
    print(f"took {time.time() - t0:.1f}s")