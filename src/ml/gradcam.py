import cv2, numpy as np, torch
import torch.nn.functional as F

def gradcam(model,x):
    model.eval()
    with torch.enable_grad():
        feats= model.forward_features(x)
        logits= model.forward_head(feats).squeeze(1)
        grads= torch.autograd.grad(logits.sum(), feats)[0]
    w= grads.mean(dim=(2,3), keepdim=True)
    cam= F.relu((w*feats).sum(1,keepdim=True))
    cam= F.interpolate(cam, size=x.shape[-2:],mode="bilinear", align_corners=False).squeeze(1)
    mn,mx= cam.amin(dim=(1,2), keepdim=True), cam.amax(dim=(1,2), keepdim=True)
    cam= (cam-mn) / (mx-mn+1e-8)
    return cam.detach().cpu().numpy(), logits.detach().cpu()

def overlay(face_bgr, cam, alpha=0.45):
    heat= cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(face_bgr, 1-alpha, heat, alpha, 0)