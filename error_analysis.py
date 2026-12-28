import argparse
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import confusion_matrix
from common import CLASSES, get_tf
from models import build_model, cam_layer

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)          # 例：runs/resnet18_384_safe_e30
p.add_argument("--data_root", default="data")
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
img_dir = f"{a.data_root}/train_images"

ck = torch.load(f"{a.run}/best.pt", map_location=dev)
model, in_ch = build_model(ck["model"], pretrained=False)
model.load_state_dict(ck["state_dict"]); model.to(dev).eval()
tf = get_tf(ck["img_size"], "none", in_ch)

vp = pd.read_csv(f"{a.run}/val_preds.csv")

# 1. 最常混淆的類別對
cm = confusion_matrix(vp.Label, vp.Pred, labels=range(6))
np.fill_diagonal(cm, 0)
pairs = sorted([(cm[i, j], CLASSES[i], CLASSES[j])
                for i in range(6) for j in range(6) if cm[i, j]], reverse=True)
print("Top confusions (count, true, pred):", pairs[:5])

# 2. 錯誤圖庫（最多 12 張）
wrong = vp[vp.Label != vp.Pred].head(12)
n = len(wrong); cols = 4; rows = max(1, int(np.ceil(n / cols)))
fig, ax = plt.subplots(rows, cols, figsize=(12, 3 * rows), squeeze=False)
for k, ax_ in enumerate(ax.flat):
    ax_.axis("off")
    if k < n:
        r = wrong.iloc[k]
        ax_.imshow(Image.open(f"{img_dir}/{r.ID}"), cmap="gray")
        ax_.set_title(f"T:{CLASSES[r.Label]}  P:{CLASSES[r.Pred]}", fontsize=9)
plt.tight_layout(); plt.savefig(f"{a.run}/error_gallery.png")


# 3. Grad-CAM（手動實作，不需額外套件）
class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        layer.register_forward_hook(self._fwd)

    def _fwd(self, m, i, o):
        self.acts = o
        o.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x):
        self.model.zero_grad()
        out = self.model(x)
        c = out.argmax(1).item()
        out[0, c].backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear").squeeze()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach().cpu().numpy(), c


gc = GradCAM(model, cam_layer(model, ck["model"]))
right = vp[vp.Label == vp.Pred].groupby("Label").head(1).head(4)
sel = pd.concat([right, wrong.head(4)])
fig, ax = plt.subplots(2, len(sel), figsize=(3 * len(sel), 6), squeeze=False)
for k, (_, r) in enumerate(sel.iterrows()):
    img = Image.open(f"{img_dir}/{r.ID}").convert("L")
    x = tf(img).unsqueeze(0).to(dev)
    cam, c = gc(x)
    base = np.array(img.resize(cam.shape[::-1]))
    ax[0, k].imshow(base, cmap="gray"); ax[0, k].set_title(f"T:{CLASSES[r.Label]}")
    ax[1, k].imshow(base, cmap="gray"); ax[1, k].imshow(cam, cmap="jet", alpha=0.4)
    ax[1, k].set_title(f"P:{CLASSES[c]}")
    ax[0, k].axis("off"); ax[1, k].axis("off")
plt.tight_layout(); plt.savefig(f"{a.run}/gradcam.png")
