import argparse, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import CLASSES, set_seed, seed_worker, get_tf, AOIDataset
from models import build_model

p = argparse.ArgumentParser()
p.add_argument("--data_root", default="data")
p.add_argument("--model", default="baseline",
               choices=["baseline", "resnet18", "efficientnet_b0"])
p.add_argument("--img_size", type=int, default=256)
p.add_argument("--aug", default="safe", choices=["none", "safe", "rot90"])
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--lr", type=float, default=None)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

set_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
run = f"{a.model}_{a.img_size}_{a.aug}_e{a.epochs}"
out = f"runs/{run}"; os.makedirs(out, exist_ok=True)

df = pd.read_csv(f"{a.data_root}/train.csv")
val_ids = set(pd.read_csv("val_split.csv").ID)
tr_df = df[~df.ID.isin(val_ids)].reset_index(drop=True)
va_df = df[df.ID.isin(val_ids)].reset_index(drop=True)

model, in_ch = build_model(a.model); model.to(dev)
lr = a.lr or (1e-3 if a.model == "baseline" else 3e-4)
img_dir = f"{a.data_root}/train_images"
g = torch.Generator().manual_seed(a.seed)
tr_dl = DataLoader(AOIDataset(tr_df, img_dir, get_tf(a.img_size, a.aug, in_ch)),
                   batch_size=a.bs, shuffle=True, num_workers=4,
                   worker_init_fn=seed_worker, generator=g)
va_dl = DataLoader(AOIDataset(va_df, img_dir, get_tf(a.img_size, "none", in_ch)),
                   batch_size=a.bs, shuffle=False, num_workers=4)

opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
crit = nn.CrossEntropyLoss()


def run_epoch(dl, train):
    model.train(train)
    tot = correct = 0; loss_sum = 0.0; preds = []
    with torch.set_grad_enabled(train):
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            logits = model(x); loss = crit(logits, y)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(y)
            pr = logits.argmax(1)
            correct += (pr == y).sum().item(); tot += len(y)
            preds.append(pr.cpu())
    return loss_sum / tot, correct / tot, torch.cat(preds).numpy()


hist = {k: [] for k in ["tr_loss", "tr_acc", "va_loss", "va_acc"]}
best, best_pred = -1, None
t0 = time.time()
for ep in range(a.epochs):
    tl, ta, _ = run_epoch(tr_dl, True)
    vl, va, vp = run_epoch(va_dl, False)
    sched.step()
    for k, v in zip(hist, [tl, ta, vl, va]): hist[k].append(v)
    print(f"ep{ep+1:02d} train {tl:.4f}/{ta:.4f}  val {vl:.4f}/{va:.4f}")
    if va > best:
        best, best_pred = va, vp
        torch.save({"model": a.model, "img_size": a.img_size,
                    "state_dict": model.state_dict()}, f"{out}/best.pt")
train_min = (time.time() - t0) / 60

# 學習曲線
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(hist["tr_loss"], label="train"); ax[0].plot(hist["va_loss"], label="val")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(hist["tr_acc"], label="train"); ax[1].plot(hist["va_acc"], label="val")
ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{out}/curves.png")

# 指標與混淆矩陣（最佳 epoch）
y = va_df.Label.values
rep = classification_report(y, best_pred, target_names=CLASSES, digits=4)
print(rep); open(f"{out}/report.txt", "w").write(rep)
cm = confusion_matrix(y, best_pred)
ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(xticks_rotation=45)
plt.tight_layout(); plt.savefig(f"{out}/confusion.png")
pd.DataFrame({"ID": va_df.ID, "Label": y, "Pred": best_pred}).to_csv(
    f"{out}/val_preds.csv", index=False)

# 實驗紀錄
row = pd.DataFrame([{"run": run, "model": a.model, "img_size": a.img_size,
                     "aug": a.aug, "epochs": a.epochs, "lr": lr,
                     "val_acc": round(best, 4), "train_min": round(train_min, 1),
                     "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}])
row.to_csv("experiments.csv", mode="a", index=False,
           header=not os.path.exists("experiments.csv"))
print(f"best val acc {best:.4f}, time {train_min:.1f} min")
