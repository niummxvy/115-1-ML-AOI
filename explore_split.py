import argparse, os
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from common import CLASSES, set_seed, get_tf

p = argparse.ArgumentParser()
p.add_argument("--data_root", default="data")
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
set_seed(a.seed)
os.makedirs("figs", exist_ok=True)

df = pd.read_csv(f"{a.data_root}/train.csv")
img_dir = f"{a.data_root}/train_images"

# 1. 類別數量長條圖
cnt = df.Label.value_counts().sort_index()
print(cnt)
plt.figure(figsize=(7, 4))
plt.bar([CLASSES[i] for i in cnt.index], cnt.values)
for i, v in enumerate(cnt.values):
    plt.text(i, v, str(v), ha="center", va="bottom")
plt.title("Images per class"); plt.tight_layout(); plt.savefig("figs/class_counts.png")

# 2. 每類 5 張樣本
fig, ax = plt.subplots(6, 5, figsize=(10, 12))
for c in range(6):
    for j, id_ in enumerate(df[df.Label == c].sample(5, random_state=a.seed).ID):
        ax[c, j].imshow(Image.open(f"{img_dir}/{id_}"), cmap="gray")
        ax[c, j].axis("off")
    ax[c, 0].set_title(CLASSES[c], loc="left")
plt.tight_layout(); plt.savefig("figs/sample_grid.png")

# 3. 分層 80/20 切分（固定 seed）
_, va = train_test_split(df, test_size=0.2, stratify=df.Label, random_state=a.seed)
va[["ID", "Label"]].to_csv("val_split.csv", index=False)
va[["ID", "Label"]].to_csv("validation.csv", index=False)
print("val size:", len(va)); print(va.Label.value_counts().sort_index())

# 4. 確認增強不改變標籤：class 2、3 的增強樣本
tf = get_tf(256, "safe", 1)
fig, ax = plt.subplots(2, 6, figsize=(12, 4))
for r, c in enumerate([2, 3]):
    img = Image.open(f"{img_dir}/{df[df.Label == c].ID.iloc[0]}").convert("L")
    for j in range(6):
        ax[r, j].imshow(tf(img)[0], cmap="gray"); ax[r, j].axis("off")
    ax[r, 0].set_title(CLASSES[c], loc="left")
plt.tight_layout(); plt.savefig("figs/aug_check.png")
