import argparse
import pandas as pd, torch
from torch.utils.data import DataLoader
from common import get_tf, AOIDataset
from models import build_model

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)   # 可放多個 run 做 ensemble
p.add_argument("--data_root", default="data")
p.add_argument("--tta", action="store_true")         # 只用水平/垂直翻轉（標籤安全）
p.add_argument("--out", default="submission.csv")
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

test_df = pd.read_csv(f"{a.data_root}/test.csv")      # 保留平台給的 ID 順序
probs = 0
for run in a.runs:
    ck = torch.load(f"{run}/best.pt", map_location=dev)
    model, in_ch = build_model(ck["model"], pretrained=False)
    model.load_state_dict(ck["state_dict"]); model.to(dev).eval()
    dl = DataLoader(AOIDataset(test_df[["ID"]], f"{a.data_root}/test_images",
                               get_tf(ck["img_size"], "none", in_ch)),
                    batch_size=64, shuffle=False, num_workers=4)
    out = []
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(dev)
            pr = model(x).softmax(1)
            if a.tta:
                pr = pr + model(torch.flip(x, [3])).softmax(1) \
                        + model(torch.flip(x, [2])).softmax(1)
            out.append(pr.cpu())
    probs = probs + torch.cat(out)

test_df["Label"] = probs.argmax(1).numpy()
test_df[["ID", "Label"]].to_csv(a.out, index=False)
print(test_df.Label.value_counts().sort_index())
