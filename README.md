# Automated Optical Inspection (AOI) Defect Classification — README

A PyTorch image-classification project for six-class AOI defect detection on grayscale inspection images, featuring label-safe augmentation, a custom CNN baseline plus two ImageNet-pretrained backbones, a manual Grad-CAM implementation for error analysis, and an ensemble + TTA inference script.

---

## 1. What this project does

The pipeline classifies each inspection image into one of six classes: **Normal**, **Void**, **Horizontal**, **Vertical**, **Edge**, and **Particle**. Because several classes are defined *by the orientation of line features*, naive augmentation such as 90°/180°/270° rotation can silently relabel the data — this repository is built around that fact, offering a **label-safe augmentation policy** (`safe`) and an explicit **rotation control experiment** (`rot90`) to test the risk empirically.

```text
                 ┌──────────────────────────────────────────────────────┐
                 │                 data/ (train + test)                 │
                 └───────────────┬──────────────────────┬───────────────┘
                                 │                      │
                    ┌────────────▼──────────┐   ┌───────▼────────────┐
                    │ eda.py                │   │ train.py  (external│
                    │  • class counts       │   │  — see §9)         │
                    │  • sample grid        │   │  • trains models   │
                    │  • stratified 80/20   │   │  • writes best.pt  │
                    │  • aug sanity check   │   │  • writes val_preds│
                    └────────────┬──────────┘   └───────┬────────────┘
                                 │                      │
                    ┌────────────▼──────────────────────▼────────────┐
                    │  runs/<run_name>/{best.pt, val_preds.csv}      │
                    └────────────┬──────────────────────┬────────────┘
                                 │                      │
                 ┌───────────────▼────────┐   ┌─────────▼──────────────┐
                 │ analyze.py             │   │ predict.py             │
                 │  • confusion pairs     │   │  • ensemble over runs  │
                 │  • error_gallery.png   │   │  • H/V flip TTA        │
                 │  • gradcam.png         │   │  • submission.csv      │
                 └────────────────────────┘   └─────────┬──────────────┘
                                                        │
                                              ┌─────────▼──────────────┐
                                              │ results.csv (benchmark)│
                                              │ submission.csv (output)│
                                              └────────────────────────┘
```

---

## 2. Class taxonomy

| Index | Class | Visual cue | Rotation-sensitive? |
|---:|---|---|---|
| 0 | `Normal` | Clean surface, no defect | No |
| 1 | `Void` | Localized hole / missing material | No |
| 2 | `Horizontal` | Defect oriented horizontally | **Yes** |
| 3 | `Vertical` | Defect oriented vertically | **Yes** |
| 4 | `Edge` | Defect on a boundary | Partially |
| 5 | `Particle` | Foreign particle / contamination | No |

> **Label-safety rule of thumb:** any transform that can map a horizontal feature onto a vertical one (90°/270° rotation, transposition, transpose-flip) must be excluded from training *and* from test-time augmentation, otherwise the effective label distribution becomes corrupted.

---

## 3. Repository layout

| File | Summary |
|---|---|
| `common.py` | Shared utilities: the class list, deterministic seeding helpers, the augmentation factory `get_tf`, and the `AOIDataset` PyTorch `Dataset`. |
| `models.py` | Model definitions and factories: the from-scratch `BaselineCNN`, `build_model` for the three backbones, and `cam_layer` for Grad-CAM target-layer lookup. |
| `eda.py` | Exploratory data analysis script that plots class counts, a per-class sample grid, and an augmentation sanity check, and writes the stratified 80/20 validation split. |
| `analyze.py` | Post-training diagnostics script that reports the most frequent confusion pairs, renders an error gallery, and generates Grad-CAM overlays for correct and incorrect predictions. |
| `predict.py` | Inference script that loads one or more trained runs, optionally applies label-safe flip TTA, ensembles the softmax probabilities, and writes the final `submission.csv`. |
| `requirements.txt` | Pinned/minimum Python dependencies for the whole pipeline. |
| `results.csv` | Benchmark table comparing the four experiments (model, input size, augmentation policy, epochs, learning rate, validation accuracy, training time, GPU). |
| `submission.csv` | Example output in the required competition format: `ID,Label`, one row per test image in the original platform order. |

---

## 4. Requirements

`requirements.txt`:

```text
torch>=2.0
torchvision>=0.15
numpy
pandas
scikit-learn
matplotlib
pillow
```

Install:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Notes:

- A CUDA-capable GPU is strongly recommended; all benchmark runs used an **NVIDIA GeForce RTX 5060 Ti**.
- `matplotlib` is used with the headless `Agg` backend in all plotting scripts, so no display is required.
- No extra package is needed for Grad-CAM — it is implemented manually with forward/output hooks in `analyze.py`.

---

## 5. Expected data layout

```text
data/
├── train.csv                 # columns: ID, Label   (Label ∈ {0..5})
├── train_images/
│   ├── train_00000.png
│   └── ...
├── test.csv                  # column: ID          (order must be preserved)
└── test_images/
    ├── test_00000.png
    └── ...
```

- Images are read as grayscale via `Image.open(...).convert("L")`.
- `data_root` defaults to `data` in every script and can be overridden with `--data_root`.
- The bundled `submission.csv` contains **10,142 rows** (`test_00000.png` … `test_10141.png`), matching the test set order.

```text
runs/
└── <run_name>/
    ├── best.pt               # checkpoint dict: {"model", "state_dict", "img_size"}
    ├── val_preds.csv         # columns: ID, Label, Pred  (written by train.py)
    ├── error_gallery.png     # written by analyze.py
    └── gradcam.png           # written by analyze.py
```

---

## 6. Quick start

```bash
# 1) Data inspection + stratified validation split
python eda.py --data_root data --seed 42

# 2) Train (train.py is not part of this bundle; see §9 for the contract)
python train.py --model resnet18 --img_size 384 --aug safe --epochs 30 --lr 3e-4

# 3) Error analysis and Grad-CAM for one run
python analyze.py --run runs/resnet18_384_safe_e30 --data_root data

# 4) Inference — single model
python predict.py --runs runs/resnet18_384_safe_e30 --data_root data --out submission.csv

# 5) Inference — ensemble + label-safe TTA
python predict.py \
  --runs runs/resnet18_384_safe_e30 runs/efficientnet_b0_384_safe_e30 \
  --data_root data --tta --out submission.csv
```

---

## 7. File-by-file detail

<details>
<summary><b>7.1 <code>common.py</code> — utilities, augmentation, dataset</b> (click to expand)</summary>

### 7.1.1 Contents

| Symbol | Description |
|---|---|
| `CLASSES` | Ordered list `["Normal", "Void", "Horizontal", "Vertical", "Edge", "Particle"]`; index = label id. |
| `set_seed(seed=42)` | Seeds `random`, NumPy, and PyTorch (CPU + all CUDA devices) and enables deterministic cuDNN settings. |
| `seed_worker(worker_id)` | DataLoader `worker_init_fn` that re-seeds NumPy/`random` from the worker's torch seed. |
| `RandomRot90` | Custom PIL transform applying `img.rotate(90 * k)` with `k ∈ {0,1,2,3}`; exists **only** for the unsafe control experiment. |
| `get_tf(img_size, aug, in_ch)` | Builds the `Compose` pipeline for a given input size, augmentation policy, and channel count. |
| `AOIDataset` | `Dataset` returning `(tensor, label)`; reads images as grayscale and returns label `-1` when `Label` is absent (test mode). |

### 7.1.2 Augmentation policies

| `aug` value | Transforms applied | Label-safe? |
|---|---|---|
| `"none"` | Resize → (Grayscale→3ch) → ToTensor → Normalize | ✅ deterministic, used for validation/test |
| `"safe"` | Resize → RandomHorizontalFlip → RandomVerticalFlip → RandomAffine(±10°, ±5% translate) → ColorJitter(0.2, 0.2) → (Grayscale→3ch) → ToTensor → Normalize | ✅ flips and small affine shifts preserve line orientation |
| `"rot90"` | Everything in `"safe"` **plus** `RandomRot90()` | ❌ can swap `Horizontal` ↔ `Vertical` labels |

Key implementation points:

- `T.Resize((img_size, img_size))` resizes without preserving aspect ratio (no center crop), which keeps the entire field of view.
- `T.RandomAffine(..., fill=128)` pads with mid-gray, matching the grayscale normalization midpoint.
- Horizontal and vertical flips are label-safe because the defect classes are defined by **axis**, not by direction (left vs. right, up vs. down).
- 90°/270° rotations are **not** safe because they exchange the horizontal and vertical axes.
- For 3-channel backbones the single-channel image is replicated with `T.Grayscale(num_output_channels=3)` and normalized with ImageNet statistics $\mu=[0.485,0.456,0.406]$, $\sigma=[0.229,0.224,0.225]$; the 1-channel baseline uses $\mu=0.5$, $\sigma=0.5$.

### 7.1.3 Typical usage

```python
from common import CLASSES, set_seed, seed_worker, get_tf, AOIDataset

set_seed(42)

train_tf = get_tf(384, "safe", 3)   # pretrained backbone, training
val_tf   = get_tf(384, "none", 3)   # deterministic evaluation

ds = AOIDataset(df_train, "data/train_images", train_tf)

loader = torch.utils.data.DataLoader(
    ds, batch_size=32, shuffle=True, num_workers=4,
    worker_init_fn=seed_worker,
)
```

</details>

<details>
<summary><b>7.2 <code>models.py</code> — architectures and Grad-CAM layer lookup</b> (click to expand)</summary>

### 7.2.1 `BaselineCNN`

```text
Input  1 × H × W
  ├─ Conv-BN-ReLU-MaxPool  1  → 32
  ├─ Conv-BN-ReLU-MaxPool 32  → 64
  ├─ Conv-BN-ReLU-MaxPool 64  → 128
  └─ Conv-BN-ReLU-MaxPool 128 → 256
      ├─ AdaptiveAvgPool2d(1) → Flatten
      ├─ Dropout(0.3)
      └─ Linear(256 → 6)
```

Each block is `Conv2d(3×3, bias=False)` → `BatchNorm2d` → `ReLU(inplace=True)` → `MaxPool2d(2)`.

### 7.2.2 `build_model(name, num_classes=6, pretrained=True)`

| `name` | Backbone | Input channels returned | Head replacement |
|---|---|---:|---|
| `"baseline"` | `BaselineCNN` | 1 | n/a (built with `num_classes`) |
| `"resnet18"` | `torchvision.models.resnet18` | 3 | `m.fc = Linear(in_features, num_classes)` |
| `"efficientnet_b0"` | `torchvision.models.efficientnet_b0` | 3 | `m.classifier[1] = Linear(in_features, num_classes)` |

- Weights are `IMAGENET1K_V1` when `pretrained=True`, otherwise `None` (used at inference time when loading a checkpoint).
- The function returns a **tuple** `(model, in_ch)` so callers can build the matching transform pipeline.
- Raises `ValueError` for unknown model names.

### 7.2.3 `cam_layer(model, name)`

| `name` | Target layer for Grad-CAM |
|---|---|
| `"baseline"` | `model.features[-1]` (last conv-BN-ReLU-Pool block) |
| `"resnet18"` | `model.layer4` |
| `"efficientnet_b0"` | `model.features[-1]` |

```python
from models import build_model, cam_layer

model, in_ch = build_model("resnet18", num_classes=6, pretrained=True)
target = cam_layer(model, "resnet18")   # -> model.layer4
```

</details>

<details>
<summary><b>7.3 <code>eda.py</code> — data exploration and split generation</b> (click to expand)</summary>

### 7.3.1 CLI arguments

| Argument | Default | Meaning |
|---|---|---|
| `--data_root` | `data` | Directory containing `train.csv` and `train_images/`. |
| `--seed` | `42` | Seed for `set_seed` and for the stratified split. |

### 7.3.2 Outputs

| Artifact | Description |
|---|---|
| `figs/class_counts.png` | Bar chart of image count per class with numeric annotations. |
| `figs/sample_grid.png` | 6 × 5 grid: five random samples per class (row label on the left). |
| `val_split.csv` | Held-out 20% validation IDs and labels. |
| `validation.csv` | Identical copy of `val_split.csv` (convenience alias). |
| `figs/aug_check.png` | 2 × 6 grid showing six `"safe"`-augmented variants of one `Horizontal` and one `Vertical` sample. |

### 7.3.3 Split definition

```python
_, va = train_test_split(df, test_size=0.2, stratify=df.Label, random_state=a.seed)
```

- Stratified by `Label` so class proportions are preserved in the validation set.
- Deterministic for a fixed `--seed`; **every run in `results.csv` uses seed 42**, so validation accuracies are directly comparable.

### 7.3.4 Usage

```bash
python eda.py --data_root data --seed 42
```

The `aug_check.png` figure is the visual justification for the augmentation policy: if a `Horizontal` sample ever appeared rotated 90° in the grid, its label would be wrong — the `"safe"` policy is designed so that never happens.

</details>

<details>
<summary><b>7.4 <code>analyze.py</code> — confusion analysis, error gallery, Grad-CAM</b> (click to expand)</summary>

### 7.4.1 CLI arguments

| Argument | Default | Meaning |
|---|---|---|
| `--run` | *required* | Run directory, e.g. `runs/resnet18_384_safe_e30`. |
| `--data_root` | `data` | Root containing `train_images/` (the validation images live there too). |

### 7.4.2 What it requires

- `<run>/best.pt` with keys `model`, `state_dict`, `img_size`.
- `<run>/val_preds.csv` with columns `ID`, `Label` (ground truth), `Pred` (prediction).

### 7.4.3 What it produces

| Output | Description |
|---|---|
| stdout | `Top confusions (count, true, pred): [...]` — top-5 off-diagonal confusion pairs. |
| `<run>/error_gallery.png` | Up to 12 misclassified images in a 4-column grid, titled `T:<true>  P:<pred>`. |
| `<run>/gradcam.png` | 2 rows × N columns: top row = original image with `T:<true>`, bottom row = image with Grad-CAM overlay and `P:<pred>`, covering up to 4 correctly classified samples (one per class) and up to 4 misclassified samples. |

### 7.4.4 Confusion computation

The diagonal of the confusion matrix is zeroed before sorting, so only genuine errors are reported:

```python
cm = confusion_matrix(vp.Label, vp.Pred, labels=range(6))
np.fill_diagonal(cm, 0)
pairs = sorted([(cm[i, j], CLASSES[i], CLASSES[j])
                for i in range(6) for j in range(6) if cm[i, j]], reverse=True)
```

### 7.4.5 Grad-CAM (manual, no extra dependencies)

The class activates forward and output hooks on the target layer, backpropagates the score of the **predicted** class, and computes

$$
L^{c}_{\text{Grad-CAM}} = \mathrm{ReLU}\!\left(\sum_k \alpha_k^{c}\, A^k\right),
\qquad
\alpha_k^{c} = \frac{1}{H W}\sum_{i=1}^{H}\sum_{j=1}^{W} \frac{\partial y^{c}}{\partial A^{k}_{ij}}
$$

where $A^k$ is the activation map of channel $k$ at the chosen layer and $y^c$ is the logit of class $c$. The resulting map is bilinearly upsampled to the input resolution and min-max normalized to $[0,1]$:

```python
w   = self.grads.mean((2, 3), keepdim=True)
cam = F.relu((w * self.acts).sum(1, keepdim=True))
cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear").squeeze()
cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
```

### 7.4.6 Usage

```bash
python analyze.py --run runs/resnet18_384_safe_e30 --data_root data
```

</details>

<details>
<summary><b>7.5 <code>predict.py</code> — ensemble inference and TTA</b> (click to expand)</summary>

### 7.5.1 CLI arguments

| Argument | Default | Meaning |
|---|---|---|
| `--runs` | *required* (1 or more) | One or more run directories; probabilities are summed across all of them. |
| `--data_root` | `data` | Root containing `test.csv` and `test_images/`. |
| `--tta` | off | Enables horizontal + vertical flip test-time augmentation. |
| `--out` | `submission.csv` | Output CSV path. |

### 7.5.2 Behaviour

- Reads `data/test.csv` and **preserves the platform-provided ID order**.
- For each run: loads `best.pt`, rebuilds the architecture with `pretrained=False`, loads the state dict, sets `eval()`, and uses the checkpoint's own `img_size` and channel count for the transform.
- Batch size 64, `shuffle=False`, `num_workers=4`.
- With `--tta`, the prediction for each batch is the sum over the identity, horizontal-flip (`torch.flip(x, [3])`), and vertical-flip (`torch.flip(x, [2])`) views — **both flips are label-safe** for this six-class problem.

```python
pr = model(x).softmax(1)
if a.tta:
    pr = pr + model(torch.flip(x, [3])).softmax(1) \
            + model(torch.flip(x, [2])).softmax(1)
```

- Probabilities accumulate across runs (`probs = probs + torch.cat(out)`); since only `argmax` is taken, the missing normalization by the number of views/runs does not change the result.
- Prints the predicted class distribution before writing `ID,Label`.

### 7.5.3 Usage

```bash
# single model
python predict.py --runs runs/efficientnet_b0_384_safe_e30 --out submission.csv

# ensemble of two models with flip TTA
python predict.py \
  --runs runs/efficientnet_b0_384_safe_e30 runs/resnet18_384_safe_e30 \
  --tta --out submission.csv
```

</details>

<details>
<summary><b>7.6 <code>results.csv</code> — benchmark table</b> (click to expand)</summary>

| run | model | img_size | aug | epochs | lr | val_acc | train_min | gpu |
|---|---|---:|---|---:|---:|---:|---:|---|
| `baseline_256_safe_e30` | baseline | 256 | safe | 30 | 0.001 | 0.8775 | 2.1 | NVIDIA GeForce RTX 5060 Ti |
| `resnet18_384_safe_e30` | resnet18 | 384 | safe | 30 | 0.0003 | 0.996 | 5.6 | NVIDIA GeForce RTX 5060 Ti |
| `efficientnet_b0_384_safe_e30` | efficientnet_b0 | 384 | safe | 30 | 0.0003 | 0.998 | 8.6 | NVIDIA GeForce RTX 5060 Ti |
| `resnet18_384_rot90_e30` | resnet18 | 384 | rot90 | 30 | 0.0003 | 0.998 | 5.5 | NVIDIA GeForce RTX 5060 Ti |

Observations:

- The from-scratch `BaselineCNN` at 256 px reaches **87.75%**, confirming the problem is learnable without pretraining but leaves a clear gap.
- Transfer learning is decisive: `resnet18` jumps to **99.6%** and `efficientnet_b0` to **99.8%** at 384 px with the label-safe policy.
- `efficientnet_b0` is the best single model but costs ~54% more training time than `resnet18` (8.6 vs. 5.6 minutes).
- **Important caveat:** the `rot90` control run also scored **0.998**, i.e. the experiment did **not** demonstrate the expected accuracy drop on this validation split. Treat the label-safety argument as a *structural* correctness argument (a 90° rotation genuinely maps `Horizontal` to `Vertical`) rather than something this particular run proved — see §10 for how to strengthen the experiment.

</details>

---

## 8. Reported metrics

Accuracy is the headline metric in `results.csv`:

$$
\mathrm{Acc} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}\!\left[\hat{y}_i = y_i\right]
$$

Validation accuracy is measured on the stratified 20% split produced by `eda.py` with `--seed 42`, i.e. on the same `val_split.csv` for every run. For a fuller picture, per-class precision/recall can be derived from the confusion matrix already computed in `analyze.py`:

$$
P_c = \frac{TP_c}{TP_c + FP_c}, \qquad R_c = \frac{TP_c}{TP_c + FN_c}
$$

---

## 9. `train.py` contract (not included in this bundle)

`train.py` is referenced by `make`-style workflows and by the run directories, but its source is not part of the provided files. Any implementation must satisfy this contract so the rest of the pipeline works:

```text
Inputs
  --model      {baseline, resnet18, efficientnet_b0}
  --img_size   e.g. 256 or 384
  --aug        {safe, rot90}          # training-time policy
  --epochs     e.g. 30
  --lr         e.g. 1e-3 (baseline) / 3e-4 (pretrained)
  --data_root  default "data"
  --out        run directory, e.g. runs/<name>

Outputs
  <run>/best.pt       torch.save({"model": str, "state_dict": ..., "img_size": int}, path)
  <run>/val_preds.csv pandas DataFrame with columns ID, Label, Pred
```

Implementation notes that follow from `common.py` / `models.py`:

```python
import torch, pandas as pd
from torch.utils.data import DataLoader
from common import AOIDataset, get_tf, set_seed, seed_worker
from models import build_model

set_seed(42)

model, in_ch = build_model(args.model, num_classes=6, pretrained=True)
train_tf = get_tf(args.img_size, args.aug,  in_ch)
val_tf   = get_tf(args.img_size, "none",  in_ch)

train_ds = AOIDataset(train_df, "data/train_images", train_tf)
val_ds   = AOIDataset(pd.read_csv("val_split.csv"), "data/train_images", val_tf)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                          num_workers=4, worker_init_fn=seed_worker)
val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4)

opt  = torch.optim.Adam(model.parameters(), lr=args.lr)
crit = torch.nn.CrossEntropyLoss()

# ... training loop ...

torch.save({"model": args.model, "state_dict": model.state_dict(),
            "img_size": args.img_size}, f"{args.out}/best.pt")
# val_preds.csv: ID, Label, Pred  (Pred = argmax of logits)
```

---

## 10. Label-safety analysis: why `rot90` is the wrong tool

**The problem.** `Horizontal` (2) and `Vertical` (3) are defined by feature orientation. A 90° rotation turns a horizontal line into a vertical one, so `RandomRot90(p=0.75)` — the probability that at least one of a 90°/180°/270° rotation lands off-axis — degrades:

| Original label | After 0° | After 90° | After 180° | After 270° |
|---|---|---|---|---|
| `Horizontal` | `Horizontal` | `Vertical` ❌ | `Horizontal` | `Vertical` ❌ |
| `Vertical` | `Vertical` | `Horizontal` ❌ | `Vertical` | `Horizontal` ❌ |
| `Normal`, `Void`, `Particle` | unchanged | unchanged | unchanged | unchanged |
| `Edge` | unchanged | may change | unchanged | may change |

**Why the control run still scored 0.998.** Several explanations are plausible and worth testing rather than assuming:

1. **Validation leakage / same-split evaluation** — if the validation set shares acquisition session, lighting, or specimen identity with training data, the model can latch onto non-orientation cues.
2. **Label noise is a small fraction.** Only classes 2 and 3 (plus part of 4) can be corrupted, and only for 2 of the 4 rotation angles.
3. **The `safe` baseline may be at a ceiling** at 384 px with ImageNet pretraining — 0.996 vs 0.998 is within 0.2%, i.e. a handful of images.
4. **Order of transforms** — `RandomRot90` is applied after the `"safe"` block, on a PIL image, so it does corrupt the geometry as intended; the effect may simply be diluted.

**How to make the experiment conclusive:**

```bash
# (a) Evaluate the rot90-trained model against a *relabeled* validation set,
#     where the ground truth of orientation classes is rotated consistently.
# (b) Train with aug=none and evaluate on a rotated test set, reporting the
#     accuracy drop as a function of rotation angle.
# (c) Compare class-wise recall for classes 2 and 3 specifically — theorem:
#     rotation noise should hit precisely those two classes.
# (d) Increase rot90 intensity (p=1.0) and repeat with several seeds.
```

---

## 11. Error analysis workflow

```bash
for r in runs/*/; do
  python analyze.py --run "$r" --data_root data
done
```

Then inspect:

- `<run>/error_gallery.png` — are mistakes concentrated on `Horizontal` ↔ `Vertical`, or on `Edge` ↔ `Particle`? Orientation errors implicate the augmentation policy; boundary/particle errors usually implicate resolution or contrast.
- `<run>/gradcam.png` — does the model attend to the actual defect, or to a corner, a scanner artifact, or a frame edge? A CAM that lights up the background is a red flag for shortcut learning.
- The printed `Top confusions` list quantifies the same question numerically.

A healthy result looks like: high accuracy, confusions almost exclusively between visually similar defect classes, and CAM highlights centered on the physical defect.

---

## 12. Inference best practices

1. **Single model:** `runs/efficientnet_b0_384_safe_e30` — highest reported validation accuracy (0.998).
2. **Ensemble:** combine `efficientnet_b0` + `resnet18`; the script accumulates softmax probabilities across all supplied runs before taking `argmax`.
3. **TTA:** `--tta` adds horizontal and vertical flips only. Do **not** add 90° rotations to TTA — it would be the same label-corrupting mistake as in training, at inference time.
4. **Determinism:** inference transforms use `aug="none"`, so predictions are reproducible for a fixed checkpoint.

```bash
# Recommended final submission command
python predict.py \
  --runs runs/efficientnet_b0_384_safe_e30 runs/resnet18_384_safe_e30 \
  --data_root data --tta --out submission.csv
```

---

## 13. Submission format

`submission.csv` must contain exactly two columns and preserve the row order of `data/test.csv`:

```text
ID,Label
test_00000.png,1
test_00001.png,2
test_00002.png,5
...
test_10141.png,1
```

Checks before submitting:

- Row count matches `data/test.csv` (10,142 in the bundled example).
- Every `ID` appears exactly once, in the original order.
- `Label` is an integer in `[0, 5]`.
- No missing values, no extra index column.

```bash
python - <<'PY'
import pandas as pd
sub  = pd.read_csv("submission.csv")
test = pd.read_csv("data/test.csv")
assert list(sub.columns) == ["ID", "Label"]
assert len(sub) == len(test)
assert (sub.ID.values == test.ID.values).all()
assert sub.Label.between(0, 5).all()
assert sub.Label.notna().all()
print("submission OK:", len(sub), "rows")
PY
```

---

## 14. Reproducibility

- Every random source is seeded through `set_seed(42)`: Python `random`, NumPy, PyTorch CPU, and PyTorch CUDA.
- cuDNN is put in deterministic mode with `cudnn.deterministic = True` and `cudnn.benchmark = False`.
- DataLoader workers are re-seeded with `seed_worker`.
- The stratified validation split is regenerated deterministically from `eda.py --seed 42`.
- The same `val_split.csv` / `validation.csv` should be used by every run so that `results.csv` values are comparable.

```text
Environment for the benchmark: NVIDIA GeForce RTX 5060 Ti, torch>=2.0, torchvision>=0.15.
```

---

## 15. Performance summary

| Metric | Value |
|---|---|
| Best validation accuracy | 0.998 (`efficientnet_b0`, 384 px, safe aug) |
| Fastest competitive run | 5.5–5.6 min (`resnet18`, 384 px) |
| Baseline (from scratch) | 0.8775 (`baseline`, 256 px) |
| Gain from transfer learning | ≈ +12 percentage points over baseline |
| Training epochs | 30 for all listed runs |
| Learning rate | 1e-3 (baseline), 3e-4 (pretrained backbones) |

---

## 16. Known issues and caveats

| Issue | Impact | Suggested fix |
|---|---|---|
| `rot90` control run shows no degradation (0.998) | Weakens the empirical label-safety argument | Re-run against a rotation-consistent relabeled validation set; see §10. |
| `train.py` absent from the bundle | Pipeline cannot be re-trained end-to-end from these files alone | Provide or recreate it per the contract in §9. |
| `T.Resize((s, s))` ignores aspect ratio | Possible geometric distortion on non-square images | Use resize + pad, or square-pad before resize, if aspect ratio matters. |
| `val_split.csv` and `validation.csv` are duplicates | Disk clutter | Keep one and alias the other only if a downstream tool requires it. |
| Probabilities summed without normalization in `predict.py` | Harmless for `argmax`, but not calibrated probabilities | Divide by the number of runs × views if probabilities are needed downstream. |
| Validation-only evaluation | No test labels in this bundle | Rely on the competition leaderboard for true generalization estimates. |

---

## 17. FAQ / troubleshooting

<details>
<summary><b>Why not just use 90° rotation augmentation with label remapping?</b></summary>

Because remapping is only valid when the rotation is applied *consistently* to image and label — e.g. rotate a `Horizontal` image by 90° and flip its label to `Vertical`. That is possible (label-preserving cyclic augmentation), but it is easy to get wrong and it changes the class prior; this project instead sticks to strictly label-preserving transforms (`safe`) and treats any rotational augmentation as a research question (§10).
</details>

<details>
<summary><b>Which model should I ship?</b></summary>

`efficientnet_b0` at 384 px (`val_acc` 0.998) is the strongest single model in `results.csv`; ensembling it with `resnet18` plus flip TTA is the recommended final configuration (§12).
</details>

<details>
<summary><b>Why are pretrained models fed 3-channel images when the inputs are grayscale?</b></summary>

ImageNet-pretrained backbones expect 3-channel input with ImageNet statistics, so `get_tf` replicates the single channel via `Grayscale(num_output_channels=3)` and normalizes accordingly; the from-scratch baseline stays at 1 channel for efficiency.
</details>

<details>
<summary><b>Why does `analyze.py` backprop through the predicted class, not the true class?</b></summary>

Grad-CAM is meant to explain *the model's decision*. For misclassified samples, visualizing the predicted class shows what the model actually looked at when it made the mistake — which is exactly what error analysis needs.
</details>

<details>
<summary><b>Can I run the scripts on CPU?</b></summary>

Yes — every script falls back to `cuda if available else cpu`, but training the 384 px backbones on CPU will be slow; inference is feasible.
</details>

<details>
<summary><b>How do I add a new backbone?</b></summary>

Extend `build_model` in `models.py` with the new architecture and its input channel count, and add a matching entry to `cam_layer` pointing at the last convolutional stage; `predict.py` and `analyze.py` need no changes because they read `model` and `img_size` from the checkpoint.
</details>

---

## 18. Credits and license

- Architectures are provided by `torchvision` (ResNet-18, EfficientNet-B0) with ImageNet weights; the baseline CNN and the Grad-CAM routine are implemented locally.
- Add your license of choice here (e.g. MIT) before distributing this repository.
