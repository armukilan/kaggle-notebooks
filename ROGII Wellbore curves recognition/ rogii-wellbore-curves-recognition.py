# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-12-02T02:28:11.344550Z","iopub.execute_input":"2026-12-02T02:28:11.344793Z","iopub.status.idle":"2026-12-02T02:28:35.942512Z","shell.execute_reply.started":"2026-12-02T02:28:11.344772Z","shell.execute_reply":"2026-12-02T02:28:35.941827Z"}}
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')

# %% [code] {"execution":{"iopub.status.busy":"2026-12-02T02:28:35.944383Z","iopub.execute_input":"2026-12-02T02:28:35.944888Z","iopub.status.idle":"2026-12-02T02:28:35.994995Z","shell.execute_reply.started":"2026-12-02T02:28:35.944864Z","shell.execute_reply":"2026-12-02T02:28:35.994101Z"}}
# Cell 1: imports and find the data
import os, glob, json, zipfile, random, time
import numpy as np, pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS = None   # allow very tall images
import matplotlib.pyplot as plt

def find_path(name):
    hits = glob.glob(f"/kaggle/input/*/{name}") + glob.glob(f"/kaggle/input/*/*/{name}")
    assert hits, f"not found: {name}"
    return hits[0]

manifest = pd.read_csv(find_path("train_manifest.csv"), dtype={"id": str})
sample   = pd.read_csv(find_path("sample_submission.csv"), dtype={"id": str})
print(manifest.part.value_counts().head())
print(len(sample), "test wells")

# %% [code] {"execution":{"iopub.status.busy":"2026-12-02T02:28:35.996311Z","iopub.execute_input":"2026-12-02T02:28:35.996863Z","iopub.status.idle":"2026-12-02T02:28:37.084637Z","shell.execute_reply.started":"2026-12-02T02:28:35.996838Z","shell.execute_reply":"2026-12-02T02:28:37.083685Z"}}
# Cell 2: look at one training well

part = "b01"
wid = manifest[manifest.part == part].id.iloc[0]
img_path  = f"{find_path('train_images_' + part)}/{wid}.tif"
mask_path = f"{find_path('train_masks_' + part)}/{wid}.png"

img = Image.open(img_path)
mask = np.array(Image.open(mask_path)) > 0
print("image size (w,h):", img.size, " mask shape:", mask.shape)

rows = np.where(mask.any(axis=1))[0]
y0 = int(rows[len(rows)//2]); y1 = y0 + 800   # a window that has curves
crop = img.crop((0, y0, img.size[0], y1)).convert("RGB")

fig, ax = plt.subplots(1, 2, figsize=(12, 8))
ax[0].imshow(crop); ax[0].set_title("scan")
ax[1].imshow(mask[y0:y1], cmap="gray"); ax[1].set_title("annotated curves")
plt.show()

# %% [code] {"execution":{"iopub.status.busy":"2026-12-02T02:28:55.777633Z","iopub.execute_input":"2026-12-02T02:28:55.778518Z","iopub.status.idle":"2026-12-02T02:33:19.976614Z","shell.execute_reply.started":"2026-12-02T02:28:55.778489Z","shell.execute_reply":"2026-12-02T02:33:19.975853Z"}}
# Cell 3: build training crops

SIZE = 256
def get_crops(wid, part, n=8):
    img  = Image.open(f"{find_path('train_images_' + part)}/{wid}.tif")
    mask = np.array(Image.open(f"{find_path('train_masks_' + part)}/{wid}.png")) > 0
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    X, Y = [], []
    for _ in range(n):
        if len(ys) > 0 and random.random() < 0.8:
            k = random.randrange(len(ys)); cy, cx = ys[k], xs[k]
        else:
            cy, cx = random.randrange(H), random.randrange(W)
        y0 = int(np.clip(cy - SIZE//2, 0, H - SIZE)); x0 = int(np.clip(cx - SIZE//2, 0, W - SIZE))
        X.append(np.array(img.crop((x0, y0, x0+SIZE, y0+SIZE)).convert("RGB")))
        Y.append(mask[y0:y0+SIZE, x0:x0+SIZE])
    return X, Y

train_ids = manifest[manifest.part == "b01"].id.tolist()
random.seed(0); random.shuffle(train_ids)
train_ids = train_ids[:150]            # start small; increase later

Xs, Ys = [], []
t = time.time()
for i, wid in enumerate(train_ids):
    try:
        x, y = get_crops(wid, "b01"); Xs += x; Ys += y
    except Exception as e:
        print("skip", wid, e)
    if i % 25 == 0: print(i, len(Xs), f"{time.time()-t:.0f}s")

Xs = np.stack(Xs); Ys = np.stack(Ys)
print(Xs.shape, Ys.shape, "curve pixel share:", Ys.mean())

# %% [code] {"execution":{"iopub.status.busy":"2026-12-02T02:33:26.925426Z","iopub.execute_input":"2026-12-02T02:33:26.925906Z","iopub.status.idle":"2026-12-02T02:33:33.582178Z","shell.execute_reply.started":"2026-12-02T02:33:26.925876Z","shell.execute_reply":"2026-12-02T02:33:33.581392Z"}}
# Cell 4: a small U-Net
import torch, torch.nn as nn, torch.nn.functional as F
device = "cuda" if torch.cuda.is_available() else "cpu"

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))

class UNet(nn.Module):
    def __init__(self, c=(16, 32, 64, 128)):
        super().__init__()
        self.e1, self.e2, self.e3 = block(3, c[0]), block(c[0], c[1]), block(c[1], c[2])
        self.mid = block(c[2], c[3])
        self.d3, self.d2, self.d1 = block(c[3]+c[2], c[2]), block(c[2]+c[1], c[1]), block(c[1]+c[0], c[0])
        self.out = nn.Conv2d(c[0], 1, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        m = self.mid(F.max_pool2d(e3, 2))
        up = lambda a: F.interpolate(a, scale_factor=2, mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([up(m), e3], 1))
        d2 = self.d2(torch.cat([up(d3), e2], 1))
        d1 = self.d1(torch.cat([up(d2), e1], 1))
        return self.out(d1)

model = UNet().to(device)
print(sum(p.numel() for p in model.parameters()), "parameters")

# %% [code] {"execution":{"iopub.status.busy":"2026-12-02T02:33:44.859519Z","iopub.execute_input":"2026-12-02T02:33:44.860337Z","iopub.status.idle":"2026-12-02T02:36:45.290917Z","shell.execute_reply.started":"2026-12-02T02:33:44.860310Z","shell.execute_reply":"2026-12-02T02:36:45.290195Z"}}
# Cell 5: train
EPOCHS, BS = 10, 16
opt = torch.optim.Adam(model.parameters(), 1e-3)
pos_w = torch.tensor(15.0, device=device)   # curves are rare pixels, so weight them up

Xt = torch.from_numpy(Xs).permute(0, 3, 1, 2)    # uint8, N,3,H,W
Yt = torch.from_numpy(Ys).float().unsqueeze(1)

for ep in range(EPOCHS):
    model.train(); perm = torch.randperm(len(Xt)); total = 0
    for i in range(0, len(perm), BS):
        idx = perm[i:i+BS]
        x = Xt[idx].float().div(255).to(device); y = Yt[idx].to(device)
        if random.random() < 0.5: x, y = x.flip(3), y.flip(3)   # simple augmentation
        loss = F.binary_cross_entropy_with_logits(model(x), y, pos_weight=pos_w)
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() * len(idx)
    print(f"epoch {ep+1}: loss {total/len(Xt):.4f}")

torch.save(model.state_dict(), "unet.pth")

# %% [code] {"execution":{"iopub.status.busy":"2026-12-02T02:37:04.644202Z","iopub.execute_input":"2026-12-02T02:37:04.645180Z","iopub.status.idle":"2026-12-02T02:37:05.069832Z","shell.execute_reply.started":"2026-12-02T02:37:04.645151Z","shell.execute_reply":"2026-12-02T02:37:05.068867Z"}}
# Cell 6: from prediction to curves

# We read each well in strips of 1600 rows (the same windows the metric uses), predict, thin to 1-pixel lines, and turn each connected line into a polyline.

from skimage.morphology import skeletonize
from skimage.measure import label

def predict_strip(strip_rgb):
    H, W, _ = strip_rgb.shape
    ph, pw = (-H) % 8, (-W) % 8
    x = torch.from_numpy(strip_rgb).permute(2, 0, 1).float().div(255)[None]
    x = F.pad(x, (0, pw, 0, ph), mode="replicate").to(device)
    with torch.no_grad():
        p = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    return p[:H, :W]

def strip_to_curves(prob, y_offset, thr=0.5, min_len=50, step=5):
    skel = skeletonize(prob > thr)
    lab = label(skel, connectivity=2)
    curves = []
    for k in range(1, lab.max() + 1):
        ys, xs = np.nonzero(lab == k)
        if ys.max() - ys.min() < min_len: continue
        pts = []
        for y in range(ys.min(), ys.max() + 1, step):   # one x per row (curves run top to bottom)
            m = (ys >= y) & (ys < y + step)
            if m.any(): pts.append([int(xs[m].mean()), int(y + y_offset)])
        if len(pts) >= 2: curves.append(pts)
    return curves

def trace_well(path, window=1600):
    img = Image.open(path); W, H = img.size
    model.eval(); curves = []
    for y0 in range(0, H, window):
        strip = np.array(img.crop((0, y0, W, min(y0 + window, H))).convert("RGB"))
        curves += strip_to_curves(predict_strip(strip), y0)
    curves.sort(key=lambda c: len(c), reverse=True)
    return curves[:300]            # competition limit: 300 curves per well

# %% [code] {"execution":{"iopub.status.busy":"2026-12-02T02:41:19.328358Z","iopub.execute_input":"2026-12-02T02:41:19.328663Z","iopub.status.idle":"2026-12-02T02:41:19.333171Z","shell.execute_reply.started":"2026-12-02T02:41:19.328639Z","shell.execute_reply":"2026-12-02T02:41:19.332381Z"}}
# Cell 7: check on a validation well (batch 12) with the official metric

# import sys
# sys.path.insert(0, os.path.dirname(find_path("metric.py")))
# import metric

# sol_all = pd.read_csv(find_path("train_curves_b12.csv"), dtype={"id": str})
# val = sol_all.head(5).copy(); val["Usage"] = "Public"

# pred = {}
# for wid in val.id:
#     t = time.time()
#     pred[wid] = trace_well(f"{find_path('train_images_b12')}/{wid}.tif")
#     print(wid, len(pred[wid]), "curves", f"{time.time()-t:.0f}s")

# my_sub = pd.DataFrame({"id": val.id, "curves": [json.dumps(pred[i], separators=(",", ":")) for i in val.id]})
# print("score:", metric.score(val, my_sub, "id"))

# %% [code] {"execution":{"iopub.status.busy":"2026-12-02T02:41:22.471729Z","iopub.execute_input":"2026-12-02T02:41:22.472043Z","iopub.status.idle":"2026-12-02T02:46:50.382456Z","shell.execute_reply.started":"2026-12-02T02:41:22.472001Z","shell.execute_reply":"2026-12-02T02:46:50.381455Z"}}
# Cell 8: predict the test set and write the submission

# First try 3 wells to check the timing, then set LIMIT = None for the full run.

LIMIT = 3          # change to None for all 1000 wells

test_dirs = [find_path("test_images_01"), find_path("test_images_02")]
def test_path(wid):
    for d in test_dirs:
        p = f"{d}/{wid}.tif"
        if os.path.exists(p): return p

curves_by_id = {}
ids = sample.id.tolist()[:LIMIT]
t = time.time()
for i, wid in enumerate(ids):
    try: curves_by_id[wid] = trace_well(test_path(wid))
    except Exception as e: print("failed", wid, e); curves_by_id[wid] = []
    if i % 10 == 0: print(i, f"{time.time()-t:.0f}s")

sub = pd.DataFrame({"id": sample["id"],
                    "curves": [json.dumps(curves_by_id.get(i, []), separators=(",", ":")) for i in sample["id"]]})
with zipfile.ZipFile("submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("submission.csv", sub.to_csv(index=False))
print("saved", os.path.getsize("submission.csv.zip") / 1e6, "MB")