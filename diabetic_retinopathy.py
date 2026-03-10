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
# ================================
# CELL 1 — Config, imports, speed flags, cache setup
# ================================
import os, gc, math, random, warnings, time
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score, f1_score, accuracy_score

import albumentations as A
from albumentations.pytorch import ToTensorV2

import torchvision
from torchvision import models

# ---- Paths (DDR dataset) ----
COMP_DIR  = "/kaggle/input/ddrdataset"
TRAIN_DIR = f"{COMP_DIR}/DR_grading/DR_grading"   # images folder (e.g. 007-0004-000.jpg)
TEST_DIR  = f"{COMP_DIR}/test_images"             # optional
CSV_PATH  = f"{COMP_DIR}/DR_grading.csv"          # if present

# ---- Repro ----
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

# ---- Device ----
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ---- Paper-compliant core + speed-optimized training ----
IMG_SIZE_TRAIN = 512              # training/inference size
DO_FINETUNE768 = False            # you can set True later
USE_EMA = False
USE_TTA = True
TTA_N = 5

# Preprocessing selection (ROI + Bilateral + CLAHE + Normalize)
USE_BILATERAL = True
USE_CLAHE     = True

# Training knobs (speed profile)
N_FOLDS    = 3
EPOCHS_512 = 6
BATCH_SIZE = 16
LR = 3e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTH = 0.05

# Dataloader workers
NUM_WORKERS = 2  # safe for Kaggle

# ---- Speed flags ----
import torch.backends.cudnn as cudnn
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
cudnn.allow_tf32 = True
cudnn.benchmark  = True
CHANNELS_LAST    = True

# ---- Disk cache (train + test) ----
CACHE_SIZE = 512   # you chose 512px cache
CACHE_DIR  = "/kaggle/temp/ddr_cache_512"
CACHE_TRAIN_DIR = os.path.join(CACHE_DIR, "train")
CACHE_TEST_DIR  = os.path.join(CACHE_DIR, "test")
os.makedirs(CACHE_TRAIN_DIR, exist_ok=True)
os.makedirs(CACHE_TEST_DIR,  exist_ok=True)

os.makedirs("checkpoints", exist_ok=True)

# FT finetune knobs (these were missing in original; set reasonable defaults)
FT_EPOCHS = 3
IMG_SIZE_FT = 768
FT_BS = 8
FT_LR = 1e-5
# ================================
# CELL 2 — Preprocessing + cache utilities
# ================================
def crop_center_retina(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    h0, w0 = img.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w0, x + w), min(h0, y + h)
    crop = img[y1:y2, x1:x2]
    return crop if crop.size else img

def noise_reduce(img):
    if USE_BILATERAL:
        return cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
    return img

def apply_clahe(img):
    if not USE_CLAHE:
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l2 = clahe.apply(l)
    img2 = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
    return img2

def preprocess_core(img_bgr):
    # ROI -> bilateral -> CLAHE -> RGB -> resize to CACHE_SIZE with padding
    img = crop_center_retina(img_bgr)
    img = noise_reduce(img)
    img = apply_clahe(img)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # resize long side to CACHE_SIZE while keeping aspect, then pad to square
    h, w = img.shape[:2]
    scale = CACHE_SIZE / max(h, w)
    if scale != 1.0:
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    h2, w2 = img.shape[:2]
    top = (CACHE_SIZE - h2) // 2
    bottom = CACHE_SIZE - h2 - top
    left = (CACHE_SIZE - w2) // 2
    right = CACHE_SIZE - w2 - left
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0,0,0))
    return img

def cache_write_rgb(cache_path, img_rgb):
    # Save as PNG
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(cache_path, img_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])

def cache_read_rgb(cache_path):
    img_bgr = cv2.imread(cache_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(cache_path)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def raw_image_path(img_dir, img_id):
    p = f"{img_dir}/{img_id}.png"
    if not os.path.exists(p):
        p = f"{img_dir}/{img_id}.jpg"
    if not os.path.exists(p):
        p = f"{img_dir}/{img_id}.jpeg"
    return p
# ================================
# CELL 3 — Cached Dataset (train + test) with balanced fast augs
# ================================
class DRDataset(Dataset):
    def __init__(self, df, img_dir, size=IMG_SIZE_TRAIN, mode="train"):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.size = size
        self.mode = mode

        # choose cache subdir by source
        # if TRAIN_DIR and img_dir point to same realpath, use train cache else test cache
        try:
            samefile = os.path.samefile(img_dir, TRAIN_DIR)
        except Exception:
            samefile = (os.path.abspath(img_dir) == os.path.abspath(TRAIN_DIR))
        self.cache_dir = CACHE_TRAIN_DIR if samefile else CACHE_TEST_DIR

        if mode == "train":
            self.tf = A.Compose([
                A.RandomResizedCrop(size=(size, size), scale=(0.92, 1.0), ratio=(0.95, 1.05)),
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.02, scale_limit=0.06, rotate_limit=8, p=0.4),
                A.RandomBrightnessContrast(p=0.35, brightness_limit=0.12, contrast_limit=0.12),
                A.Normalize(),
                ToTensorV2(),
            ], p=1.0)
        else:
            self.tf = A.Compose([
                A.LongestMaxSize(max_size=size),
                A.PadIfNeeded(min_height=size, min_width=size, border_mode=cv2.BORDER_CONSTANT, value=0),
                A.Normalize(),
                ToTensorV2(),
            ], p=1.0)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        img_id = r["id_code"]

        cache_path = os.path.join(self.cache_dir, f"{img_id}.png")
        if os.path.exists(cache_path):
            img = cache_read_rgb(cache_path)
        else:
            raw_path = raw_image_path(self.img_dir, img_id)
            img_bgr = cv2.imread(raw_path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise FileNotFoundError(raw_path)
            img = preprocess_core(img_bgr)  # ROI + bilateral + CLAHE + pad/resize to CACHE_SIZE
            cache_write_rgb(cache_path, img)

        img = self.tf(image=img)["image"]

        # return (img, label) or (img, id) if no label; adapter ensures diagnosis exists when needed
        if "diagnosis" in r:
            return img, int(r["diagnosis"])
        else:
            return img, img_id
# ================================
# CELL 4 — CBAM + ResNet-50 (torchvision) and model builder
# ================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu(self.fc1(self.avg(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max(x))))
        return self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=(kernel_size-1)//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, channels, ratio=16, k=7):
        super().__init__()
        self.ca = ChannelAttention(channels, ratio)
        self.sa = SpatialAttention(k)
    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x

class ResNet50_CBAM_TV(nn.Module):
    """Torchvision ResNet-50 with CBAM after layer3 and layer4; 5-class head."""
    def __init__(self, num_classes=5, try_pretrained=True):
        super().__init__()
        weights = None
        if try_pretrained:
            try:
                weights = models.ResNet50_Weights.IMAGENET1K_V1
                backbone = models.resnet50(weights=weights)
            except Exception:
                backbone = models.resnet50(weights=None)
        else:
            backbone = models.resnet50(weights=None)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.cbam3 = CBAM(1024)
        self.cbam4 = CBAM(2048)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.2)
        self.fc   = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.cbam3(x)
        x = self.layer4(x); x = self.cbam4(x)
        x = self.pool(x).flatten(1)
        x = self.drop(x)
        x = self.fc(x)
        return x

def build_model(num_classes=5, try_pretrained=True):
    m = ResNet50_CBAM_TV(num_classes=num_classes, try_pretrained=try_pretrained).to(DEVICE)
    if CHANNELS_LAST:
        m = m.to(memory_format=torch.channels_last)
    try:
        m = torch.compile(m, mode="max-autotune")
    except Exception:
        pass
    return m
# ================================
# CELL 5 — Loss, scheduler, metrics, fast helpers
# ================================
class LabelSmoothingCE(nn.Module):
    def __init__(self, eps=0.05, weight=None):
        super().__init__()
        self.eps = eps
        self.weight = weight
    def forward(self, logits, target):
        n = logits.size(-1)
        log_p = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            true = torch.zeros_like(log_p)
            true.fill_(self.eps/(n-1))
            true.scatter_(1, target.unsqueeze(1), 1 - self.eps)
        loss = (-true * log_p)
        if self.weight is not None:
            w = self.weight[target].unsqueeze(1)
            loss = loss * w
        return loss.sum(dim=1).mean()

def cosine_with_warmup(optimizer, steps, warmup):
    def f(step):
        if step < warmup:
            return float(step) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)

def compute_scores(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    f1m = f1_score(y_true, y_pred, average="macro")
    return acc, qwk, f1m

def _to_device_fast(x):
    x = x.to(DEVICE, non_blocking=True)
    if CHANNELS_LAST:
        x = x.contiguous(memory_format=torch.channels_last)
    return x

def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total = 0.0
    for imgs, targets in loader:
        imgs = _to_device_fast(imgs)
        targets = targets.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast():
            logits = model(imgs)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update()

        total += loss.item() * imgs.size(0)
    return total / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, targs = [], []
    for imgs, targets in loader:
        imgs = _to_device_fast(imgs)
        logits = model(imgs)
        pred = logits.softmax(1).argmax(1).cpu().numpy()
        preds.extend(pred); targs.extend(targets.numpy())
    return compute_scores(np.array(targs), np.array(preds))

@torch.no_grad()
def predict_tta(model, loader, tta_n=5):
    model.eval()
    preds = []
    for imgs, _ in loader:
        imgs = _to_device_fast(imgs)
        logits_sum = torch.zeros((imgs.size(0), 5), device=DEVICE)
        for _ in range(tta_n):
            aug = imgs.flip(-1) if random.random() < 0.5 else imgs
            logits_sum += model(aug)
        pred = (logits_sum/tta_n).softmax(1).argmax(1).cpu().numpy()
        preds.extend(pred)
    return preds
# ================================
# CELL 6 — DDR label/adapter + pseudo-labeling fallback
# ================================
from torch.utils.data import WeightedRandomSampler
from sklearn.cluster import KMeans
from torchvision import transforms as T

# Utility: list images
def list_images_from_dir(img_dir):
    exts = (".png", ".jpg", ".jpeg")
    if not os.path.exists(img_dir):
        return []
    files = [f for f in os.listdir(img_dir) if f.lower().endswith(exts)]
    files = sorted(files)
    return files

print("Looking for DDR files at:", COMP_DIR)
print("TRAIN_DIR exists?", os.path.exists(TRAIN_DIR))
print("CSV_PATH exists?", os.path.exists(CSV_PATH))

# Try to load CSV with labels if present
if os.path.exists(CSV_PATH):
    df = pd.read_csv(CSV_PATH)
    # normalize columns
    if "id_code" not in df.columns:
        for c in df.columns:
            if "image" in c.lower() or "id" in c.lower():
                df = df.rename(columns={c: "id_code"})
                break
    if "diagnosis" not in df.columns:
        for c in df.columns:
            if "grade" in c.lower() or "level" in c.lower() or "label" in c.lower():
                df = df.rename(columns={c: "diagnosis"})
                break
    df["id_code"] = df["id_code"].astype(str).apply(lambda s: os.path.splitext(os.path.basename(s))[0])
    df = df.reset_index(drop=True)
    if "diagnosis" in df.columns:
        df["diagnosis"] = df["diagnosis"].astype(int)
        has_real_labels = True
    else:
        has_real_labels = False
else:
    files = list_images_from_dir(TRAIN_DIR)
    if not files:
        raise FileNotFoundError(f"No images found in TRAIN_DIR ({TRAIN_DIR}).")
    df = pd.DataFrame({"id_code": [os.path.splitext(f)[0] for f in files]})
    has_real_labels = False
    print(f"No CSV found. Created df from {len(df)} images in {TRAIN_DIR}.")

# If no real labels -> pseudo labeling
if not has_real_labels:
    print("No ground-truth labels detected. Running UNSUPERVISED pseudo-labeling (ResNet50 features -> KMeans).")
    tmp_ds = DRDataset(df, TRAIN_DIR, size=IMG_SIZE_TRAIN, mode="valid")
    tmp_dl = DataLoader(tmp_ds, batch_size=32, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # feature extractor
    backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    feat_extractor = nn.Sequential(*list(backbone.children())[:-1]).to(DEVICE)
    feat_extractor.eval()

    feats = []
    img_ids = []
    with torch.no_grad():
        for imgs, ids in tqdm(tmp_dl, desc="Extract feats"):
            imgs = imgs.to(DEVICE)
            if CHANNELS_LAST:
                imgs = imgs.contiguous(memory_format=torch.channels_last)
            f = feat_extractor(imgs)
            f = f.flatten(1).cpu().numpy()
            feats.append(f)
            img_ids.extend(list(ids))
    feats = np.vstack(feats)
    print("Feature matrix shape:", feats.shape)

    n_clusters = 5
    print("Running KMeans (k=%d)." % n_clusters)
    km = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=16)
    km.fit(feats)
    cluster_ids = km.predict(feats)
    dists = km.transform(feats)
    assigned_centroid_dist = dists[np.arange(len(feats)), cluster_ids]

    conf = np.zeros(len(assigned_centroid_dist), dtype=float)
    for k in range(n_clusters):
        idxk = np.where(cluster_ids == k)[0]
        if len(idxk) == 0:
            continue
        vals = assigned_centroid_dist[idxk]
        vmax, vmin = vals.max(), vals.min()
        if vmax == vmin:
            conf[idxk] = 1.0
        else:
            conf[idxk] = 1.0 - (vals - vmin) / (vmax - vmin)

    pseudo_df = pd.DataFrame({
        "id_code": img_ids,
        "pseudo_label": cluster_ids,
        "pseudo_conf": conf
    })

    CONF_THRESH = 0.55
    confident = pseudo_df[pseudo_df["pseudo_conf"] >= CONF_THRESH]
    print(f"Confident pseudo-labeled samples >={CONF_THRESH}: {len(confident)}/{len(pseudo_df)}")
    if len(confident) < max(100, 0.05 * len(pseudo_df)):
        CONF_THRESH = 0.35
        confident = pseudo_df[pseudo_df["pseudo_conf"] >= CONF_THRESH]
        print(f"Lowered CONF_THRESH to {CONF_THRESH}. confident samples: {len(confident)}")

    if len(confident) < 50:
        print("Confident set too small. Falling back to labeling ALL pseudo labels.")
        use_df = pseudo_df.copy().rename(columns={"pseudo_label": "diagnosis"})
    else:
        use_df = confident.copy().rename(columns={"pseudo_label": "diagnosis"})

    df = use_df[["id_code", "diagnosis"]].reset_index(drop=True)
    df["diagnosis"] = df["diagnosis"].astype(int)
    print("Pseudo-labeled df ready. Sample:")
    print(df.head())

# Recompute counts & sample_weights for sampler
counts = df["diagnosis"].value_counts().sort_index()
class_weights = 1.0 / counts
sample_weights = df["diagnosis"].map(class_weights).values

print("Dataset shape:", df.shape)
print("Class counts:", counts.to_dict())
print("Class weights used for sampling:", class_weights.to_dict())
# ================================
# CELL 7 — Balanced Training with WeightedRandomSampler + Cache + TTA OOF
# ================================
print(f"[FAST/CACHED + BALANCED] folds={N_FOLDS}, epochs={EPOCHS_512}, bs={BATCH_SIZE}, size={IMG_SIZE_TRAIN}, tta={USE_TTA}")

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof_preds = np.zeros(len(df), dtype=int)
oof_targs = df["diagnosis"].values
fold_scores = []

for fold, (tr_idx, va_idx) in enumerate(skf.split(df["id_code"], df["diagnosis"])):
    print(f"\n================ FOLD {fold+1}/{N_FOLDS} ================")
    t_fold = time.time()

    df_tr = df.iloc[tr_idx].copy()
    df_va = df.iloc[va_idx].copy()

    ds_tr = DRDataset(df_tr, TRAIN_DIR, size=IMG_SIZE_TRAIN, mode="train")
    ds_va = DRDataset(df_va, TRAIN_DIR, size=IMG_SIZE_TRAIN, mode="valid")

    # WeightedRandomSampler for Balanced Training
    train_sampler = WeightedRandomSampler(
        weights=sample_weights[tr_idx],
        num_samples=len(tr_idx),
        replacement=True
    )

    try:
        dl_tr = DataLoader(
            ds_tr,
            batch_size=BATCH_SIZE,
            sampler=train_sampler,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=2,
            drop_last=True
        )
        dl_va = DataLoader(
            ds_va,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=2
        )
    except TypeError:
        dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
        dl_va = DataLoader(ds_va, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = build_model(num_classes=5, try_pretrained=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched_steps = EPOCHS_512 * len(dl_tr)
    scheduler   = cosine_with_warmup(optimizer, steps=sched_steps, warmup=int(0.1 * sched_steps))
    scaler      = GradScaler()
    criterion   = LabelSmoothingCE(eps=LABEL_SMOOTH, weight=None)

    best_qwk = -1.0
    best_path = f"checkpoints/fold{fold}_best.pth"

    # Train @512
    for ep in range(EPOCHS_512):
        t_ep = time.time()
        tr_loss = train_one_epoch(model, dl_tr, optimizer, criterion, scaler)
        scheduler.step()
        acc, qwk, f1m = evaluate(model, dl_va)

        print(f"Ep {ep+1:02d}/{EPOCHS_512} | {time.time()-t_ep:5.1f}s | loss {tr_loss:.4f} | acc {acc:.4f} | qwk {qwk:.4f} | f1 {f1m:.4f}")

        if qwk > best_qwk:
            best_qwk = qwk
            torch.save(model.state_dict(), best_path)

    # OOF with TTA
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    dl_va_eval = DataLoader(
        DRDataset(df_va, TRAIN_DIR, size=IMG_SIZE_TRAIN, mode="valid"),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )

    preds = predict_tta(model, dl_va_eval, tta_n=TTA_N) if USE_TTA else None
    if preds is None:
        preds = []
        model.eval()
        for imgs, _ in dl_va_eval:
            imgs = imgs.to(DEVICE, non_blocking=True)
            if CHANNELS_LAST:
                imgs = imgs.contiguous(memory_format=torch.channels_last)
            logits = model(imgs)
            preds.extend(logits.softmax(1).argmax(1).cpu().numpy())

    oof_preds[va_idx] = np.array(preds)
    acc, qwk, f1m = compute_scores(df_va["diagnosis"].values, oof_preds[va_idx])
    print(f"FOLD {fold+1} DONE in {(time.time()-t_fold)/60:.1f} min | acc {acc:.4f} | qwk {qwk:.4f} | f1 {f1m:.4f}")
    fold_scores.append((acc, qwk, f1m))

print("\n================ OOF RESULTS ================")
acc = accuracy_score(oof_targs, oof_preds)
qwk = cohen_kappa_score(oof_targs, oof_preds, weights="quadratic")
f1m = f1_score(oof_targs, oof_preds, average="macro")
print(f"OOF | acc {acc:.4f} | qwk {qwk:.4f} | f1 {f1m:.4f}")

print("Folders:", os.listdir())
if "checkpoints" in os.listdir():
    print("Checkpoint files:", os.listdir("checkpoints"))
else:
    print("No checkpoints folder found.")
# ================================
# CELL 8 — Stage-3 Finetune at 768px (Balanced Base)
# ================================
print("[FT768-BAL] Starting Stage-3 Finetune at 768px")

os.makedirs("checkpoints", exist_ok=True)

# Store all fold indices FIRST
fold_indices = list(skf.split(df["id_code"], df["diagnosis"]))

for fold in range(N_FOLDS):
    print(f"\n[FT768-BAL] Fold {fold} Loading balanced checkpoint...")
    tr_idx, va_idx = fold_indices[fold]

    base_path = f"checkpoints/fold{fold}_best.pth"   # Balanced checkpoint
    ft_path   = f"checkpoints/fold{fold}_best_ft768_bal.pth"  # New filename

    model = build_model(num_classes=5, try_pretrained=False)
    model.load_state_dict(torch.load(base_path, map_location=DEVICE))
    model.to(DEVICE)

    # Datasets for finetune
    ds_tr = DRDataset(df.iloc[tr_idx].copy(), TRAIN_DIR, size=IMG_SIZE_FT, mode="train")
    ds_va = DRDataset(df.iloc[va_idx].copy(), TRAIN_DIR, size=IMG_SIZE_FT, mode="valid")

    # Weighted sampling reused for fine-tuning
    train_sampler = WeightedRandomSampler(
        weights=sample_weights[tr_idx],
        num_samples=len(tr_idx),
        replacement=True
    )

    dl_tr = DataLoader(ds_tr, batch_size=FT_BS, sampler=train_sampler, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=FT_BS, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=FT_LR, weight_decay=WEIGHT_DECAY)
    sched_steps = FT_EPOCHS * len(dl_tr)
    scheduler = cosine_with_warmup(optimizer, steps=sched_steps, warmup=int(0.15 * sched_steps))
    scaler = GradScaler()
    criterion = LabelSmoothingCE(eps=LABEL_SMOOTH)

    best_qwk = -1
    print(f"[FT768-BAL] Fold {fold} training...")

    for ep in range(FT_EPOCHS):
        t_ep = time.time()
        tr_loss = train_one_epoch(model, dl_tr, optimizer, criterion, scaler)
        scheduler.step()
        acc, qwk, f1m = evaluate(model, dl_va)
        print(f"[FT768-BAL] Fold {fold} Ep {ep+1}/{FT_EPOCHS} | {time.time()-t_ep:5.1f}s | loss {tr_loss:.4f} | acc {acc:.4f} | qwk {qwk:.4f} | f1 {f1m:.4f}")

        if qwk > best_qwk:
            best_qwk = qwk
            torch.save(model.state_dict(), ft_path)

    print(f"[FT768-BAL] Fold {fold} best QWK after finetune: {best_qwk:.4f}")

print("[FT768-BAL] Finetune complete.")
