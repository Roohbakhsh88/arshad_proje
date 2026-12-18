import os
import csv
import json
import time
import math
import random
import argparse
import platform
from pathlib import Path

import yaml
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import torchvision


# =========================
# Reproducibility / Device
# =========================

def set_seed(seed: int = 3407, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


# =========================
# Dataset
# =========================

class MVTecAD2Dataset(Dataset):
    """
    Expected structure (typical):
      root/category/train/good/*.png
      root/category/test/good/*.png
      root/category/test/<defect_type>/*.png
      root/category/ground_truth/<defect_type>/*.png
    """
    def __init__(self, root, category, split="train", image_resize=256, image_crop=224):
        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_resize = image_resize
        self.image_crop = image_crop

        self.category_dir = self.root / self.category
        if not self.category_dir.exists():
            raise FileNotFoundError(f"Category directory not found: {self.category_dir}")

        self.tf = transforms.Compose([
            transforms.Resize(image_resize, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(image_crop),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.mask_tf = transforms.Compose([
            transforms.Resize(image_resize, interpolation=transforms.InterpolationMode.NEAREST),
            transforms.CenterCrop(image_crop),
        ])

        self.items = self._build_index()

        if len(self.items) == 0:
            raise RuntimeError(
                f"No samples found for category='{self.category}', split='{self.split}' "
                f"under {self.category_dir}"
            )

    def _img_files(self, folder: Path):
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        if not folder.exists():
            return []
        return sorted([p for p in folder.rglob("*") if p.suffix.lower() in exts])

    def _find_mask_for_test_image(self, img_path: Path, defect_type: str):
        """
        Try common MVTec-style naming patterns for masks.
        """
        gt_dir = self.category_dir / "ground_truth" / defect_type
        if not gt_dir.exists():
            return None

        stem = img_path.stem
        candidates = [
            gt_dir / f"{stem}_mask.png",
            gt_dir / f"{stem}.png",
            gt_dir / f"{stem}_mask.jpg",
            gt_dir / f"{stem}.jpg",
            gt_dir / f"{stem}_mask.bmp",
            gt_dir / f"{stem}.bmp",
        ]
        for c in candidates:
            if c.exists():
                return c

        masks = sorted(gt_dir.glob(f"{stem}*"))
        if len(masks) > 0:
            return masks[0]

        return None

    def _build_index(self):
        items = []

        if self.split == "train":
            train_good = self.category_dir / "train" / "good"
            for img_path in self._img_files(train_good):
                items.append((img_path, 0, None))

        elif self.split == "test":
            test_dir = self.category_dir / "test"
            if not test_dir.exists():
                raise FileNotFoundError(f"Test directory not found: {test_dir}")

            for defect_dir in sorted([p for p in test_dir.iterdir() if p.is_dir()]):
                defect_type = defect_dir.name
                for img_path in self._img_files(defect_dir):
                    if defect_type == "good":
                        items.append((img_path, 0, None))
                    else:
                        mask_path = self._find_mask_for_test_image(img_path, defect_type)
                        items.append((img_path, 1, mask_path))
        else:
            raise ValueError(f"Unknown split: {self.split}")

        return items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, y, mask_path = self.items[idx]

        x = Image.open(path).convert("RGB")
        x = self.tf(x)

        c = self.image_crop
        if mask_path is not None and Path(mask_path).exists():
            m = Image.open(mask_path).convert("L")
            m = self.mask_tf(m)
            m = (np.array(m) > 0).astype(np.uint8)
        else:
            m = np.zeros((c, c), dtype=np.uint8)

        sample = {
            "image": x,
            "label": int(y),
            "mask": torch.from_numpy(m).to(torch.uint8),
            "path": str(path),
        }
        return sample


# =========================
# Backbone feature extractor
# =========================

class ResNetFeatureExtractor(nn.Module):
    def __init__(self, backbone_name="wide_resnet50_2", layers=("layer2", "layer3")):
        super().__init__()
        self.backbone_name = backbone_name
        self.layers = tuple(layers)

        if backbone_name == "wide_resnet50_2":
            weights = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
            net = models.wide_resnet50_2(weights=weights)
        elif backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            net = models.resnet50(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.stem = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool
        )
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

        for p in self.parameters():
            p.requires_grad = False

        self.eval()

    @torch.no_grad()
    def forward(self, x):
        out = {}
        x = self.stem(x)
        x = self.layer1(x)

        x = self.layer2(x)
        if "layer2" in self.layers:
            out["layer2"] = x

        x = self.layer3(x)
        if "layer3" in self.layers:
            out["layer3"] = x

        x = self.layer4(x)
        if "layer4" in self.layers:
            out["layer4"] = x

        return out


# =========================
# PatchCore core functions
# =========================

def upsample_to(feat, size_hw):
    return F.interpolate(feat, size=size_hw, mode="bilinear", align_corners=False)


def build_embedding(features: dict, layers, target_dim=None):
    """
    features[layer]: [B, C, H, W]
    1) choose highest spatial resolution among selected layers
    2) upsample others to that resolution
    3) concat on channel axis
    4) optionally reduce channel dim with adaptive avg over channel groups (simple deterministic fallback)
    """
    feats = [features[l] for l in layers]
    spatial_sizes = [f.shape[-2:] for f in feats]
    max_h = max(s[0] for s in spatial_sizes)
    max_w = max(s[1] for s in spatial_sizes)

    resized = []
    for f in feats:
        if f.shape[-2:] != (max_h, max_w):
            f = upsample_to(f, (max_h, max_w))
        resized.append(f)

    emb = torch.cat(resized, dim=1)  # [B, Ctot, H, W]

    if target_dim is not None and emb.shape[1] != target_dim:
        emb = reduce_channel_dim(emb, target_dim)

    return emb


def reduce_channel_dim(x, out_dim):
    """
    Deterministic channel reduction without learnable params:
    adaptive average pooling over channel axis by grouping/interpolation.
    x: [B, C, H, W]
    """
    b, c, h, w = x.shape
    x2 = x.permute(0, 2, 3, 1).reshape(-1, c)  # [BHW, C]
    x2 = x2.unsqueeze(1)  # [BHW, 1, C]
    x2 = F.interpolate(x2, size=out_dim, mode="linear", align_corners=False)
    x2 = x2.squeeze(1)  # [BHW, out_dim]
    x2 = x2.reshape(b, h, w, out_dim).permute(0, 3, 1, 2).contiguous()
    return x2


def flatten_embedding(emb):
    """
    emb: [B, C, H, W] -> [N, C], with N=B*H*W
    """
    b, c, h, w = emb.shape
    return emb.permute(0, 2, 3, 1).reshape(b * h * w, c), (b, h, w)


def pairwise_sq_dists(a, b):
    """
    a: [N, C], b: [M, C] -> [N, M]
    """
    a2 = (a * a).sum(dim=1, keepdim=True)        # [N,1]
    b2 = (b * b).sum(dim=1).unsqueeze(0)         # [1,M]
    ab = a @ b.t()                               # [N,M]
    d = a2 + b2 - 2 * ab
    return torch.clamp(d, min=0.0)


@torch.no_grad()
def approximate_greedy_coreset(x, ratio=0.01, proj_dim=128, seed=3407, device="cpu"):
    """
    x: [N, C]
    Returns subset indices using approximate greedy coreset on a random projection.
    """
    n, c = x.shape
    m = max(1, int(round(n * ratio)))
    if m >= n:
        return torch.arange(n, device=x.device)

    gen = torch.Generator(device=x.device if x.is_cuda else "cpu")
    gen.manual_seed(seed)

    proj = torch.randn((c, proj_dim), generator=gen, device=x.device, dtype=x.dtype)
    proj = proj / (proj.norm(dim=0, keepdim=True) + 1e-12)
    z = x @ proj  # [N, proj_dim]

    first = torch.randint(0, n, (1,), generator=gen, device=x.device).item()
    selected = [first]

    dmin = pairwise_sq_dists(z, z[first:first+1]).squeeze(1)

    for _ in range(1, m):
        idx = torch.argmax(dmin).item()
        selected.append(idx)
        dnew = pairwise_sq_dists(z, z[idx:idx+1]).squeeze(1)
        dmin = torch.minimum(dmin, dnew)

    return torch.tensor(selected, device=x.device, dtype=torch.long)


@torch.no_grad()
def knn_anomaly_maps(test_patches, memory_bank, b, h, w, image_size, k=9):
    """
    test_patches: [N, C]
    memory_bank:  [M, C]
    Returns:
      image_scores: [B]
      anomaly_maps: [B, image_size, image_size]
    """
    dists = torch.cdist(test_patches, memory_bank)  # [N, M]
    knn_vals, _ = torch.topk(dists, k=k, largest=False, dim=1)  # [N, k]

    patch_scores = knn_vals[:, 0]

    patch_map = patch_scores.reshape(b, h, w)[:, None, :, :]
    amap = F.interpolate(
        patch_map,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False
    ).squeeze(1)

    image_scores = patch_scores.reshape(b, h, w).amax(dim=(1, 2))

    return image_scores, amap


# =========================
# Metrics
# =========================

def _binary_roc_auc_score(y_true, y_score):
    y_true = np.asarray(y_true).astype(np.int32)
    y_score = np.asarray(y_score).astype(np.float64)

    pos = (y_true == 1)
    neg = (y_true == 0)
    n_pos = pos.sum()
    n_neg = neg.sum()

    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)

    _, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for i, c in enumerate(counts):
            if c > 1:
                idx = np.where(inv == i)[0]
                ranks[idx] = ranks[idx].mean()

    sum_ranks_pos = ranks[pos].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_image_auc(labels, scores):
    return _binary_roc_auc_score(labels, scores)


def compute_pixel_auc(masks, maps):
    y_true = np.asarray(masks).astype(np.uint8).reshape(-1)
    y_score = np.asarray(maps).astype(np.float64).reshape(-1)
    return _binary_roc_auc_score(y_true, y_score)


# =========================
# Category run
# =========================

@torch.no_grad()
def extract_train_memory(train_loader, model, layers, target_dim, coreset_ratio, proj_dim, seed, device):
    patches_all = []

    for batch in train_loader:
        x = batch["image"].to(device, non_blocking=True)
        feats = model(x)
        emb = build_embedding(feats, layers=layers, target_dim=target_dim)
        patches, _ = flatten_embedding(emb)
        patches_all.append(patches)

    patches_all = torch.cat(patches_all, dim=0)

    idx = approximate_greedy_coreset(
        patches_all,
        ratio=coreset_ratio,
        proj_dim=proj_dim,
        seed=seed,
        device=device,
    )
    memory_bank = patches_all[idx]
    return memory_bank


@torch.no_grad()
def evaluate_test(test_loader, model, memory_bank, layers, target_dim, image_crop, knn_k, device):
    image_labels = []
    image_scores = []
    pixel_masks = []
    pixel_maps = []

    for batch in test_loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].cpu().numpy().tolist()
        m = batch["mask"].cpu().numpy()

        feats = model(x)
        emb = build_embedding(feats, layers=layers, target_dim=target_dim)
        patches, (b, h, w) = flatten_embedding(emb)

        scores_img, maps = knn_anomaly_maps(
            patches,
            memory_bank,
            b=b,
            h=h,
            w=w,
            image_size=image_crop,
            k=knn_k,
        )

        image_labels.extend(y)
        image_scores.extend(scores_img.detach().cpu().numpy().tolist())
        pixel_masks.append(m)
        pixel_maps.append(maps.detach().cpu().numpy())

    pixel_masks = np.concatenate(pixel_masks, axis=0)
    pixel_maps = np.concatenate(pixel_maps, axis=0)

    metrics = {
        "image_auc": compute_image_auc(image_labels, image_scores),
        "pixel_auc": compute_pixel_auc(pixel_masks, pixel_maps),
        "n_test": int(len(image_labels)),
        "n_pos": int(np.sum(np.asarray(image_labels) == 1)),
        "n_neg": int(np.sum(np.asarray(image_labels) == 0)),
    }
    return metrics


def run_category(category, cfg, device, out_root: Path):
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    coreset_cfg = cfg["coreset"]
    scoring_cfg = cfg["scoring"]

    train_ds = MVTecAD2Dataset(
        root=data_cfg["root"],
        category=category,
        split="train",
        image_resize=data_cfg["image_resize"],
        image_crop=data_cfg["image_crop"],
    )
    test_ds = MVTecAD2Dataset(
        root=data_cfg["root"],
        category=category,
        split="test",
        image_resize=data_cfg["image_resize"],
        image_crop=data_cfg["image_crop"],
    )

    print(f"[{category}] train samples: {len(train_ds)}")
    print(f"[{category}] test samples : {len(test_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=data_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=data_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = ResNetFeatureExtractor(
        backbone_name=model_cfg["backbone"],
        layers=tuple(model_cfg["layers"]),
    ).to(device)
    model.eval()

    t0 = time.time()
    memory_bank = extract_train_memory(
        train_loader=train_loader,
        model=model,
        layers=tuple(model_cfg["layers"]),
        target_dim=model_cfg["target_dim"],
        coreset_ratio=coreset_cfg["ratio"],
        proj_dim=coreset_cfg["projection_dim"],
        seed=cfg["seed"],
        device=device,
    )
    fit_time = time.time() - t0

    t1 = time.time()
    metrics = evaluate_test(
        test_loader=test_loader,
        model=model,
        memory_bank=memory_bank,
        layers=tuple(model_cfg["layers"]),
        target_dim=model_cfg["target_dim"],
        image_crop=data_cfg["image_crop"],
        knn_k=scoring_cfg["knn_k"],
        device=device,
    )
    test_time = time.time() - t1

    metrics["memory_bank_size"] = int(memory_bank.shape[0])
    metrics["embedding_dim"] = int(memory_bank.shape[1])
    metrics["fit_time_sec"] = float(fit_time)
    metrics["test_time_sec"] = float(test_time)

    cat_out = out_root / category
    cat_out.mkdir(parents=True, exist_ok=True)
    with open(cat_out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


# =========================
# Main
# =========================

def main():
    print("SCRIPT FILE =", __file__)

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    print("CONFIG FILE =", Path(args.config).resolve())

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    print("RAW CATEGORIES =", cfg["data"]["categories"])

    set_seed(cfg["seed"], cfg["deterministic"])
    device = get_device()
    print("device:", device)

    out_root = Path(cfg["output"]["dir"])
    out_root.mkdir(parents=True, exist_ok=True)

    cats = cfg["data"]["categories"]
    if cats == "all":
        cats = sorted(p.name for p in Path(cfg["data"]["root"]).iterdir() if p.is_dir())

    if isinstance(cats, str):
        cats = [cats]

    print("RESOLVED CATEGORIES =", cats)

    per_cat = {}
    t0 = time.time()

    for cat in cats:
        print(f"\n========== Running category: {cat} ==========")
        set_seed(cfg["seed"], cfg["deterministic"])
        per_cat[cat] = run_category(cat, cfg, device, out_root)
        print(cat, {k: round(v, 4) for k, v in per_cat[cat].items() if isinstance(v, float)})

        if device.type == "cuda":
            torch.cuda.empty_cache()

    keys = list(next(iter(per_cat.values())).keys())
    mean = {k: float(np.nanmean([per_cat[c][k] for c in cats])) for k in keys}
    std = {k: float(np.nanstd([per_cat[c][k] for c in cats])) for k in keys}

    meta = {
        "method": "patchcore_baseline",
        "seed": cfg["seed"],
        "deterministic": cfg["deterministic"],
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "backbone": cfg["model"]["backbone"],
        "layers": cfg["model"]["layers"],
        "target_dim": cfg["model"]["target_dim"],
        "pretrain_embed_dim": cfg["model"].get("pretrain_embed_dim", None),
        "pretrain_pool_size": cfg["model"].get("pretrain_pool_size", None),
        "coreset_ratio": cfg["coreset"]["ratio"],
        "projection_dim": cfg["coreset"]["projection_dim"],
        "image_resize": cfg["data"]["image_resize"],
        "image_crop": cfg["data"]["image_crop"],
        "knn_k": cfg["scoring"]["knn_k"],
        "reweight_nb": cfg["scoring"].get("reweight_nb", None),
        "categories": cats,
        "runtime_sec": round(time.time() - t0, 1),
        "full_config": cfg,
    }

    with open(out_root / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                **meta,
                "per_category": per_cat,
                "mean": mean,
                "std": std,
            },
            f,
            indent=2
        )

    with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category"] + keys)
        for c in cats:
            w.writerow([c] + [per_cat[c][k] for k in keys])
        w.writerow(["MEAN"] + [mean[k] for k in keys])

    print("\ndone ->", out_root)


if __name__ == "__main__":
    main()
