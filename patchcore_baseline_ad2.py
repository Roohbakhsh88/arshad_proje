#!/usr/bin/env python3
"""Standalone PatchCore baseline for MVTec AD/AD2.

Expected AD2 layout (per category):
  <root>/<category>/train/good/*.png
  <root>/<category>/test_public/{good,bad}/*.{png,jpg,...}
  <root>/<category>/test_public/ground_truth/<defect_type>/*.{png,...}

Classic MVTec layout is also supported:
  <root>/<category>/test/{good,<defect>}/*
  <root>/<category>/ground_truth/<defect>/*

Run:
  python patchcore_baseline_ad2.py --config config_ad2_all.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MASK_EXTS = IMAGE_EXTS


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    cfg.setdefault("seed", 3407)
    cfg.setdefault("device", "cuda:0" if torch.cuda.is_available() else "cpu")
    cfg.setdefault("output_dir", "outputs/patchcore_ad2")
    cfg.setdefault("categories", "all")
    cfg.setdefault("test_split", "test_public")
    cfg.setdefault("data", {})
    cfg["data"].setdefault("continue_on_error", False)
    cfg.setdefault("patchcore", {})
    cfg["patchcore"].setdefault("coreset_sampling_ratio", 0.1)
    cfg["patchcore"].setdefault("n_neighbors", 1)
    cfg["patchcore"].setdefault("batch_size", 16)
    cfg["patchcore"].setdefault("num_workers", 0)
    cfg["patchcore"].setdefault("image_size", 224)
    cfg["patchcore"].setdefault("feature_dim", 0)
    cfg["patchcore"].setdefault("pretrained", True)
    cfg.setdefault("model", {})
    cfg["model"].setdefault("name", "wide_resnet50_2")
    cfg["model"].setdefault("layers", ["layer2", "layer3"])
    if "root" not in cfg:
        raise ValueError("Config is missing required key 'root'.")
    return cfg


def image_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def resolve_categories(root: Path, requested: Any) -> List[str]:
    if requested == "all" or (isinstance(requested, list) and "all" in requested):
        cats = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    elif isinstance(requested, str):
        cats = [requested]
    elif isinstance(requested, list):
        cats = [str(x) for x in requested]
    else:
        raise ValueError("'categories' must be 'all', a category string, or a YAML list.")
    if not cats:
        raise FileNotFoundError(f"No category directories found under root: {root}")
    return cats


def require_train(root: Path, category: str) -> List[Path]:
    d = root / category / "train" / "good"
    files = image_files(d)
    if not d.is_dir():
        raise FileNotFoundError(f"Category '{category}' is missing train/good: expected directory {d}")
    if not files:
        raise FileNotFoundError(f"Category '{category}' has no training images in {d}")
    return files


def resolve_test(root: Path, category: str, split: str) -> Tuple[Path, List[Path], Path]:
    base = root / category
    preferred = base / split
    classic = base / "test"
    test_dir = preferred if preferred.is_dir() else classic
    if not test_dir.is_dir():
        raise FileNotFoundError(
            f"Category '{category}' has no test directory. Tried {preferred} and classic fallback {classic}."
        )
    files = [p for p in image_files(test_dir) if "ground_truth" not in p.parts]
    if not files:
        raise FileNotFoundError(
            f"Category '{category}' has no test images under {test_dir}; ground_truth is excluded from samples."
        )
    # Masks can be in <category>/<split>/ground_truth or classic <category>/ground_truth.
    mask_roots = [preferred / "ground_truth", base / "ground_truth"]
    mask_root = next((p for p in mask_roots if p.is_dir()), mask_roots[0])
    return test_dir, files, mask_root


def mask_candidates(test_image: Path, category_dir: Path, test_dir: Path, mask_root: Path) -> List[Path]:
    # Preserve the defect relative path when the mask tree is nested by defect type.
    rel = test_image.relative_to(test_dir)
    defect = rel.parts[0] if len(rel.parts) > 1 else test_image.parent.name
    stem = test_image.stem
    candidates: List[Path] = []
    for root in (mask_root, category_dir / "ground_truth", test_dir / "ground_truth"):
        for d in (root / defect, root, root / rel.parent.name):
            for ext in MASK_EXTS:
                candidates.extend([d / f"{stem}{ext}", d / f"{stem}_mask{ext}"])
    # Some AD2 exports use nested directories; matching by stem is a final robust fallback.
    seen = set()
    out = []
    for p in candidates:
        if p not in seen:
            seen.add(p); out.append(p)
    for root in (mask_root, category_dir / "ground_truth"):
        if root.is_dir():
            out.extend(sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in MASK_EXTS and p.stem in {stem, stem + "_mask"}))
    return out


def find_mask(test_image: Path, category_dir: Path, test_dir: Path, mask_root: Path) -> Optional[Path]:
    for p in mask_candidates(test_image, category_dir, test_dir, mask_root):
        if p.is_file():
            return p
    return None


class ImageDataset(Dataset):
    def __init__(self, paths: Sequence[Path], transform: transforms.Compose):
        self.paths, self.transform = list(paths), transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, str(self.paths[i])


class FeatureExtractor(nn.Module):
    def __init__(self, layers: Sequence[str], pretrained: bool):
        super().__init__()
        if pretrained:
            net = models.wide_resnet50_2(
    weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
    )
        else:
            net = models.wide_resnet50_2(weights=None)
        self.body = nn.ModuleDict({
            "conv1": nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool),
            "layer1": net.layer1, "layer2": net.layer2, "layer3": net.layer3, "layer4": net.layer4,
        })
        self.layers = list(layers)
        bad = [x for x in self.layers if x not in self.body]
        if bad: raise ValueError(f"Unsupported feature layers {bad}; use layer1/layer2/layer3/layer4.")
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outputs = []
        for name, block in self.body.items():
            x = block(x)
            if name in self.layers: outputs.append(x)
        return outputs


def patch_features(feat: List[torch.Tensor]) -> torch.Tensor:
    target = feat[0].shape[-2:]
    maps = [x if x.shape[-2:] == target else nn.functional.interpolate(x, size=target, mode="bilinear", align_corners=False) for x in feat]
    return torch.cat(maps, dim=1).permute(0, 2, 3, 1).reshape(-1, sum(x.shape[1] for x in maps))


def extract(loader: DataLoader, model: FeatureExtractor, device: torch.device, image_level: bool = False):
    all_patches, all_scores = [], []
    for x, _ in loader:
        f = model(x.to(device))
        p = patch_features(f)
        all_patches.append(p.cpu())
        # Keep image count separate from flattened patch count.
        all_scores.append((x.shape[0], p.shape[1], f[0].shape[-2], f[0].shape[-1]))
    return torch.cat(all_patches, 0), all_scores


def make_coreset(x: torch.Tensor, ratio: float, seed: int) -> torch.Tensor:
    n = max(1, min(len(x), int(round(len(x) * float(ratio)))))
    g = torch.Generator().manual_seed(seed)
    # Random coreset is deterministic and dependency free; ratio controls memory directly.
    idx = torch.randperm(len(x), generator=g)[:n]
    return x[idx]


def knn_maps(train_bank: torch.Tensor, test_patches: torch.Tensor, shapes: List[Tuple[int,int,int,int]], k: int, device: torch.device) -> Tuple[List[np.ndarray], np.ndarray]:
    bank = train_bank.to(device)
    out_maps, image_scores = [], []
    offset = 0
    k = max(1, min(k, len(bank)))
    for n_images, channels, h, w in shapes:
        patches_per_image = h * w
        patch_count = n_images * patches_per_image
        q = test_patches[offset:offset+patch_count].to(device)
        # Chunking avoids materializing a full test-by-bank distance matrix.
        distances = []
        for chunk in q.split(2048):
            distances.append(torch.cdist(chunk, bank).topk(k, largest=False).values.mean(1))
        d = torch.cat(distances).reshape(n_images, h, w).detach().cpu().numpy()
        for image_map in d:
            image_scores.append(float(image_map.max()))
            out_maps.append(image_map)
        offset += patch_count
    return out_maps, np.asarray(image_scores, dtype=np.float32)


def mask_array(path: Path, size: Tuple[int,int]) -> np.ndarray:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize(size, Image.Resampling.NEAREST))
    return a > 0


def safe_auc(y_true: Sequence[int], score: Sequence[float]) -> Optional[float]:
    return float(roc_auc_score(y_true, score)) if len(set(y_true)) == 2 else None


def run_category(root: Path, category: str, cfg: Dict[str, Any], device: torch.device, out_root: Path) -> Dict[str, Any]:
    category_dir = root / category
    train_paths = require_train(root, category)
    test_dir, test_paths, mask_root = resolve_test(root, category, str(cfg.get("test_split", "test_public")))
    pc = cfg["patchcore"]
    size = int(pc["image_size"])
    tfm = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    train_loader = DataLoader(ImageDataset(train_paths, tfm), batch_size=int(pc["batch_size"]), shuffle=False, num_workers=int(pc["num_workers"]))
    test_loader = DataLoader(ImageDataset(test_paths, tfm), batch_size=int(pc["batch_size"]), shuffle=False, num_workers=int(pc["num_workers"]))
    model = FeatureExtractor(cfg["model"].get("layers", ["layer2", "layer3"]), bool(pc.get("pretrained", True))).to(device).eval()
    train_patches, _ = extract(train_loader, model, device)
    test_patches, shapes = extract(test_loader, model, device)
    bank = make_coreset(train_patches, float(pc["coreset_sampling_ratio"]), int(cfg["seed"]))
    maps, scores = knn_maps(bank, test_patches, shapes, int(pc["n_neighbors"]), device)
    labels = np.asarray([0 if (p.parent.name == "good") else 1 for p in test_paths], dtype=np.int64)
    image_auc = safe_auc(labels, scores)
    pixel_labels, pixel_scores = [], []
    mask_missing = []
    for p, amap, label in zip(test_paths, maps, labels):
        if label == 0:
            gt = np.zeros_like(amap, dtype=bool)
        else:
            mp = find_mask(p, category_dir, test_dir, mask_root)
            if mp is None:
                mask_missing.append(str(p))
                continue
            gt = mask_array(mp, (amap.shape[1], amap.shape[0]))
        pixel_labels.extend(gt.ravel().astype(np.uint8).tolist()); pixel_scores.extend(amap.ravel().tolist())
    pixel_auc = safe_auc(pixel_labels, pixel_scores)
    result = {"category": category, "n_train_images": len(train_paths), "n_test_images": len(test_paths), "n_coreset_patches": len(bank), "image_roc_auc": image_auc, "pixel_roc_auc": pixel_auc, "missing_masks_for_anomalous_images": mask_missing, "test_dir": str(test_dir), "mask_root_searched": str(mask_root)}
    cdir = out_root / category; cdir.mkdir(parents=True, exist_ok=True)
    with (cdir / "metrics.json").open("w", encoding="utf-8") as f: json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    cfg = load_config(args.config); seed_everything(int(cfg["seed"]))
    root = Path(cfg["root"]).expanduser(); out_root = Path(cfg["output_dir"]).expanduser(); out_root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir(): raise FileNotFoundError(f"Dataset root does not exist: {root}")
    requested_device = str(cfg.get("device", "cuda:0")); device = torch.device(requested_device if requested_device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    cats = resolve_categories(root, cfg["categories"]); rows, failures = [], []
    started = time.time()
    for cat in cats:
        try: rows.append(run_category(root, cat, cfg, device, out_root))
        except Exception as e:
            if not bool(cfg["data"].get("continue_on_error", False)): raise
            failures.append({"category": cat, "error_type": type(e).__name__, "error": str(e)})
            rows.append({"category": cat, "status": "failed", "error": str(e), "image_roc_auc": None, "pixel_roc_auc": None})
    with (out_root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["category", "status", "n_train_images", "n_test_images", "n_coreset_patches", "image_roc_auc", "pixel_roc_auc", "error"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow({"status": "ok", **r})
    meta = {"config": cfg, "root": str(root), "output_dir": str(out_root), "device_requested": requested_device, "device_used": str(device), "categories": cats, "failures": failures, "elapsed_seconds": time.time()-started, "torch_version": torch.__version__}
    with (out_root / "meta.json").open("w", encoding="utf-8") as f: json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    print(json.dumps({"output_dir": str(out_root), "categories": len(cats), "failed": len(failures), "device": str(device)}, ensure_ascii=False))

if __name__ == "__main__": main()
