#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PatchCore ICR-v2 (Illumination-Conditioned Representation with Local Illumination Tangent Projection)
Research-grade redesign for MVTec AD 2 (especially reflective/transparent categories such as `vial`).

Key scientific & engineering improvements over ICR-v1 and draft ICR-Improved:
1. Full backward compatibility with baseline `config.yaml` (no KeyError when `illumination` block is omitted).
2. Official PatchCore local neighborhood aggregation (`AvgPool2d` via `pretrain_pool_size`) and balanced
   multi-layer feature alignment (`adaptive_avg_pool1d` via `pretrain_embed_dim` and `target_dim`).
3. Stratified physically-grounded illumination probing (under-exposure, over-exposure, spatial shading,
   and additive optical backlight/glare) for low-variance subspace estimation with few views.
4. Dual-Gram Local Illumination Tangent Projection (LITP): decomposes query-to-memory residuals into
   illumination-parallel (damped) and illumination-orthogonal (defect-preserving) components, avoiding
   both ICR-v1's inverse-stability amplification bug and scalar-variance spatial blind spots.
5. Proper scale-free variance calibration normalized by median patch illumination energy (fixing the
   1024x channel-averaging dead-tolerance bug).
6. Fixed MVTec AD 2 pixel evaluation so anomaly-free (`good`) test images under unseen lighting are
   properly included with zero masks when computing Pixel AUROC, Pixel AP, and AUPRO@0.3.
7. 4GB-VRAM-friendly execution: CPU staging prior to Coreset, mean-centered FP32 Euclidean distances,
   GPU separable Gaussian map smoothing, and PatchCore density reweighting (`reweight_nb`).
"""

import argparse
import gc
import json
import math
import os
import random
import time

# Mitigate CUDA memory fragmentation on 4GB WDDM GPUs (e.g., GTX 950M) before CUDA initializes
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image, ImageEnhance
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

try:
    from scipy.ndimage import label as connected_components_2d
except ImportError:
    connected_components_2d = None


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

DEFAULT_ILLUMINATION_CFG = {
    "enabled": True,
    "scoring_mode": "litp",          # "litp" (proposed) | "isotropic" | "proto_only" | "baseline"
    "num_aug_views": 4,              # Stratified illumination views per training image
    "stratified_views": True,        # Guarantee dark, bright, shading, and backlight coverage
    "proto_aug_weight": 0.45,        # Anchor weight: (1 - w)*orig + w*mean(aug_views)
    "brightness_jitter": 0.25,       # Gain variation range [1 - j, 1 + j]
    "gamma_min": 0.75,               # Nonlinear sensor gamma lower bound
    "gamma_max": 1.35,               # Nonlinear sensor gamma upper bound
    "shading_strength": 0.25,        # Multiplicative spatial illumination gradient strength
    "backlight_strength": 0.28,      # Additive optical backlight/glare strength
    "beta_parallel": 1.75,           # Suppression factor along local illumination tangent u_m
    "beta_ortho": 0.12,              # Mild background tolerance orthogonal to u_m
    "beta_isotropic": 0.50,          # Used only when scoring_mode == "isotropic"
    "max_rel_variance": 8.0,         # Upper bound on median-normalized patch illumination energy
    "max_parallel_tol_sq": 9.0,      # Max damping factor (3.0x std) along illumination tangent
    "max_ortho_tol_sq": 1.6,         # Max damping factor orthogonal to tangent (prevents blind spots)
    "gaussian_sigma": 4.0,           # Standard PatchCore anomaly map smoothing sigma
    "l2_normalize_embeddings": False,
    "eps": 1e-6,
}


def get_illumination_cfg(cfg: dict) -> dict:
    merged = DEFAULT_ILLUMINATION_CFG.copy()
    user_illum = cfg.get("illumination", None)
    if isinstance(user_illum, dict):
        merged.update(user_illum)
    if not bool(merged.get("enabled", True)):
        merged["scoring_mode"] = "baseline"
    return merged


def set_seed(seed: int = 3407, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def read_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def is_image_file(p: Path) -> bool:
    return p.suffix.lower() in IMAGE_EXTS


def list_images_recursive(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.rglob("*") if p.is_file() and is_image_file(p)])


def pil_loader(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def pil_mask_loader(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("L")


def find_mask_for_image(mask_dir: Path, image_path: Path) -> Optional[Path]:
    if not mask_dir.exists():
        return None

    stem = image_path.stem
    candidates = [
        mask_dir / f"{stem}_mask.png",
        mask_dir / f"{stem}_mask.jpg",
        mask_dir / f"{stem}_mask.bmp",
        mask_dir / f"{stem}_mask.tif",
        mask_dir / f"{stem}.png",
        mask_dir / f"{stem}.jpg",
        mask_dir / f"{stem}.bmp",
        mask_dir / f"{stem}.tif",
    ]
    for c in candidates:
        if c.exists():
            return c

    exact_matches = [
        c for c in sorted(mask_dir.glob(f"{stem}*"))
        if c.is_file() and is_image_file(c) and c.stem in {stem, f"{stem}_mask"}
    ]
    return exact_matches[0] if len(exact_matches) == 1 else None


def get_model(backbone_name: str):
    if backbone_name == "wide_resnet50_2":
        weights = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        model = models.wide_resnet50_2(weights=weights)
        channels = {"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048}
    elif backbone_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        model = models.resnet50(weights=weights)
        channels = {"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048}
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    return model, channels


class FeatureExtractor(nn.Module):
    """Multi-scale backbone hook extractor (deletes unused layer4 to save ~168 MiB VRAM on 4GB GPUs)."""

    def __init__(self, backbone_name: str, layers: Sequence[str]):
        super().__init__()
        self.backbone_name = backbone_name
        self.layers = list(layers)
        self.model, self.channels = get_model(backbone_name)

        stage_order = ("layer1", "layer2", "layer3", "layer4")
        max_stage_idx = max(stage_order.index(name) for name in self.layers if name in stage_order)
        for unused_stage in stage_order[max_stage_idx + 1 :]:
            if hasattr(self.model, unused_stage):
                setattr(self.model, unused_stage, nn.Identity())
        if hasattr(self.model, "fc"):
            self.model.fc = nn.Identity()

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self._features: Dict[str, torch.Tensor] = {}
        named_modules = dict(self.model.named_modules())
        for name in self.layers:
            module = named_modules.get(name, None)
            if module is None:
                raise ValueError(f"Layer not found in backbone: {name}")
            module.register_forward_hook(self._make_hook(name))
        self._active_stages = stage_order[: max_stage_idx + 1]

    def _make_hook(self, name: str):
        def hook(module, inp, out):
            self._features[name] = out
        return hook

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        self._features = {}
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        for stage_name in self._active_stages:
            stage = getattr(self.model, stage_name)
            x = stage(x)

        out = {k: self._features[k] for k in self.layers}
        self._features = {}
        return out


@dataclass
class SampleItem:
    image_path: Path
    mask_path: Optional[Path]
    label: int
    defect_type: str


class MVTecAD2Dataset(Dataset):
    def __init__(
        self,
        root: str,
        category: str,
        split: str,
        image_resize: int = 256,
        image_crop: int = 224,
    ):
        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_resize = int(image_resize)
        self.image_crop = int(image_crop)

        self.category_dir = self.root / self.category
        if not self.category_dir.exists():
            raise FileNotFoundError(f"Category directory not found: {self.category_dir}")

        self.image_transform = transforms.Compose(
            [
                transforms.Resize((self.image_resize, self.image_resize)),
                transforms.CenterCrop(self.image_crop),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        self.mask_transform = transforms.Compose(
            [
                transforms.Resize(
                    (self.image_resize, self.image_resize),
                    interpolation=transforms.InterpolationMode.NEAREST,
                ),
                transforms.CenterCrop(self.image_crop),
                transforms.ToTensor(),
            ]
        )

        self.items = self._build_index()
        if len(self.items) == 0:
            raise RuntimeError(f"No images found for split='{self.split}' in {self.category_dir}")

    def _resolve_test_dir(self) -> Path:
        candidates = [self.category_dir / self.split]
        if self.split == "test":
            candidates.extend([self.category_dir / "test", self.category_dir / "test_public"])
        elif self.split == "test_public":
            candidates.extend([self.category_dir / "test_public", self.category_dir / "test"])
        elif self.split == "test_private":
            candidates.append(self.category_dir / "test_private")

        for c in candidates:
            if c.exists():
                return c

        raise FileNotFoundError(f"Test directory not found. Checked: {[str(c) for c in candidates]}")

    def _build_index(self) -> List[SampleItem]:
        items: List[SampleItem] = []

        if self.split == "train":
            train_good = self.category_dir / "train" / "good"
            if not train_good.exists():
                raise FileNotFoundError(f"Train directory not found: {train_good}")
            for img_path in list_images_recursive(train_good):
                items.append(SampleItem(img_path, None, 0, "good"))

        elif self.split == "validation":
            val_good = self.category_dir / "validation" / "good"
            if not val_good.exists():
                raise FileNotFoundError(f"Validation directory not found: {val_good}")
            for img_path in list_images_recursive(val_good):
                items.append(SampleItem(img_path, None, 0, "good"))

        elif self.split in {"test", "test_public", "test_private"}:
            test_dir = self._resolve_test_dir()
            subdirs = [d for d in sorted(test_dir.iterdir()) if d.is_dir()]

            if len(subdirs) == 0:
                for img_path in list_images_recursive(test_dir):
                    items.append(SampleItem(img_path, None, 0, "unknown"))
                return items

            for defect_dir in subdirs:
                defect_type = defect_dir.name
                if defect_type.lower() == "ground_truth":
                    continue

                image_paths = list_images_recursive(defect_dir)
                for img_path in image_paths:
                    if defect_type.lower() == "good":
                        items.append(SampleItem(img_path, None, 0, "good"))
                    else:
                        gt_candidates = [
                            test_dir / "ground_truth" / defect_type,
                            self.category_dir / "ground_truth" / defect_type,
                            self.category_dir / self.split / "ground_truth" / defect_type,
                        ]
                        mask_path = None
                        for gt_dir in gt_candidates:
                            mask_path = find_mask_for_image(gt_dir, img_path)
                            if mask_path is not None:
                                break
                        items.append(SampleItem(img_path, mask_path, 1, defect_type))
        else:
            raise ValueError(f"Unknown split: {self.split}")

        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        img_pil = pil_loader(item.image_path)
        img_tensor = self.image_transform(img_pil)

        if item.label == 0:
            # Healthy test samples (`good`) legitimately have an all-zero ground-truth mask.
            mask_tensor = torch.zeros((1, self.image_crop, self.image_crop), dtype=torch.float32)
            mask_valid = True
        elif item.mask_path is not None and item.mask_path.exists():
            mask_pil = pil_mask_loader(item.mask_path)
            mask_tensor = self.mask_transform(mask_pil)
            mask_tensor = (mask_tensor > 0.0).float()
            mask_valid = True
        else:
            mask_tensor = torch.zeros((1, self.image_crop, self.image_crop), dtype=torch.float32)
            mask_valid = False

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(item.label, dtype=torch.long),
            "path": str(item.image_path),
            "defect_type": item.defect_type,
            "index": idx,
            "mask_valid": torch.tensor(mask_valid, dtype=torch.bool),
        }


class IlluminationAugmentor:
    """
    Physically-grounded optical illumination simulator for industrial inspection:
    - Stratified modes ensure balanced probing of darkening, brightening, uneven shading,
      and directional optical backlight/specular veil without washing out image structure.
    """

    def __init__(
        self,
        brightness_jitter: float = 0.25,
        gamma_min: float = 0.75,
        gamma_max: float = 1.35,
        shading_strength: float = 0.25,
        backlight_strength: float = 0.28,
    ):
        self.brightness_jitter = float(brightness_jitter)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.shading_strength = float(shading_strength)
        self.backlight_strength = float(backlight_strength)

    @staticmethod
    def _to_float_rgb(img: Image.Image) -> np.ndarray:
        return np.asarray(img, dtype=np.float32) / 255.0

    @staticmethod
    def _to_pil_rgb(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB")

    def apply_exposure_gamma(self, arr: np.ndarray, gain: float, gamma: float) -> np.ndarray:
        out = np.clip(arr * gain, 1e-6, 1.0)
        return np.power(out, gamma)

    def apply_spatial_shading(self, arr: np.ndarray) -> np.ndarray:
        h, w, _ = arr.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = random.uniform(0.15 * w, 0.85 * w)
        cy = random.uniform(0.15 * h, 0.85 * h)
        sigma = random.uniform(0.35, 0.70) * max(w, h)
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        gaussian = np.exp(-dist2 / (2.0 * sigma * sigma))
        # Center-bright / edge-dark or vice-versa multiplicative field
        sign = random.choice([-1.0, 1.0])
        strength = random.uniform(0.5 * self.shading_strength, self.shading_strength)
        field = 1.0 + sign * strength * (gaussian - 0.5) * 2.0
        return np.clip(arr * field[..., None], 0.0, 1.0)

    def apply_optical_backlight(self, arr: np.ndarray) -> np.ndarray:
        """Simulates directional backlight / soft specular veil in linear intensity space."""
        h, w, _ = arr.shape
        mode = random.choice(["left", "right", "top", "bottom", "vertical_axis"])
        if mode == "left":
            grad = np.tile(np.linspace(1.0, 0.0, w, dtype=np.float32), (h, 1))
        elif mode == "right":
            grad = np.tile(np.linspace(0.0, 1.0, w, dtype=np.float32), (h, 1))
        elif mode == "top":
            grad = np.tile(np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None], (1, w))
        elif mode == "bottom":
            grad = np.tile(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (1, w))
        else:
            # Axial specular highlight common on cylindrical glass vials
            axis = random.uniform(0.3 * w, 0.7 * w)
            width = random.uniform(0.08 * w, 0.22 * w)
            xs = np.arange(w, dtype=np.float32)
            prof = np.exp(-0.5 * ((xs - axis) / max(width, 1.0)) ** 2)
            grad = np.tile(prof, (h, 1))

        grad = np.power(grad, random.uniform(1.2, 2.2))
        strength = random.uniform(0.45 * self.backlight_strength, self.backlight_strength)
        # Screen-like optical veil: brightens highlights & background without gray washout
        veil = strength * grad[..., None]
        return np.clip(arr + veil * (1.0 - 0.35 * arr), 0.0, 1.0)

    def generate_views(self, img: Image.Image, num_views: int, stratified: bool = True) -> List[Image.Image]:
        if num_views <= 0:
            return []
        base = self._to_float_rgb(img)
        views: List[Image.Image] = []

        for v_idx in range(num_views):
            stratum = (v_idx % 4) if stratified else random.randint(0, 4)
            if stratum == 0:
                # Under-exposed / darker gamma
                gain = random.uniform(max(0.4, 1.0 - self.brightness_jitter), 0.92)
                gamma = random.uniform(1.05, self.gamma_max)
                out = self.apply_exposure_gamma(base, gain, gamma)
            elif stratum == 1:
                # Over-exposed / brighter gamma
                gain = random.uniform(1.08, 1.0 + self.brightness_jitter)
                gamma = random.uniform(self.gamma_min, 0.95)
                out = self.apply_exposure_gamma(base, gain, gamma)
            elif stratum == 2:
                # Non-uniform spatial shading + mild exposure shift
                gain = random.uniform(1.0 - 0.5 * self.brightness_jitter, 1.0 + 0.5 * self.brightness_jitter)
                out = self.apply_spatial_shading(np.clip(base * gain, 0.0, 1.0))
            elif stratum == 3:
                # Optical backlight / cylindrical glare + mild gamma shift
                gamma = random.uniform(0.88, 1.15)
                out = self.apply_optical_backlight(np.power(np.clip(base, 1e-6, 1.0), gamma))
            else:
                gain = random.uniform(1.0 - self.brightness_jitter, 1.0 + self.brightness_jitter)
                gamma = random.uniform(self.gamma_min, self.gamma_max)
                out = self.apply_spatial_shading(self.apply_exposure_gamma(base, gain, gamma))
                if random.random() < 0.5:
                    out = self.apply_optical_backlight(out)

            views.append(self._to_pil_rgb(out))

        return views


def build_train_base_transform(image_resize: int, image_crop: int):
    return transforms.Compose(
        [
            transforms.Resize((int(image_resize), int(image_resize))),
            transforms.CenterCrop(int(image_crop)),
        ]
    )


def build_norm_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


@torch.no_grad()
def _extract_patch_embeddings_single_chunk(
    model: FeatureExtractor,
    x: torch.Tensor,
    model_cfg: dict,
    l2_normalize: bool = False,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
    Official PatchCore locally-aware patch descriptor extraction on a micro-batch:
    1) Local neighborhood smoothing via AvgPool2d(kernel_size=pretrain_pool_size, stride=1)
    2) Spatial alignment to the finest selected feature map (e.g. 28x28 for layer2 on 224x224)
    3) Per-layer AdaptiveAvgPool1d to `pretrain_embed_dim`, followed by aggregation to `target_dim`.
    """
    pool_size = int(model_cfg.get("pretrain_pool_size", 3))
    pretrain_embed_dim = int(model_cfg.get("pretrain_embed_dim", 1024))
    target_dim = int(model_cfg.get("target_dim", 1024))

    feats = model(x)
    feat_list = [feats[k] for k in model.layers]
    del feats
    ref_h, ref_w = feat_list[0].shape[-2:]
    b = x.shape[0]
    num_patches = ref_h * ref_w

    pooled_layers = []
    for idx in range(len(feat_list)):
        f = feat_list[idx]
        feat_list[idx] = None
        if pool_size > 1:
            f = F.avg_pool2d(
                f,
                kernel_size=pool_size,
                stride=1,
                padding=pool_size // 2,
                count_include_pad=False,
            )
        if f.shape[-2:] != (ref_h, ref_w):
            f = F.interpolate(f, size=(ref_h, ref_w), mode="bilinear", align_corners=False)

        c = f.shape[1]
        # Reshape to (B * H * W, 1, C) and map each layer equally to pretrain_embed_dim
        f_flat = f.permute(0, 2, 3, 1).reshape(b * num_patches, 1, c)
        del f
        f_mapped = F.adaptive_avg_pool1d(f_flat, pretrain_embed_dim).squeeze(1)
        del f_flat
        pooled_layers.append(f_mapped)

    # Stack across layers -> (B * H * W, 1, L * pretrain_embed_dim) -> pool to target_dim
    stacked = torch.cat(pooled_layers, dim=1).unsqueeze(1)
    del pooled_layers
    aggregated = F.adaptive_avg_pool1d(stacked, target_dim).squeeze(1)
    del stacked
    emb = aggregated.reshape(b, num_patches, target_dim)

    if l2_normalize:
        emb = F.normalize(emb, p=2, dim=-1)

    return emb, (ref_h, ref_w)


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and ("out of memory" in msg or "cuda error: out of memory" in msg)


@torch.no_grad()
def extract_patch_embeddings(
    model: FeatureExtractor,
    x: torch.Tensor,
    model_cfg: dict,
    l2_normalize: bool = False,
    max_gpu_batch: int = 1,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
    VRAM-bounded wrapper around `_extract_patch_embeddings_single_chunk`.
    Splits any input batch (e.g., V=5 illumination views or test batches) into micro-batches of at most
    `max_gpu_batch` images (auto-stepping down to 1 if WDDM/DWM causes CUDA OOM) so intermediate
    WideResNet-50 activations never exceed 4GB Maxwell/WDDM GPU limits.
    """
    target_dev = device if device is not None else next(model.parameters()).device
    micro_bs = max(1, int(max_gpu_batch))
    total_b = x.shape[0]

    while True:
        try:
            if total_b <= micro_bs:
                x_dev = x.to(target_dev, non_blocking=True) if x.device != target_dev else x
                return _extract_patch_embeddings_single_chunk(
                    model,
                    x_dev,
                    model_cfg,
                    l2_normalize=l2_normalize,
                )

            emb_chunks: List[torch.Tensor] = []
            grid_hw: Tuple[int, int] = (28, 28)
            for start in range(0, total_b, micro_bs):
                sub_x = x[start : start + micro_bs]
                if sub_x.device != target_dev:
                    sub_x = sub_x.to(target_dev, non_blocking=True)
                sub_emb, grid_hw = _extract_patch_embeddings_single_chunk(
                    model,
                    sub_x,
                    model_cfg,
                    l2_normalize=l2_normalize,
                )
                emb_chunks.append(sub_emb)
                del sub_x

            return torch.cat(emb_chunks, dim=0), grid_hw
        except Exception as exc:
            if target_dev.type == "cuda" and micro_bs > 1 and _is_cuda_oom(exc):
                new_bs = max(1, micro_bs // 2)
                print(
                    f"[VRAM Guard] CUDA OOM at gpu_micro_batch_size={micro_bs}; "
                    f"clearing cache and retrying with gpu_micro_batch_size={new_bs}..."
                )
                micro_bs = new_bs
                gc.collect()
                torch.cuda.empty_cache()
                continue
            raise


def random_projection_matrix(in_dim: int, out_dim: int, device: torch.device, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    proj = torch.randn(in_dim, out_dim, generator=g, dtype=torch.float32) / math.sqrt(out_dim)
    return proj.to(device)


@torch.no_grad()
def farthest_point_sampling(x: torch.Tensor, ratio: float, seed: int = 3407) -> torch.Tensor:
    """Greedy k-Center Coreset selection in projected Euclidean space (mean-centered FP32)."""
    n = x.shape[0]
    m = max(1, int(round(n * float(ratio))))
    if m >= n:
        return torch.arange(n, device=x.device)

    center = x.mean(dim=0, keepdim=True)
    x_c = x - center

    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    first = int(torch.randint(0, n, (1,), generator=g).item())

    selected = torch.empty(m, dtype=torch.long, device=x.device)
    selected[0] = first
    min_dist = torch.cdist(x_c[first : first + 1], x_c).squeeze(0)

    for i in range(1, m):
        idx = torch.argmax(min_dist)
        selected[i] = idx
        new_dist = torch.cdist(x_c[idx : idx + 1], x_c).squeeze(0)
        min_dist = torch.minimum(min_dist, new_dist)

    return selected


def make_gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if sigma <= 0.0:
        return torch.ones((1, 1, 1), device=device, dtype=dtype)
    radius = max(1, int(round(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()
    return kernel


@torch.no_grad()
def gaussian_blur_2d(maps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Fast separable 2D Gaussian blur on (B, H, W) score maps with replicate padding."""
    if sigma <= 0.0:
        return maps
    k1d = make_gaussian_kernel_1d(sigma, maps.device, maps.dtype)
    r = k1d.shape[0] // 2
    x = maps.unsqueeze(1)  # (B, 1, H, W)
    kh = k1d.view(1, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1)
    x = F.pad(x, (r, r, 0, 0), mode="replicate")
    x = F.conv2d(x, kh)
    x = F.pad(x, (0, 0, r, r), mode="replicate")
    x = F.conv2d(x, kv)
    return x.squeeze(1)


@dataclass
class ICRMemoryBank:
    prototypes: torch.Tensor       # (M, D)
    tangents: torch.Tensor         # (M, D) unit principal illumination direction u_m
    rel_variance: torch.Tensor     # (M,) median-normalized patch illumination variance \tilde{s}_m^2
    raw_variance: torch.Tensor     # (M,) unnormalized patch illumination energy s_m^2
    median_variance: float
    grid_size: Tuple[int, int]


@torch.no_grad()
def build_memory_bank_icr(
    train_ds: Dataset,
    model: FeatureExtractor,
    device: torch.device,
    cfg: dict,
) -> ICRMemoryBank:
    illum_cfg = get_illumination_cfg(cfg)
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    coreset_cfg = cfg["coreset"]

    mode = str(illum_cfg["scoring_mode"]).lower()
    use_aug = bool(illum_cfg["enabled"]) and mode != "baseline" and int(illum_cfg["num_aug_views"]) > 0
    num_aug_views = int(illum_cfg["num_aug_views"]) if use_aug else 0
    l2_norm = bool(illum_cfg["l2_normalize_embeddings"])
    eps = float(illum_cfg["eps"])

    base_tf = build_train_base_transform(data_cfg["image_resize"], data_cfg["image_crop"])
    norm_tf = build_norm_transform()
    augmentor = IlluminationAugmentor(
        brightness_jitter=illum_cfg["brightness_jitter"],
        gamma_min=illum_cfg["gamma_min"],
        gamma_max=illum_cfg["gamma_max"],
        shading_strength=illum_cfg["shading_strength"],
        backlight_strength=illum_cfg["backlight_strength"],
    )

    all_proto_cpu: List[torch.Tensor] = []
    all_tangent_cpu: List[torch.Tensor] = []
    all_var_cpu: List[torch.Tensor] = []
    grid_size: Tuple[int, int] = (28, 28)

    model.eval().to(device)
    stratified = bool(illum_cfg["stratified_views"])
    omega = float(illum_cfg["proto_aug_weight"])
    gpu_micro_bs = max(1, int(data_cfg.get("gpu_micro_batch_size", 1)))

    for item in tqdm(train_ds.items, desc=f"Building ICR-v2 memory ({mode})"):
        base_pil = base_tf(pil_loader(item.image_path))
        aug_pils = augmentor.generate_views(base_pil, num_aug_views, stratified=stratified)
        views = [base_pil] + aug_pils

        # Keep full 5-view stack on CPU; extract_patch_embeddings streams micro-batches of <=2 views to GPU
        batch_cpu = torch.stack([norm_tf(v) for v in views], dim=0)
        emb, grid_size = extract_patch_embeddings(
            model,
            batch_cpu,
            model_cfg,
            l2_normalize=l2_norm,
            max_gpu_batch=gpu_micro_bs,
            device=device,
        )

        orig = emb[0]  # (N, D)
        if emb.shape[0] > 1:
            aug_mean = emb[1:].mean(dim=0)
            proto = (1.0 - omega) * orig + omega * aug_mean
            if l2_norm:
                proto = F.normalize(proto, p=2, dim=-1, eps=eps)

            delta = emb - proto.unsqueeze(0)  # (V, N, D)
            # Total Euclidean illumination energy per patch (sum over channels, mean over views)
            patch_var = delta.pow(2).sum(dim=-1).mean(dim=0)  # (N,)

            # Exact Dual-Gram SVD on (N, V, V) to extract top illumination tangent u_p in O(N V^2 D).
            # Solving the tiny (784 x 5 x 5) eigensystem on CPU avoids cuSOLVER launch overhead on older GPUs.
            delta_nvd = delta.permute(1, 0, 2)  # (N, V, D)
            gram_cpu = torch.bmm(delta_nvd, delta_nvd.transpose(1, 2)).cpu()  # (N, V, V)
            eye_v = torch.eye(gram_cpu.shape[-1], dtype=gram_cpu.dtype).unsqueeze(0)
            _, evecs_cpu = torch.linalg.eigh(gram_cpu + 1e-8 * eye_v)
            v_max = evecs_cpu[:, :, -1].to(device=device, dtype=delta_nvd.dtype)  # (N, V)
            tangent = torch.bmm(delta_nvd.transpose(1, 2), v_max.unsqueeze(-1)).squeeze(-1)  # (N, D)
            tangent = F.normalize(tangent, p=2, dim=-1, eps=eps)
        else:
            proto = orig
            patch_var = torch.zeros(orig.shape[0], device=device, dtype=orig.dtype)
            tangent = torch.zeros_like(orig)

        # Stage on CPU to prevent OOM on 4GB GPUs before Coreset subsampling
        all_proto_cpu.append(proto.cpu())
        all_tangent_cpu.append(tangent.cpu())
        all_var_cpu.append(patch_var.cpu())

    full_proto = torch.cat(all_proto_cpu, dim=0)     # (TotalPatches, D) on CPU
    full_tangent = torch.cat(all_tangent_cpu, dim=0) # (TotalPatches, D) on CPU
    full_var = torch.cat(all_var_cpu, dim=0)         # (TotalPatches,) on CPU
    del all_proto_cpu, all_tangent_cpu, all_var_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    seed = int(cfg.get("seed", 3407))
    proj_dim = int(coreset_cfg.get("projection_dim", 128))
    proj = random_projection_matrix(full_proto.shape[1], proj_dim, device, seed + 11)

    # Chunked GPU projection keeps peak VRAM tiny even for >300k patches
    proj_chunks = []
    chunk_size = 8192
    for start in range(0, full_proto.shape[0], chunk_size):
        chunk_gpu = full_proto[start : start + chunk_size].to(device, non_blocking=True)
        proj_chunks.append(chunk_gpu @ proj)
        del chunk_gpu
    del proj
    memory_proj = torch.cat(proj_chunks, dim=0)
    del proj_chunks

    idx_gpu = farthest_point_sampling(memory_proj, ratio=float(coreset_cfg["ratio"]), seed=seed)
    idx_cpu = idx_gpu.cpu()
    del memory_proj, idx_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sel_proto = full_proto[idx_cpu].to(device)
    sel_tangent = full_tangent[idx_cpu].to(device)
    sel_var = full_var[idx_cpu].to(device)

    if use_aug and float(sel_var.max().item()) > 0.0:
        median_var = float(sel_var.median().clamp_min(eps).item())
        max_rel = float(illum_cfg["max_rel_variance"])
        rel_var = (sel_var / median_var).clamp(min=0.0, max=max_rel)
    else:
        median_var = 1.0
        rel_var = torch.zeros_like(sel_var)

    return ICRMemoryBank(
        prototypes=sel_proto,
        tangents=sel_tangent,
        rel_variance=rel_var,
        raw_variance=sel_var,
        median_variance=median_var,
        grid_size=grid_size,
    )


@torch.no_grad()
def score_batch_icr(
    model: FeatureExtractor,
    images: torch.Tensor,
    memory: ICRMemoryBank,
    device: torch.device,
    cfg: dict,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Illumination-Orthogonal & Variance-Calibrated Retrieval + Official PatchCore Density Reweighting.
    """
    illum_cfg = get_illumination_cfg(cfg)
    scoring_cfg = cfg.get("scoring", {})
    mode = str(illum_cfg["scoring_mode"]).lower()
    l2_norm = bool(illum_cfg["l2_normalize_embeddings"])
    eps = float(illum_cfg["eps"])
    gpu_micro_bs = max(1, int(cfg.get("data", {}).get("gpu_micro_batch_size", 1)))

    emb, (grid_h, grid_w) = extract_patch_embeddings(
        model,
        images,
        cfg["model"],
        l2_normalize=l2_norm,
        max_gpu_batch=gpu_micro_bs,
        device=device,
    )

    mem_proto = memory.prototypes
    mem_tan = memory.tangents
    mem_rel_var = memory.rel_variance

    k = max(1, min(int(scoring_cfg.get("knn_k", 9)), mem_proto.shape[0]))
    reweight_nb = max(1, min(int(scoring_cfg.get("reweight_nb", 3)), k))

    beta_par = float(illum_cfg["beta_parallel"])
    beta_orth = float(illum_cfg["beta_ortho"])
    beta_iso = float(illum_cfg["beta_isotropic"])
    max_par_tol_sq = float(illum_cfg["max_parallel_tol_sq"])
    max_orth_tol_sq = float(illum_cfg["max_ortho_tol_sq"])
    sigma = float(illum_cfg["gaussian_sigma"])

    # Mean-centering eliminates FP32 cancellation in matrix-multiply Euclidean cdist
    center = mem_proto.mean(dim=0, keepdim=True)
    mem_centered = mem_proto - center
    m_total = mem_centered.shape[0]
    cdist_chunk = 8192  # Bounds cdist temporary matrix to <= 25 MiB even for very large memory banks

    raw_patch_maps = []
    image_scores = []

    for i in range(emb.shape[0]):
        q = emb[i]  # (N, D)
        q_c = q - center
        if m_total <= cdist_chunk:
            dist = torch.cdist(q_c, mem_centered)  # (N, M)
            _, nn_idx = torch.topk(dist, k=k, largest=False, dim=1)  # (N, k)
            del dist
        else:
            best_vals = None
            best_idx = None
            for m_start in range(0, m_total, cdist_chunk):
                m_end = min(m_total, m_start + cdist_chunk)
                sub_dist = torch.cdist(q_c, mem_centered[m_start:m_end])
                sub_k = min(k, m_end - m_start)
                vals, idxs = torch.topk(sub_dist, k=sub_k, largest=False, dim=1)
                idxs = idxs + m_start
                del sub_dist
                if best_vals is None:
                    best_vals, best_idx = vals, idxs
                else:
                    cat_vals = torch.cat([best_vals, vals], dim=1)
                    cat_idx = torch.cat([best_idx, idxs], dim=1)
                    top_pos = torch.topk(cat_vals, k=k, largest=False, dim=1)[1]
                    best_vals = torch.gather(cat_vals, 1, top_pos)
                    best_idx = torch.gather(cat_idx, 1, top_pos)
            nn_idx = best_idx

        mu_k = mem_proto[nn_idx]          # (N, k, D)
        diff = q.unsqueeze(1) - mu_k      # (N, k, D)
        d2_total = diff.pow(2).sum(dim=-1)  # (N, k) exact local FP32 squared distance

        if mode in {"baseline", "proto_only"}:
            d_eff = torch.sqrt(d2_total + eps)
        elif mode == "isotropic":
            rv = mem_rel_var[nn_idx]  # (N, k)
            denom = (1.0 + beta_iso * rv).clamp(min=1.0, max=max_par_tol_sq)
            d_eff = torch.sqrt(d2_total / denom + eps)
        elif mode == "litp":
            u_k = mem_tan[nn_idx]     # (N, k, D)
            rv = mem_rel_var[nn_idx]  # (N, k)
            proj_par = (diff * u_k).sum(dim=-1)          # (N, k)
            d2_par = proj_par.pow(2)
            d2_orth = (d2_total - d2_par).clamp_min(0.0)

            par_denom = (1.0 + beta_par * rv).clamp(min=1.0, max=max_par_tol_sq)
            orth_denom = (1.0 + beta_orth * rv).clamp(min=1.0, max=max_orth_tol_sq)
            d2_cal = (d2_orth + d2_par / par_denom) / orth_denom
            d_eff = torch.sqrt(d2_cal + eps)
        else:
            raise ValueError(f"Unsupported illumination.scoring_mode: {mode}")

        # Re-rank retrieved neighbors under the illumination-calibrated metric
        d_sorted, _ = torch.sort(d_eff, dim=1)  # (N, k)
        patch_score = d_sorted[:, 0]            # (N,) nearest calibrated neighbor

        # Official PatchCore soft-density image score reweighting (Roth et al., CVPR 2022, Eq. 6)
        max_patch_idx = torch.argmax(patch_score)
        s_max = patch_score[max_patch_idx]
        if reweight_nb > 1:
            local_nb = d_sorted[max_patch_idx, :reweight_nb]
            shift = local_nb.max()
            exp_nb = torch.exp(local_nb - shift)
            denom_sum = exp_nb.sum().clamp_min(eps)
            weight = 1.0 - (torch.exp(s_max - shift) / denom_sum)
            img_score = weight * s_max
        else:
            img_score = s_max

        raw_patch_maps.append(patch_score.reshape(grid_h, grid_w))
        image_scores.append(img_score)

    stacked_patch_maps = torch.stack(raw_patch_maps, dim=0).unsqueeze(1)  # (B, 1, H_p, W_p)
    crop_sz = int(cfg["data"]["image_crop"])
    upsampled = F.interpolate(
        stacked_patch_maps,
        size=(crop_sz, crop_sz),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)  # (B, crop_sz, crop_sz)

    smoothed_maps = gaussian_blur_2d(upsampled, sigma=sigma)
    return torch.stack(image_scores, dim=0), smoothed_maps


def safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def _label_components_fallback(binary_mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Pure-NumPy 8-connected component labeling fallback when SciPy is unavailable."""
    h, w = binary_mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    comp_id = 0
    for r in range(h):
        for c in range(w):
            if binary_mask[r, c] and labels[r, c] == 0:
                comp_id += 1
                labels[r, c] = comp_id
                q = deque([(r, c)])
                while q:
                    cr, cc = q.popleft()
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < h and 0 <= nc < w and binary_mask[nr, nc] and labels[nr, nc] == 0:
                                labels[nr, nc] = comp_id
                                q.append((nr, nc))
    return labels, comp_id


def compute_aupro(
    masks: np.ndarray,
    amaps: np.ndarray,
    max_fpr: float = 0.3,
    num_thresholds: int = 120,
) -> float:
    """
    Computes Area Under the Per-Region Overlap (AUPRO) integrated up to FPR = `max_fpr` (default 0.3),
    matching the MVTec AD / MVTec AD 2 localization evaluation standard.
    - `masks`: (N, H, W) binary ground-truth masks in {0, 1} (including healthy images!)
    - `amaps`: (N, H, W) continuous anomaly score maps
    """
    masks_bin = (masks > 0.5).astype(np.uint8)
    neg_mask = masks_bin == 0
    total_neg = int(neg_mask.sum())
    if total_neg == 0 or int(masks_bin.sum()) == 0:
        return float("nan")

    # Pre-extract per-region anomaly scores and negative-pixel scores for O(N_pixels) sweep
    region_score_lists: List[np.ndarray] = []
    structure = np.ones((3, 3), dtype=np.int32)
    for i in range(masks_bin.shape[0]):
        if masks_bin[i].sum() == 0:
            continue
        if connected_components_2d is not None:
            labeled, n_comp = connected_components_2d(masks_bin[i], structure=structure)
        else:
            labeled, n_comp = _label_components_fallback(masks_bin[i])
        for comp_idx in range(1, n_comp + 1):
            comp_scores = amaps[i][labeled == comp_idx]
            if comp_scores.size > 0:
                region_score_lists.append(np.sort(comp_scores))

    if len(region_score_lists) == 0:
        return float("nan")

    neg_scores_sorted = np.sort(amaps[neg_mask])
    # Sample thresholds densely across the target FPR interval [0, max_fpr]
    fpr_grid = np.linspace(0.0, max_fpr, num_thresholds, dtype=np.float64)
    # Threshold at FPR = f corresponds to quantile (1 - f) of negative pixel scores
    idx_grid = np.clip(
        np.floor((1.0 - fpr_grid) * total_neg).astype(np.int64),
        0,
        total_neg - 1,
    )
    thresholds = neg_scores_sorted[idx_grid]

    # Exact FPR and mean per-region overlap at each threshold via binary search (`searchsorted`)
    first_ge = np.searchsorted(neg_scores_sorted, thresholds, side="left")
    fprs = (total_neg - first_ge).astype(np.float64) / float(total_neg)

    pros = np.zeros_like(thresholds, dtype=np.float64)
    for reg_sorted in region_score_lists:
        reg_len = float(reg_sorted.size)
        tp_start = np.searchsorted(reg_sorted, thresholds, side="left")
        pros += (reg_len - tp_start) / reg_len
    pros /= float(len(region_score_lists))

    # Sort by ascending FPR and restrict to [0, max_fpr]
    order = np.argsort(fprs)
    fprs = fprs[order]
    pros = pros[order]

    valid = fprs <= max_fpr
    if valid.sum() < 2:
        return float("nan")
    fprs_v = fprs[valid]
    pros_v = pros[valid]

    # Ensure endpoints 0.0 and max_fpr are anchored for normalized trapezoidal integration
    if fprs_v[0] > 0.0:
        fprs_v = np.concatenate([[0.0], fprs_v])
        pros_v = np.concatenate([[0.0], pros_v])
    if fprs_v[-1] < max_fpr:
        fprs_v = np.concatenate([fprs_v, [max_fpr]])
        pros_v = np.concatenate([pros_v, [pros_v[-1]]])

    area = float(np.trapezoid(pros_v, fprs_v)) if hasattr(np, "trapezoid") else float(np.trapz(pros_v, fprs_v))
    return area / float(max_fpr)


@torch.no_grad()
def evaluate_category(
    test_loader: DataLoader,
    model: FeatureExtractor,
    memory: ICRMemoryBank,
    device: torch.device,
    cfg: dict,
) -> dict:
    model.eval().to(device)

    img_labels: List[int] = []
    img_scores: List[float] = []
    eval_masks: List[np.ndarray] = []
    eval_maps: List[np.ndarray] = []
    missing_defect_masks = 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch in tqdm(test_loader, desc="Evaluating"):
        images = batch["image"]
        masks = batch["mask"]  # (B, 1, H, W)
        labels = batch["label"]
        mask_valid = batch["mask_valid"].bool()
        missing_defect_masks += int(((labels == 1) & (~mask_valid)).sum().item())

        scores, score_maps = score_batch_icr(
            model=model,
            images=images,
            memory=memory,
            device=device,
            cfg=cfg,
        )

        img_labels.extend(labels.cpu().numpy().tolist())
        img_scores.extend(scores.cpu().numpy().tolist())

        valid_np = mask_valid.cpu().numpy().astype(bool)
        if valid_np.any():
            eval_masks.append(masks.squeeze(1).numpy()[valid_np])
            eval_maps.append(score_maps.cpu().numpy()[valid_np])

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(1e-9, time.perf_counter() - t0)
    n_samples = len(img_labels)

    if eval_masks:
        masks_all = np.concatenate(eval_masks, axis=0)  # (N_valid, H, W)
        maps_all = np.concatenate(eval_maps, axis=0)    # (N_valid, H, W)
        px_labels_flat = (masks_all.reshape(-1) > 0.5).astype(np.uint8)
        px_scores_flat = maps_all.reshape(-1)
        pixel_auc = safe_roc_auc(px_labels_flat, px_scores_flat)
        pixel_ap = safe_average_precision(px_labels_flat, px_scores_flat)
        aupro = compute_aupro(masks_all, maps_all, max_fpr=0.3)
    else:
        pixel_auc = float("nan")
        pixel_ap = float("nan")
        aupro = float("nan")

    img_labels_arr = np.asarray(img_labels, dtype=np.int64)
    img_scores_arr = np.asarray(img_scores, dtype=np.float64)

    mem_bytes = (
        memory.prototypes.numel() * memory.prototypes.element_size()
        + memory.tangents.numel() * memory.tangents.element_size()
        + memory.rel_variance.numel() * memory.rel_variance.element_size()
    )

    illum_cfg = get_illumination_cfg(cfg)
    return {
        "scoring_mode": illum_cfg["scoring_mode"],
        "image_roc_auc": safe_roc_auc(img_labels_arr, img_scores_arr),
        "image_ap": safe_average_precision(img_labels_arr, img_scores_arr),
        "pixel_roc_auc": pixel_auc,
        "pixel_ap": pixel_ap,
        "aupro_30": aupro,
        "num_test_samples": n_samples,
        "num_healthy_test_samples": int((img_labels_arr == 0).sum()),
        "num_anomalous_test_samples": int((img_labels_arr == 1).sum()),
        "num_defect_masks_missing": missing_defect_masks,
        "memory_bank_patches": int(memory.prototypes.shape[0]),
        "memory_size_mb": round(mem_bytes / (1024.0 * 1024.0), 3),
        "inference_ms_per_image": round((elapsed * 1000.0) / max(1, n_samples), 2),
        "fps": round(n_samples / elapsed, 2),
    }


def run_category(
    category: str,
    cfg: dict,
    device: torch.device,
    out_root: Path,
    model: Optional[FeatureExtractor] = None,
) -> dict:
    data_cfg = cfg["data"]

    train_ds = MVTecAD2Dataset(
        root=data_cfg["root"],
        category=category,
        split="train",
        image_resize=data_cfg["image_resize"],
        image_crop=data_cfg["image_crop"],
    )

    test_split = data_cfg.get("test_split", "test")
    test_ds = MVTecAD2Dataset(
        root=data_cfg["root"],
        category=category,
        split=test_split,
        image_resize=data_cfg["image_resize"],
        image_crop=data_cfg["image_crop"],
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=int(data_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    own_model = model is None
    if own_model:
        model = FeatureExtractor(
            backbone_name=cfg["model"]["backbone"],
            layers=cfg["model"]["layers"],
        ).to(device)

    memory = build_memory_bank_icr(
        train_ds=train_ds,
        model=model,
        device=device,
        cfg=cfg,
    )

    metrics = evaluate_category(
        test_loader=test_loader,
        model=model,
        memory=memory,
        device=device,
        cfg=cfg,
    )

    cat_out = out_root / category
    ensure_dir(cat_out)

    torch.save(
        {
            "prototypes": memory.prototypes.cpu(),
            "tangents": memory.tangents.cpu(),
            "rel_variance": memory.rel_variance.cpu(),
            "raw_variance": memory.raw_variance.cpu(),
            "median_variance": memory.median_variance,
            "grid_size": memory.grid_size,
        },
        cat_out / "memory_bank.pt",
    )

    del memory, train_ds, test_ds, test_loader
    if own_model:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    with open(cat_out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[{category}] Results:\n" + json.dumps(metrics, indent=2))
    return metrics


def is_valid_category_dir(p: Path) -> bool:
    if not p.is_dir() or p.name.startswith("."):
        return False
    return (p / "train").is_dir()


def resolve_categories(root: Path, raw_categories) -> List[str]:
    if isinstance(raw_categories, str):
        stripped = raw_categories.strip()
        if stripped.lower() == "all":
            return sorted([p.name for p in root.iterdir() if is_valid_category_dir(p)])
        if "," in stripped:
            return [c.strip() for c in stripped.split(",") if c.strip()]
        return [stripped]

    if isinstance(raw_categories, list):
        if len(raw_categories) == 1 and str(raw_categories[0]).strip().lower() == "all":
            return sorted([p.name for p in root.iterdir() if is_valid_category_dir(p)])
        return [str(c).strip() for c in raw_categories if str(c).strip()]

    raise ValueError(f"Invalid categories: {raw_categories}")


def parse_args():
    parser = argparse.ArgumentParser(description="PatchCore ICR-v2 (LITP) for MVTec AD 2")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Category override: 'all', single name (e.g. 'rice'), or comma-separated (e.g. 'rice,vial')",
    )
    parser.add_argument(
        "--categories",
        type=str,
        nargs="+",
        default=None,
        help="Multi-category override (e.g. --categories all OR --categories can fabric rice vial)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip categories that already have an existing metrics.json in output_dir",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["litp", "isotropic", "proto_only", "baseline"],
        help="Optional scoring_mode override for rapid ablation studies",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional output directory override so baseline outputs are not overwritten",
    )
    return parser.parse_args()


def main():
    print("PatchCore ICR-v2 (LITP): Locally-Aware Features + Local Illumination Tangent Memory")
    args = parse_args()
    cfg = read_yaml(args.config)

    if args.categories is not None:
        if len(args.categories) == 1 and "," in args.categories[0]:
            cfg.setdefault("data", {})["categories"] = [
                c.strip() for c in args.categories[0].split(",") if c.strip()
            ]
        else:
            cfg.setdefault("data", {})["categories"] = args.categories
    elif args.category is not None:
        cfg.setdefault("data", {})["categories"] = args.category
    if args.mode is not None:
        cfg.setdefault("illumination", {})["scoring_mode"] = args.mode
    if args.output_dir is not None:
        cfg.setdefault("output", {})["dir"] = args.output_dir

    seed = int(cfg.get("seed", 3407))
    deterministic = bool(cfg.get("deterministic", True))
    set_seed(seed, deterministic)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_root = Path(cfg["data"]["root"])
    raw_categories = cfg["data"]["categories"]
    categories = resolve_categories(data_root, raw_categories)
    illum_cfg = get_illumination_cfg(cfg)

    out_root = Path(cfg["output"]["dir"])
    ensure_dir(out_root)

    print(f"SCRIPT FILE         = {Path(__file__)}")
    print(f"CONFIG FILE         = {Path(args.config)}")
    print(f"DEVICE              = {device}")
    print(f"SCORING MODE        = {illum_cfg['scoring_mode']}")
    print(f"RESOLVED CATEGORIES = {categories}")
    print(f"OUTPUT DIR          = {out_root}")

    shared_model = FeatureExtractor(
        backbone_name=cfg["model"]["backbone"],
        layers=cfg["model"]["layers"],
    ).to(device)

    per_cat = {}
    for cat in categories:
        existing_metrics_file = out_root / cat / "metrics.json"
        if args.resume and existing_metrics_file.exists():
            with open(existing_metrics_file, "r", encoding="utf-8") as f:
                cached_m = json.load(f)
            if str(cached_m.get("scoring_mode", illum_cfg["scoring_mode"])).lower() == str(illum_cfg["scoring_mode"]).lower():
                print(f"\n========== Skipping completed category (--resume): {cat} ==========")
                per_cat[cat] = cached_m
                continue

        # Reset RNG before each category so category results are identical whether run solo or in "all"
        set_seed(seed, deterministic)
        print(f"\n========== Running category: {cat} ==========")
        per_cat[cat] = run_category(cat, cfg, device, out_root, model=shared_model)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del shared_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Compute macro-averages across evaluated categories
    metric_keys = ["image_roc_auc", "image_ap", "pixel_roc_auc", "pixel_ap", "aupro_30", "fps"]
    mean_metrics = {}
    for mk in metric_keys:
        vals = [
            float(m[mk]) for m in per_cat.values()
            if mk in m and m[mk] is not None and not math.isnan(float(m[mk]))
        ]
        mean_metrics[mk] = round(float(np.mean(vals)), 6) if vals else float("nan")

    summary = {
        "scoring_mode": illum_cfg["scoring_mode"],
        "categories": categories,
        "mean_metrics": mean_metrics,
        "per_category": per_cat,
    }

    with open(out_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nDone.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
