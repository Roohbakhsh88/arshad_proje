#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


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
        mask_dir / f"{stem}.png",
        mask_dir / f"{stem}.jpg",
        mask_dir / f"{stem}.bmp",
    ]
    for c in candidates:
        if c.exists():
            return c

    fallback = sorted(mask_dir.glob(f"{stem}*"))
    for c in fallback:
        if c.is_file() and is_image_file(c):
            return c

    return None


def get_model(backbone_name: str):
    if backbone_name == "wide_resnet50_2":
        weights = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        model = models.wide_resnet50_2(weights=weights)
        channels = {"layer2": 512, "layer3": 1024}
    elif backbone_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        model = models.resnet50(weights=weights)
        channels = {"layer2": 512, "layer3": 1024}
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    return model, channels


class FeatureExtractor(nn.Module):
    def __init__(self, backbone_name: str, layers: Sequence[str]):
        super().__init__()
        self.backbone_name = backbone_name
        self.layers = list(layers)
        self.model, self.channels = get_model(backbone_name)
        self.model.eval()

        self._features = {}
        for name in self.layers:
            module = dict(self.model.named_modules()).get(name, None)
            if module is None:
                raise ValueError(f"Layer not found in backbone: {name}")
            module.register_forward_hook(self._make_hook(name))

    def _make_hook(self, name: str):
        def hook(module, inp, out):
            self._features[name] = out
        return hook

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        self._features = {}
        _ = self.model(x)
        return {k: self._features[k] for k in self.layers}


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
        self.image_resize = image_resize
        self.image_crop = image_crop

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

        self.image_transform_plain = transforms.Compose(
            [
                transforms.Resize((self.image_resize, self.image_resize)),
                transforms.CenterCrop(self.image_crop),
            ]
        )

        self.mask_transform = transforms.Compose(
            [
                transforms.Resize((self.image_resize, self.image_resize), interpolation=transforms.InterpolationMode.NEAREST),
                transforms.CenterCrop(self.image_crop),
                transforms.ToTensor(),
            ]
        )

        self.items = self._build_index()
        if len(self.items) == 0:
            raise RuntimeError(f"No images found for split='{self.split}' in {self.category_dir}")

    def _resolve_test_dir(self) -> Path:
        candidates = [
            self.category_dir / self.split,
        ]

        if self.split == "test":
            candidates.extend(
                [
                    self.category_dir / "test",
                    self.category_dir / "test_public",
                ]
            )
        elif self.split == "test_public":
            candidates.extend(
                [
                    self.category_dir / "test_public",
                    self.category_dir / "test",
                ]
            )
        elif self.split == "test_private":
            candidates.append(self.category_dir / "test_private")

        for c in candidates:
            if c.exists():
                return c

        raise FileNotFoundError(
            f"Test directory not found. Checked: {[str(c) for c in candidates]}"
        )

    def _build_index(self) -> List[SampleItem]:
        items: List[SampleItem] = []

        if self.split == "train":
            train_good = self.category_dir / "train" / "good"
            if not train_good.exists():
                raise FileNotFoundError(f"Train directory not found: {train_good}")
            for img_path in list_images_recursive(train_good):
                items.append(
                    SampleItem(
                        image_path=img_path,
                        mask_path=None,
                        label=0,
                        defect_type="good",
                    )
                )

        elif self.split in {"test", "test_public", "test_private"}:
            test_dir = self._resolve_test_dir()

            subdirs = [d for d in sorted(test_dir.iterdir()) if d.is_dir()]

            if len(subdirs) == 0:
                flat_images = list_images_recursive(test_dir)
                for img_path in flat_images:
                    items.append(
                        SampleItem(
                            image_path=img_path,
                            mask_path=None,
                            label=0,
                            defect_type="unknown",
                        )
                    )
                return items

            for defect_dir in subdirs:
                defect_type = defect_dir.name
                image_paths = list_images_recursive(defect_dir)

                if defect_type.lower() == "ground_truth":
                    continue

                for img_path in image_paths:
                    if defect_type.lower() == "good":
                        items.append(
                            SampleItem(
                                image_path=img_path,
                                mask_path=None,
                                label=0,
                                defect_type="good",
                            )
                        )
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

                        items.append(
                            SampleItem(
                                image_path=img_path,
                                mask_path=mask_path,
                                label=1,
                                defect_type=defect_type,
                            )
                        )

        else:
            raise ValueError(f"Unknown split: {self.split}")

        return items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        img_pil = pil_loader(item.image_path)
        img_tensor = self.image_transform(img_pil)

        if item.mask_path is not None and item.mask_path.exists():
            mask_pil = pil_mask_loader(item.mask_path)
            mask_tensor = self.mask_transform(mask_pil)
            mask_tensor = (mask_tensor > 0.5).float()
        else:
            mask_tensor = torch.zeros((1, self.image_crop, self.image_crop), dtype=torch.float32)

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(item.label, dtype=torch.long),
            "path": str(item.image_path),
            "defect_type": item.defect_type,
            "index": idx,
        }


class IlluminationAugmentor:
    def __init__(
        self,
        brightness_jitter: float = 0.20,
        gamma_min: float = 0.80,
        gamma_max: float = 1.20,
        shading_strength: float = 0.25,
    ):
        self.brightness_jitter = brightness_jitter
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.shading_strength = shading_strength

    def _apply_gamma(self, img: Image.Image, gamma: float) -> Image.Image:
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = np.clip(arr, 1e-6, 1.0) ** gamma
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def _apply_shading(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = random.uniform(0.2 * w, 0.8 * w)
        cy = random.uniform(0.2 * h, 0.8 * h)
        sigma = random.uniform(0.35, 0.65) * max(w, h)
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        gaussian = np.exp(-dist2 / (2 * sigma * sigma))
        sign = random.choice([-1.0, 1.0])
        shade = 1.0 + sign * self.shading_strength * gaussian
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = arr * shade[..., None]
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0).astype(np.uint8)
        return Image.fromarray(arr)

    def _apply_backlight(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        overlay = Image.new("L", (w, h), 0)
        arr = np.zeros((h, w), dtype=np.float32)

        direction = random.choice(["left", "right", "top", "bottom"])
        if direction == "left":
            grad = np.tile(np.linspace(1.0, 0.0, w, dtype=np.float32), (h, 1))
        elif direction == "right":
            grad = np.tile(np.linspace(0.0, 1.0, w, dtype=np.float32), (h, 1))
        elif direction == "top":
            grad = np.tile(np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None], (1, w))
        else:
            grad = np.tile(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (1, w))

        arr = np.clip(grad * 255.0 * random.uniform(0.15, 0.35), 0, 255).astype(np.uint8)
        overlay = Image.fromarray(arr, mode="L").filter(ImageFilter.GaussianBlur(radius=random.uniform(15, 35)))
        overlay_rgb = Image.merge("RGB", (overlay, overlay, overlay))
        return Image.blend(img, overlay_rgb, alpha=random.uniform(0.15, 0.35))

    def __call__(self, img: Image.Image) -> Image.Image:
        out = img.copy()

        b = random.uniform(1.0 - self.brightness_jitter, 1.0 + self.brightness_jitter)
        out = ImageEnhance.Brightness(out).enhance(b)

        g = random.uniform(self.gamma_min, self.gamma_max)
        out = self._apply_gamma(out, g)

        out = self._apply_shading(out)

        if random.random() < 0.5:
            out = self._apply_backlight(out)

        return out


def build_train_base_transform(image_resize: int, image_crop: int):
    return transforms.Compose(
        [
            transforms.Resize((image_resize, image_resize)),
            transforms.CenterCrop(image_crop),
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
def extract_patch_embeddings(
    model: FeatureExtractor,
    x: torch.Tensor,
    target_dim: int,
) -> torch.Tensor:
    feats = model(x)
    feat_list = [feats[k] for k in model.layers]

    ref_h, ref_w = feat_list[0].shape[-2:]
    aligned = []
    for f in feat_list:
        if f.shape[-2:] != (ref_h, ref_w):
            f = F.interpolate(f, size=(ref_h, ref_w), mode="bilinear", align_corners=False)
        aligned.append(f)

    emb = torch.cat(aligned, dim=1)
    b, c, h, w = emb.shape
    emb = emb.permute(0, 2, 3, 1).reshape(b, h * w, c)

    if c != target_dim:
        if c > target_dim:
            emb = emb[:, :, :target_dim]
        else:
            pad = torch.zeros((b, h * w, target_dim - c), device=emb.device, dtype=emb.dtype)
            emb = torch.cat([emb, pad], dim=-1)

    return emb


def random_projection_matrix(in_dim: int, out_dim: int, device: torch.device, seed: int) -> torch.Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    proj = torch.randn(in_dim, out_dim, generator=g, device=device) / math.sqrt(out_dim)
    return proj


def farthest_point_sampling(x: torch.Tensor, ratio: float) -> torch.Tensor:
    n = x.shape[0]
    m = max(1, int(n * ratio))
    if m >= n:
        return torch.arange(n, device=x.device)

    selected = torch.empty(m, dtype=torch.long, device=x.device)
    first = torch.randint(0, n, (1,), device=x.device).item()
    selected[0] = first

    dist = torch.cdist(x[first:first + 1], x).squeeze(0)

    for i in range(1, m):
        idx = torch.argmax(dist)
        selected[i] = idx
        new_dist = torch.cdist(x[idx:idx + 1], x).squeeze(0)
        dist = torch.minimum(dist, new_dist)

    return selected


@torch.no_grad()
def build_memory_bank_icr(
    train_ds: Dataset,
    model: FeatureExtractor,
    device: torch.device,
    cfg: dict,
) -> Tuple[torch.Tensor, torch.Tensor]:
    illum_cfg = cfg["illumination"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    coreset_cfg = cfg["coreset"]

    base_tf = build_train_base_transform(data_cfg["image_resize"], data_cfg["image_crop"])
    norm_tf = build_norm_transform()

    augmentor = IlluminationAugmentor(
        brightness_jitter=illum_cfg["brightness_jitter"],
        gamma_min=illum_cfg["gamma_min"],
        gamma_max=illum_cfg["gamma_max"],
        shading_strength=illum_cfg["shading_strength"],
    )

    all_proto = []
    all_stability = []

    model.eval().to(device)

    for item in tqdm(train_ds.items, desc="Building ICR memory"):
        img_pil = pil_loader(item.image_path)
        base_pil = base_tf(img_pil)

        views = [base_pil]
        for _ in range(int(illum_cfg["num_aug_views"])):
            views.append(augmentor(base_pil))

        batch = torch.stack([norm_tf(v) for v in views], dim=0).to(device)
        emb = extract_patch_embeddings(model, batch, model_cfg["target_dim"])
        emb = F.normalize(emb, p=2, dim=-1)

        proto = emb.mean(dim=0)
        var = ((emb - proto.unsqueeze(0)) ** 2).mean(dim=0).mean(dim=-1)
        stability = 1.0 / (1.0 + illum_cfg["stability_alpha"] * var + illum_cfg["eps"])

        all_proto.append(proto)
        all_stability.append(stability)

    memory = torch.cat(all_proto, dim=0)
    stability = torch.cat(all_stability, dim=0)

    proj = random_projection_matrix(
        in_dim=memory.shape[1],
        out_dim=coreset_cfg["projection_dim"],
        device=device,
        seed=cfg["seed"],
    )
    memory_proj = memory @ proj

    idx = farthest_point_sampling(memory_proj, ratio=coreset_cfg["ratio"])
    memory = memory[idx]
    stability = stability[idx]

    return memory, stability


@torch.no_grad()
def score_batch_icr(
    model: FeatureExtractor,
    images: torch.Tensor,
    memory_bank: torch.Tensor,
    memory_stability: torch.Tensor,
    device: torch.device,
    cfg: dict,
) -> Tuple[torch.Tensor, torch.Tensor]:
    images = images.to(device)
    emb = extract_patch_embeddings(model, images, cfg["model"]["target_dim"])
    emb = F.normalize(emb, p=2, dim=-1)

    b, n, d = emb.shape
    mem = F.normalize(memory_bank, p=2, dim=-1)
    k = int(cfg["scoring"]["knn_k"])

    patch_maps = []
    image_scores = []

    for i in range(b):
        q = emb[i]
        dist = torch.cdist(q, mem)
        nn_dist, nn_idx = torch.topk(dist, k=k, largest=False, dim=1)

        nn_stab = memory_stability[nn_idx]
        weighted = nn_dist / nn_stab.clamp_min(cfg["illumination"]["eps"])
        patch_score = weighted.mean(dim=1)

        side = int(math.sqrt(n))
        patch_map = patch_score.reshape(side, side)
        patch_map = F.interpolate(
            patch_map.unsqueeze(0).unsqueeze(0),
            size=(cfg["data"]["image_crop"], cfg["data"]["image_crop"]),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)

        image_score = patch_score.max()

        patch_maps.append(patch_map)
        image_scores.append(image_score)

    patch_maps = torch.stack(patch_maps, dim=0)
    image_scores = torch.stack(image_scores, dim=0)
    return image_scores, patch_maps


def safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


@torch.no_grad()
def evaluate_category(
    test_loader: DataLoader,
    model: FeatureExtractor,
    memory_bank: torch.Tensor,
    memory_stability: torch.Tensor,
    device: torch.device,
    cfg: dict,
) -> dict:
    model.eval().to(device)

    img_labels = []
    img_scores = []
    px_labels = []
    px_scores = []

    for batch in tqdm(test_loader, desc="Evaluating"):
        images = batch["image"]
        masks = batch["mask"]
        labels = batch["label"]

        scores, score_maps = score_batch_icr(
            model=model,
            images=images,
            memory_bank=memory_bank,
            memory_stability=memory_stability,
            device=device,
            cfg=cfg,
        )

        img_labels.extend(labels.cpu().numpy().tolist())
        img_scores.extend(scores.cpu().numpy().tolist())

        px_labels.append(masks.numpy().reshape(masks.shape[0], -1))
        px_scores.append(score_maps.cpu().numpy().reshape(score_maps.shape[0], -1))

    px_labels = np.concatenate(px_labels, axis=0).reshape(-1)
    px_scores = np.concatenate(px_scores, axis=0).reshape(-1)

    return {
        "image_roc_auc": safe_roc_auc(np.array(img_labels), np.array(img_scores)),
        "pixel_roc_auc": safe_roc_auc(px_labels, px_scores),
        "num_test_samples": len(img_labels),
    }


def run_category(category: str, cfg: dict, device: torch.device, out_root: Path) -> dict:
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
        batch_size=data_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    model = FeatureExtractor(
        backbone_name=cfg["model"]["backbone"],
        layers=cfg["model"]["layers"],
    ).to(device)

    memory_bank, memory_stability = build_memory_bank_icr(
        train_ds=train_ds,
        model=model,
        device=device,
        cfg=cfg,
    )

    metrics = evaluate_category(
        test_loader=test_loader,
        model=model,
        memory_bank=memory_bank,
        memory_stability=memory_stability,
        device=device,
        cfg=cfg,
    )

    cat_out = out_root / category
    ensure_dir(cat_out)

    torch.save(
        {
            "memory_bank": memory_bank.cpu(),
            "memory_stability": memory_stability.cpu(),
        },
        cat_out / "memory_bank.pt",
    )

    with open(cat_out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def resolve_categories(root: Path, raw_categories):
    if isinstance(raw_categories, str):
        if raw_categories.lower() == "all":
            return sorted([p.name for p in root.iterdir() if p.is_dir()])
        return [raw_categories]

    if isinstance(raw_categories, list):
        if len(raw_categories) == 1 and str(raw_categories[0]).lower() == "all":
            return sorted([p.name for p in root.iterdir() if p.is_dir()])
        return raw_categories

    raise ValueError(f"Invalid categories: {raw_categories}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = read_yaml(args.config)

    seed = int(cfg.get("seed", 3407))
    deterministic = bool(cfg.get("deterministic", True))
    set_seed(seed, deterministic)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_root = Path(cfg["data"]["root"])
    raw_categories = cfg["data"]["categories"]
    categories = resolve_categories(data_root, raw_categories)

    print(f"SCRIPT FILE = {Path(__file__)}")
    print(f"CONFIG FILE = {Path(args.config)}")
    print(f"RAW CATEGORIES = {raw_categories}")
    print(f"device: {device}")
    print(f"RESOLVED CATEGORIES = {categories}")

    out_root = Path(cfg["output"]["dir"])
    ensure_dir(out_root)

    per_cat = {}
    for cat in categories:
        print(f"\n========== Running category: {cat} ==========")
        per_cat[cat] = run_category(cat, cfg, device, out_root)

    summary = {
        "categories": categories,
        "per_category": per_cat,
    }

    with open(out_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nDone.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
