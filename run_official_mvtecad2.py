import os
import sys
import csv
import json
import time
import random
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from scipy import ndimage
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)

# =====================================================================
# فقط این دو مسیر را با مسیر واقعی روی کامپیوتر خودتان تنظیم کنید:
DATASET_DIR = r"E:\Mechatronics\MVTec AD2"            # مسیر پوشه دیتاست MVTec AD 2
PATCHCORE_DIR = r"E:\patchcore_project\Patchcore_baseline"  # مسیر پوشه Patchcore_baseline
# =====================================================================

# افزودن src مخزن رسمی آمازون به مسیر پایتون
PC_SRC = Path(PATCHCORE_DIR) / "src"
if not PC_SRC.exists():
    raise FileNotFoundError(f"مسیر src مخزن رسمی پیدا نشد: {PC_SRC}")
sys.path.insert(0, str(PC_SRC))

import faiss  # noqa: E402
import patchcore.backbones  # noqa: E402
import patchcore.common  # noqa: E402
import patchcore.patchcore  # noqa: E402
import patchcore.sampler  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MVTECAD2_CATEGORIES = [
    "can",
    "fabric",
    "fruit_jelly",
    "rice",
    "sheet_metal",
    "vial",
    "wallplugs",
    "walnuts",
]


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------
# ۱. سازگارسازی ایمن FaissNN آمازون با Windows / faiss-cpu
# ---------------------------------------------------------------------
class SafeFaissNN(patchcore.common.FaissNN):
    """جلوگیری از خطای StandardGpuResources روی ویندوز هنگام نصب بودن faiss-cpu."""

    def __init__(self, on_gpu: bool = False, num_workers: int = 4):
        has_faiss_gpu = hasattr(faiss, "StandardGpuResources") and hasattr(
            faiss, "GpuIndexFlatL2"
        )
        super().__init__(on_gpu=(on_gpu and has_faiss_gpu), num_workers=num_workers)


# ---------------------------------------------------------------------
# ۲. لودر دقیق MVTec AD 2 منطبق با ساختار واقعی سیستم شما (test_public)
# ---------------------------------------------------------------------
class MVTecAD2PublicDataset(Dataset):
    def __init__(
        self,
        root: str,
        category: str,
        split: str = "train",  # "train" یا "test_public"
        resize: int = 256,
        imagesize: int = 224,
    ):
        super().__init__()
        self.root = Path(root)
        self.category = category
        self.split = split
        self.cat_dir = self.root / category

        self.transform_img = transforms.Compose(
            [
                transforms.Resize((resize, resize), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(imagesize),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        self.transform_mask = transforms.Compose(
            [
                transforms.Resize((resize, resize), interpolation=transforms.InterpolationMode.NEAREST),
                transforms.CenterCrop(imagesize),
                transforms.ToTensor(),
            ]
        )

        self.samples = []
        self.missing_masks = 0
        self._collect_samples()

    def _collect_samples(self):
        valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

        if self.split == "train":
            good_dir = self.cat_dir / "train" / "good"
            if not good_dir.exists():
                raise FileNotFoundError(f"پوشه آموزش پیدا نشد: {good_dir}")
            for p in sorted(good_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in valid_exts:
                    self.samples.append((p, None, 0, "good"))

        elif self.split == "test_public":
            test_dir = self.cat_dir / "test_public"
            gt_root = test_dir / "ground_truth"
            if not test_dir.exists():
                raise FileNotFoundError(f"پوشه test_public پیدا نشد: {test_dir}")

            for sub in sorted(test_dir.iterdir()):
                if not sub.is_dir() or sub.name == "ground_truth":
                    continue
                anomaly_type = sub.name
                is_anomaly = 0 if anomaly_type == "good" else 1

                for img_p in sorted(sub.iterdir()):
                    if not (img_p.is_file() and img_p.suffix.lower() in valid_exts):
                        continue

                    mask_p = None
                    if is_anomaly == 1:
                        gt_sub = gt_root / anomaly_type
                        candidates = [
                            gt_sub / f"{img_p.stem}_mask{img_p.suffix}",
                            gt_sub / f"{img_p.stem}_mask.png",
                            gt_sub / img_p.name,
                            gt_sub / f"{img_p.stem}.png",
                        ]
                        for c in candidates:
                            if c.exists():
                                mask_p = c
                                break
                        if mask_p is None:
                            self.missing_masks += 1

                    self.samples.append((img_p, mask_p, is_anomaly, anomaly_type))
        else:
            raise ValueError(f"Split نامعتبر: {self.split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_p, mask_p, is_anomaly, anomaly_type = self.samples[idx]
        image = Image.open(img_p).convert("RGB")
        image = self.transform_img(image)

        if mask_p is not None:
            mask = Image.open(mask_p).convert("L")
            mask = self.transform_mask(mask)
            mask = (mask > 0.5).float()
        else:
            mask = torch.zeros((1, image.shape[1], image.shape[2]), dtype=torch.float32)

        return {
            "image": image,
            "mask": mask,
            "is_anomaly": is_anomaly,
            "anomaly": anomaly_type,
            "image_path": str(img_p),
        }


# ---------------------------------------------------------------------
# ۳. محاسبه دقیق متریک‌ها: AUROC, AP, F1-max (Image/Pixel) و AU-PRO@0.30 & 0.05
# ---------------------------------------------------------------------
def compute_optimal_f1(y_true: np.ndarray, y_score: np.ndarray):
    """محاسبه بیشینه F1 (F1-max) و آستانه بهینه روی منحنی Precision-Recall."""
    y_true = np.asarray(y_true).astype(np.int32).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
    denom = precisions + recalls
    f1_scores = np.divide(
        2.0 * precisions * recalls,
        denom,
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0,
    )
    best_idx = int(np.argmax(f1_scores))
    best_f1 = float(f1_scores[best_idx])
    best_thresh = (
        float(thresholds[min(best_idx, len(thresholds) - 1)])
        if len(thresholds) > 0
        else 0.0
    )
    return best_f1, best_thresh


def compute_aupro_at_limits(
    masks: np.ndarray,
    amaps: np.ndarray,
    max_fprs=(0.30, 0.05),
    num_thresholds: int = 300,
) -> dict:
    """
    محاسبه دقیق استاندارد MVTec AU-PRO در یک بار پیمایش آستانه‌ها برای چند سقف FPR
    (مثلاً 0.30 و 0.05) با وزن‌دهی برابر به هر ناحیه همبند معیوب (Connected Component).
    """
    masks_bin = (np.asarray(masks) > 0.5).astype(np.uint8)
    amaps = np.asarray(amaps, dtype=np.float64)
    if masks_bin.ndim == 4:
        masks_bin = masks_bin.squeeze(1)
    if amaps.ndim == 4:
        amaps = amaps.squeeze(1)

    min_s, max_s = float(amaps.min()), float(amaps.max())
    if max_s - min_s < 1e-12:
        return {lim: 0.0 for lim in max_fprs}

    # برچسب‌گذاری مؤلفه‌های همبند ۸-همسایگی روی هر تصویر معیوب
    structure = np.ones((3, 3), dtype=np.int32)
    comp_slices = []  # (img_idx, coords_tuple, area)
    for i in range(len(masks_bin)):
        if masks_bin[i].max() == 0:
            continue
        labeled, n_comp = ndimage.label(masks_bin[i], structure=structure)
        for cid in range(1, n_comp + 1):
            coords = np.where(labeled == cid)
            area = len(coords[0])
            if area > 0:
                comp_slices.append((i, coords, float(area)))

    if not comp_slices:
        return {lim: float("nan") for lim in max_fprs}

    neg_mask = masks_bin == 0
    total_neg = float(np.sum(neg_mask))
    if total_neg == 0:
        return {lim: float("nan") for lim in max_fprs}

    # نمونه‌برداری متراکم از آستانه‌ها (تمرکز بیشتر روی ناحیه FPR پایین تا 0.05 هم فوق‌دقیق باشد)
    neg_scores = amaps[neg_mask]
    max_lim = max(max_fprs)
    q_low = max(0.0, 1.0 - min(1.0, max_lim * 1.15))
    low_th = float(np.quantile(neg_scores, q_low))
    thresholds = np.unique(
        np.concatenate(
            [
                np.linspace(min_s, low_th, num_thresholds // 4, endpoint=False),
                np.linspace(low_th, max_s, num_thresholds),
            ]
        )
    )

    fprs = []
    pros = []
    for th in thresholds:
        pred = amaps >= th
        fp = float(np.sum(pred & neg_mask))
        fpr = fp / total_neg

        overlaps = [
            float(np.sum(pred[img_i][coords])) / area
            for (img_i, coords, area) in comp_slices
        ]
        pro = float(np.mean(overlaps))
        fprs.append(fpr)
        pros.append(pro)

    fprs = np.asarray(fprs, dtype=np.float64)
    pros = np.asarray(pros, dtype=np.float64)

    # مرتب‌سازی بر حسب FPR صعودی و افزودن نقاط مرزی (0, 0)
    order = np.argsort(fprs)
    fprs = fprs[order]
    pros = pros[order]

    # یکتاسازی FPRها با حفظ بیشینه PRO در نقاط هم‌مقدار
    uniq_fprs, inv = np.unique(fprs, return_inverse=True)
    uniq_pros = np.zeros_like(uniq_fprs)
    np.maximum.at(uniq_pros, inv, pros)

    if uniq_fprs[0] > 0.0:
        uniq_fprs = np.insert(uniq_fprs, 0, 0.0)
        uniq_pros = np.insert(uniq_pros, 0, 0.0)

    results = {}
    for lim in max_fprs:
        mask_l = uniq_fprs <= lim
        x = uniq_fprs[mask_l]
        y = uniq_pros[mask_l]
        if x[-1] < lim:
            y_end = float(np.interp(lim, uniq_fprs, uniq_pros))
            x = np.append(x, lim)
            y = np.append(y, y_end)
        trapz_fn = getattr(np, "trapezoid", None) or np.trapz
        area = float(trapz_fn(y, x))
        results[lim] = area / float(lim)

    return results


# ---------------------------------------------------------------------
# ۴. اجرای کامل کد رسمی آمازون روی یک دسته
# ---------------------------------------------------------------------
def run_single_category(category: str, args, device: torch.device, out_root: Path) -> dict:
    train_ds = MVTecAD2PublicDataset(
        root=args.dataset_dir,
        category=category,
        split="train",
        resize=args.resize,
        imagesize=args.imagesize,
    )
    test_ds = MVTecAD2PublicDataset(
        root=args.dataset_dir,
        category=category,
        split="test_public",
        resize=args.resize,
        imagesize=args.imagesize,
    )

    if test_ds.missing_masks > 0:
        raise RuntimeError(
            f"در دسته {category} تعداد {test_ds.missing_masks} ماسک در test_public/ground_truth پیدا نشد!"
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # ایمن‌ترین حالت در ویندوز برای جلوگیری از سربار RAM/multiprocessing
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    n_healthy = sum(1 for s in test_ds.samples if s[2] == 0)
    n_anom = sum(1 for s in test_ds.samples if s[2] == 1)
    print(
        f"[{category}] Train={len(train_ds)} | Test_Public={len(test_ds)} "
        f"(Good={n_healthy}, Bad={n_anom}, MissingMasks={test_ds.missing_masks})"
    )

    # ساخت دقیق PatchCore با ماژول‌های اصلی آمازون
    backbone = patchcore.backbones.load(args.backbone)
    backbone.name = args.backbone

    sampler = patchcore.sampler.ApproximateGreedyCoresetSampler(
        percentage=args.coreset_percentage,
        device=device,
    )
    nn_method = SafeFaissNN(on_gpu=False, num_workers=4)

    pc_model = patchcore.patchcore.PatchCore(device)
    pc_model.load(
        backbone=backbone,
        layers_to_extract_from=args.layers,
        device=device,
        input_shape=(3, args.imagesize, args.imagesize),
        pretrain_embed_dimension=args.pretrain_embed_dim,
        target_embed_dimension=args.target_embed_dim,
        patchsize=args.patchsize,
        anomaly_score_num_nn=args.num_nn,  # رفع باگ تایپی run_patchcore.py آمازون
        featuresampler=sampler,
        nn_method=nn_method,
    )

    # آموزش (ساخت Memory Bank + Coreset Subsampling رسمی آمازون)
    t_fit0 = time.perf_counter()
    pc_model.fit(train_loader)
    fit_sec = time.perf_counter() - t_fit0

    # استخراج تعداد پچ‌های بانک حافظه
    mem_patches = int(pc_model.anomaly_scorer.nn_method.search_index.ntotal)
    mem_size_mb = round((mem_patches * args.target_embed_dim * 4) / (1024 ** 2), 3)

    # استنتاج و زمان‌سنجی دقیق روی test_public
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_inf0 = time.perf_counter()

    img_scores, pred_masks, img_labels, gt_masks = [], [], [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Inferring [{category}]"):
            images = batch["image"]
            b_scores, b_masks = pc_model._predict(images)
            img_scores.extend(b_scores)
            pred_masks.extend(b_masks)
            img_labels.extend(batch["is_anomaly"].numpy().tolist())
            gt_masks.extend(batch["mask"].numpy())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inf_sec = time.perf_counter() - t_inf0

    # نرمال‌سازی Min-Max امتیازها دقیقاً مطابق خط 209 فایل bin/run_patchcore.py آمازون
    scores_arr = np.asarray(img_scores, dtype=np.float64)
    if scores_arr.max() - scores_arr.min() > 1e-12:
        scores_arr = (scores_arr - scores_arr.min()) / (scores_arr.max() - scores_arr.min())

    amaps_arr = np.asarray(pred_masks, dtype=np.float64)
    if amaps_arr.max() - amaps_arr.min() > 1e-12:
        amaps_arr = (amaps_arr - amaps_arr.min()) / (amaps_arr.max() - amaps_arr.min())

    labels_arr = np.asarray(img_labels, dtype=np.int32)
    gt_masks_arr = (np.asarray(gt_masks) > 0.5).astype(np.int32)
    if gt_masks_arr.ndim == 4:
        gt_masks_arr = gt_masks_arr.squeeze(1)

    # محاسبه متریک‌های سطح تصویر
    image_roc_auc = float(roc_auc_score(labels_arr, scores_arr))
    image_ap = float(average_precision_score(labels_arr, scores_arr))
    image_f1, image_f1_th = compute_optimal_f1(labels_arr, scores_arr)

    # محاسبه متریک‌های سطح پیکسل
    flat_gt = gt_masks_arr.reshape(-1)
    flat_pred = amaps_arr.reshape(-1)
    pixel_roc_auc = float(roc_auc_score(flat_gt, flat_pred))
    pixel_ap = float(average_precision_score(flat_gt, flat_pred))
    pixel_f1, pixel_f1_th = compute_optimal_f1(flat_gt, flat_pred)

    # محاسبه AU-PRO @ 0.30 و AU-PRO @ 0.05
    print(f"[{category}] Computing AU-PRO@0.30 and AU-PRO@0.05 ...")
    aupro_dict = compute_aupro_at_limits(
        gt_masks_arr, amaps_arr, max_fprs=(0.30, 0.05), num_thresholds=300
    )

    ms_per_img = round((inf_sec / max(1, len(test_ds))) * 1000.0, 2)
    fps = round(len(test_ds) / max(1e-9, inf_sec), 2)

    metrics = {
        "model": "official_amazon_patchcore",
        "split": "test_public",
        "backbone": args.backbone,
        "image_roc_auc": image_roc_auc,
        "image_ap": image_ap,
        "image_f1": image_f1,
        "pixel_roc_auc": pixel_roc_auc,
        "pixel_ap": pixel_ap,
        "pixel_f1": pixel_f1,
        "aupro_30": float(aupro_dict[0.30]),
        "aupro_05": float(aupro_dict[0.05]),
        "image_f1_threshold": image_f1_th,
        "pixel_f1_threshold": pixel_f1_th,
        "num_train_samples": len(train_ds),
        "num_test_samples": len(test_ds),
        "num_healthy_test_samples": n_healthy,
        "num_anomalous_test_samples": n_anom,
        "num_defect_masks_missing": test_ds.missing_masks,
        "memory_bank_patches": mem_patches,
        "memory_size_mb": mem_size_mb,
        "fit_seconds": round(fit_sec, 2),
        "inference_ms_per_image": ms_per_img,
        "fps": fps,
    }

    cat_out = out_root / category
    cat_out.mkdir(parents=True, exist_ok=True)
    with open(cat_out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if args.save_model:
        pc_model.save_to_path(str(cat_out), prepend="")

    # آزادسازی کامل VRAM برای دسته بعدی روی GTX 950M 4GB
    del pc_model, backbone, sampler, nn_method, amaps_arr, gt_masks_arr, flat_pred, flat_gt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[{category}] DONE -> ImgAUROC={image_roc_auc:.4f} | ImgF1={image_f1:.4f} | "
        f"PxAUROC={pixel_roc_auc:.4f} | PxF1={pixel_f1:.4f} | "
        f"AUPRO@0.30={metrics['aupro_30']:.4f} | AUPRO@0.05={metrics['aupro_05']:.4f} | FPS={fps}"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Official Amazon PatchCore on MVTec AD 2 (test_public)")
    parser.add_argument("--dataset_dir", type=str, default=DATASET_DIR)
    parser.add_argument("--category", type=str, default="vial", help="'vial', 'can', ... or 'all'")
    parser.add_argument("--out_dir", type=str, default="results_official_patchcore_ad2")
    parser.add_argument("--backbone", type=str, default="wideresnet50")
    parser.add_argument("--layers", nargs="+", default=["layer2", "layer3"])
    parser.add_argument("--pretrain_embed_dim", type=int, default=1024)
    parser.add_argument("--target_embed_dim", type=int, default=1024)
    parser.add_argument("--patchsize", type=int, default=3)
    parser.add_argument("--coreset_percentage", type=float, default=0.10)
    parser.add_argument("--num_nn", type=int, default=1)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--imagesize", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_model", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Official Amazon PatchCore on device: {device}")

    if args.category.lower() == "all":
        categories = MVTECAD2_CATEGORIES
    else:
        categories = [c.strip() for c in args.category.split(",") if c.strip()]

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    per_category = {}
    for cat in categories:
        print("\n" + "=" * 65)
        print(f"Evaluating Category: {cat}")
        print("=" * 65)
        per_category[cat] = run_single_category(cat, args, device, out_root)

    metric_keys = [
        "image_roc_auc",
        "image_ap",
        "image_f1",
        "pixel_roc_auc",
        "pixel_ap",
        "pixel_f1",
        "aupro_30",
        "aupro_05",
        "fps",
    ]
    mean_metrics = {
        k: round(float(np.mean([per_category[c][k] for c in categories])), 6)
        for k in metric_keys
    }

    summary = {
        "model": "official_amazon_patchcore",
        "split": "test_public",
        "categories": categories,
        "mean_metrics": mean_metrics,
        "per_category": per_category,
    }
    with open(out_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ذخیره جدول CSV آماده برای مقاله
    csv_fields = [
        "category",
        "num_train_samples",
        "num_test_samples",
        "memory_bank_patches",
        "image_roc_auc",
        "image_ap",
        "image_f1",
        "pixel_roc_auc",
        "pixel_ap",
        "pixel_f1",
        "aupro_30",
        "aupro_05",
        "inference_ms_per_image",
        "fps",
    ]
    with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for c in categories:
            writer.writerow({k: per_category[c][k] for k in csv_fields if k != "category"} | {"category": c})
        if len(categories) > 1:
            mean_row = {"category": "MEAN"}
            for k in csv_fields[1:]:
                mean_row[k] = round(float(np.mean([per_category[c][k] for c in categories])), 6)
            writer.writerow(mean_row)

    print("\n" + "=" * 65)
    print(f"ALL DONE! Summary saved to: {out_root / 'summary.csv'} & {out_root / 'summary.json'}")
    print("Mean Metrics:", json.dumps(mean_metrics, indent=2))


if __name__ == "__main__":
    main()
