# PatchCore-Based Visual Anomaly Detection Under Illumination Changes

Research code for experimenting with PatchCore-based visual anomaly detection (VAD), with a focus on performance under changing illumination conditions in the MVTec AD 2 benchmark.

> **Project status:** Research prototype / active experimentation. The repository contains baseline implementations and experimental ICR/LITP variants. Results and claims should be treated as experimental until independently reproduced and documented.

## Research focus

Industrial visual inspection systems can experience changes in exposure, shading, reflections, and background or backlight intensity. Such changes may alter feature representations and anomaly scores, even when the inspected object is normal.

This project provides code for:
- running PatchCore-style baselines;
- evaluating on selected MVTec AD 2 categories or multiple categories;
- experimenting with illumination-aware feature and distance handling;
- comparing scoring modes for ablation studies;
- saving per-category metrics and aggregate summaries.

The current implementation is benchmark-oriented. It does not claim validation on a production inspection line.

## Repository contents

| File | Purpose |
|---|---|
| `patchcore_baseline.py` | Config-driven PatchCore baseline using the project’s original configuration format. |
| `patchcore_baseline_ad2.py` | Standalone PatchCore baseline with MVTec AD 2 support and a dedicated AD2 configuration. |
| `patchcore_icr.py` | Earlier ICR experimental implementation. |
| `patchcore_icr_improved_all.py` | ICR-v2/LITP experimental implementation for configured categories, with scoring-mode overrides. |
| `patchcore_icr_improved_vial.py` | ICR-v2/LITP variant with category selection and resume support; useful for focused or staged runs. |
| `config.yaml` | Configuration for `patchcore_baseline.py`. |
| `config_ad2_all.yaml` | Configuration for `patchcore_baseline_ad2.py`. |
| `config_icr_all.yaml` | ICR-v2 configuration for multiple categories. |
| `config_icr_vial.yaml` | ICR-v2 configuration focused on the `vial` category. |
| `GITHUB_CONNECTION_TEST.md` | Small file used to verify repository write access. |

Generated outputs, datasets, model weights, and local environments are intentionally excluded from version control.

## Method variants and experimental modes

The improved ICR-v2 scripts expose the following `illumination.scoring_mode` choices:

| Mode | Intended role |
|---|---|
| `litp` | Main experimental mode: local illumination tangent projection with variance calibration. |
| `isotropic` | Scalar distance adjustment based on normalized illumination variance. |
| `proto_only` | Uses illumination-augmented feature prototypes without the additional distance weighting. |
| `baseline` | PatchCore-style baseline scoring within the same experimental script/configuration. |

These names describe implementation paths in this repository; they are not, by themselves, evidence of an improvement. Compare modes under the same data split, category set, preprocessing, and evaluation protocol.

## Requirements

The scripts use Python and common scientific-computing / deep-learning packages, including:

- Python (the project has been developed in a Windows environment; the exact supported version has not yet been pinned);
- PyTorch and torchvision, installed as a mutually compatible pair for the target CPU/CUDA environment;
- NumPy;
- Pillow;
- PyYAML;
- scikit-learn;
- tqdm (used by the ICR implementation).

Install PyTorch and torchvision using the official selector so that the installed build matches your operating system and CUDA setup: <https://pytorch.org/get-started/locally/>.

Then install the other packages:

```bash
python -m pip install numpy pillow pyyaml scikit-learn tqdm
```

No fully pinned `requirements.txt` is currently provided. Record the Python, PyTorch, torchvision, CUDA, and package versions used for each reported experiment.

## Dataset

The code expects the MVTec AD 2 dataset to be downloaded and available locally. The dataset itself is **not included** in this repository. Obtain it from the official source and follow its terms of use:

- MVTec AD 2: <https://www.mvtec.com/company/research/datasets/mvtec-ad-2>

The scripts use category-based directory layouts. Depending on the script and selected split, expected paths include structures such as:

```text
<dataset_root>/
  <category>/
    train/
      good/
    test/
      good/
      <defect_type>/
    test_public/
      good/
      bad/
      ground_truth/
        <defect_type>/
    ground_truth/
      <defect_type>/
```

The exact folders used depend on the configuration and script. In particular, the AD2 baseline configuration currently selects `test_public`, while the ICR configuration currently selects `test`. Check the dataset release and the evaluation protocol before changing these settings; do not assume that different splits are interchangeable.

## Configure paths before running

The committed YAML files currently contain machine-specific Windows paths (for example, dataset and output paths on drive `E:\\`). **Edit these paths for your own machine before running a script.**

For example, in the relevant YAML file, set the dataset root and output directory to valid local paths:

```yaml
data:
  root: "E:/path/to/MVTec AD 2"

output:
  dir: "E:/path/to/experiment_outputs"
```

The exact key names differ between configuration files. For `config_ad2_all.yaml`, the top-level keys are `root` and `output_dir`; follow the structure already present in that file rather than copying the example block verbatim.

## Running experiments

Run commands from the repository root, after activating the Python environment and editing the paths in the selected configuration.

### 1. Original PatchCore baseline

```bash
python patchcore_baseline.py --config config.yaml
```

### 2. MVTec AD 2 PatchCore baseline

```bash
python patchcore_baseline_ad2.py --config config_ad2_all.yaml
```

### 3. Earlier ICR implementation

```bash
python patchcore_icr.py --config config_icr_all.yaml
```

### 4. Improved ICR-v2/LITP implementation

Run the configured category set:

```bash
python patchcore_icr_improved_all.py --config config_icr_all.yaml
```

Run only the `vial` category, overriding the configured category:

```bash
python patchcore_icr_improved_all.py --config config_icr_all.yaml --category vial
```

Run an ablation mode and write to a separate output directory:

```bash
python patchcore_icr_improved_all.py --config config_icr_all.yaml --mode isotropic --output_dir E:/patchcore_project/outputs/ablation_isotropic
```

Supported `--mode` values are `litp`, `isotropic`, `proto_only`, and `baseline`.

### 5. Improved ICR-v2/LITP focused or resumable run

The vial-oriented script accepts category selection, scoring-mode overrides, output-directory overrides, and `--resume`.

```bash
python patchcore_icr_improved_vial.py --config config_icr_vial.yaml --category vial
```

To skip categories that already have a `metrics.json` in the selected output directory:

```bash
python patchcore_icr_improved_vial.py --config config_icr_vial.yaml --resume
```

Check each script’s command-line help for the exact options available in the checked-out revision:

```bash
python patchcore_icr_improved_vial.py --help
```

## Outputs and evaluation

The scripts write experiment artifacts to the output directory specified in the YAML configuration or by a supported command-line override. Depending on the implementation, outputs include per-category metrics and aggregate files such as `metrics.json`, `summary.json`, or `summary.csv`.

The repository’s experiments include image-level and pixel-level anomaly-detection evaluation. When comparing results, report the exact:
- script and Git commit;
- configuration file and any command-line overrides;
- dataset version, split, and categories;
- random seed and device/software versions;
- image-level and pixel-level metrics that the script actually computes;
- runtime and peak GPU memory, where measured.

Do not compare scores from different splits or evaluation settings as if they were directly equivalent. Keep raw experiment outputs backed up separately; they are excluded from Git by `.gitignore`.

## Reproducibility and resource notes

- The configuration files use seed `3407` and deterministic settings where specified.
- CUDA is used when available by the scripts; some scripts can fall back to CPU.
- Batch size, GPU micro-batch size, image dimensions, coreset ratio, and feature layers affect memory use and results.
- For GPUs with limited VRAM, begin with a single category and conservative batch settings before scaling up.
- Deterministic settings do not guarantee bit-for-bit identical results across different hardware, drivers, or library versions.

## Version-control policy

Keep this repository focused on source code and lightweight configuration/documentation.

Do not commit:
- the MVTec AD 2 dataset or other datasets;
- generated output folders such as `outputs/`, `results/`, and `runs/`;
- model checkpoints or weights such as `*.pth`, `*.pt`, and `*.ckpt`;
- virtual environments, caches, logs, credentials, or `.env` files.

The current `.gitignore` is intended to exclude these items. Review it before adding new data or artifact types.

## Current limitations and next documentation tasks

- Dependency versions are not yet pinned in a lock file or a complete `requirements.txt`.
- Configuration files still contain local absolute paths and should be made portable.
- The experimental method and its ablations require systematic validation across categories and controlled illumination conditions.
- No performance table is included here because benchmark results should be added only with their exact evaluation settings and reproducible evidence.

## Citation

If you use this code in academic work, cite the original PatchCore work and the MVTec AD 2 dataset paper/dataset according to their official citation instructions. Add a project-specific citation only after the method and publication details are finalized.

## License

No open-source license has been added. Unless a license is explicitly added, reuse and redistribution of this repository's code are not granted by an open-source license.

---

**Repository:** [Roohbakhsh88/patchcore_project](https://github.com/Roohbakhsh88/patchcore_project)
