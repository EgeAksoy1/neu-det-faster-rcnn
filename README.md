# NEU-DET Steel Surface Defect Detection with Faster R-CNN

A modular PyTorch implementation for detecting steel surface defects on the **NEU-DET** dataset using **Faster R-CNN (ResNet-50-FPN)**. The repository implements a controlled, multi-seed experimental pipeline (**Protocol-v2**) comparing training from scratch (**B0: Random Init**) against transfer learning (**E1: COCO Pre-trained**).

All core logic is organized under `src/` for reproducibility, clean experimentation across local and Google Colab environments, and straightforward integration into a future Flask inference service.

---

## Key Highlights (Protocol-v2: `v2_primary_map_bn_safe`)

* **Matched Architecture Control:** Both `B0` and `E1` share an identical 7-class (`background` + 6 defect classes) Faster R-CNN ResNet-50-FPN architecture with standard BatchNorm layers, `trainable_backbone_layers=5`, and identical input scaling (`min_size=400`, `max_size=600`).
* **Multi-Seed Reproducibility:** Every experiment is executed across 3 independent random seeds (`42`, `123`, `2026`) using seed-isolated training DataLoaders (`make_train_loader`) and deterministic head initialization.
* **Leakage-Free Data Splits:** Automated MD5 hash and pixel-level Mean Absolute Error (MAE) duplicate auditing removes exact/near duplicates before stratified train/validation/test splitting (`split_manifest.csv`).
* **BatchNorm-Safe Validation Loss:** Validation loss is computed without corrupting running BatchNorm statistics.
* **Primary Checkpoint Selection:** Best checkpoints (`*_best.pth`) are selected strictly by COCO **`mAP@[0.5:0.95]`** on the validation set rather than loss alone.
* **Cross-Environment Path Resolution:** Automatically detects Google Colab (`IN_COLAB`) vs. local execution to map dataset, checkpoint, TensorBoard log, and result directories without manual path edits.
* **Synchronized Inference Benchmarking:** Test evaluation measures both detection accuracy (`mAP@0.5`, `mAP@0.5:0.95`, per-class `AP@0.5`) and pure inference speed (`ms/image` and `FPS`) using GPU warm-up passes and `torch.cuda.synchronize()`.

---

## Repository Structure

```text
neu-det-faster-rcnn/
├── src/
│   ├── __init__.py
│   ├── config.py        # Environment detection, paths, hyperparameters, seeds, model groups
│   ├── dataset.py       # XML parsing, MD5/MAE duplicate audit, stratified splits, DataLoaders
│   ├── model.py         # Matched Faster R-CNN builders: build_b0() and build_e1()
│   ├── train.py         # Training/resume loop, BN-safe val loss, TensorBoard, 6-run orchestrator
│   ├── evaluate.py      # Multi-seed validation/test evaluation, latency benchmarking, CSV/JSON export
│   └── visualize.py     # Mean ± Std learning curves, per-class AP bar charts, GT vs. Pred grids
├── demo.ipynb           # End-to-end orchestration notebook & saved Protocol-v2 submission evidence
├── requirements.txt     # Python dependencies
├── .gitignore           # Excludes datasets, model weights, logs, and generated artifacts
└── README.md
```

> **Note on Ignored Directories:** `checkpoints/`, `logs/`, and `results/` are intentionally excluded from Git to keep the repository lightweight. Running `ensure_artifact_dirs()` in `src/config.py` creates them automatically.

---

## Dataset Setup (NEU-DET)

The project uses the **NEU Surface Defect Database (NEU-DET)** consisting of 6 steel surface defect categories:

1. `crazing`
2. `inclusion`
3. `patches`
4. `pitted_surface`
5. `rolled-in_scale`
6. `scratches`

### Local Setup
Download the NEU-DET dataset (images and Pascal VOC XML annotations) and extract it under the local `data/` directory:

```text
data/
└── NEU-DET/
    ├── IMAGES/       # or train/validation image folders matching dataset.py
    └── ANNOTATIONS/  # Pascal VOC .xml files
```

### Google Colab Setup
Upload the dataset archive to Google Drive. When `demo.ipynb` runs in Colab, `src/config.py` automatically mounts Google Drive and maps artifacts to:
* `NEU_DET_Checkpoints_protocol_v2` (`CHECKPOINT_DIR`)
* `NEU_DET_Logs_protocol_v2` (`LOG_DIR`)
* `NEU_DET_Results_protocol_v2` (`RESULTS_DIR`)

---

## Experimental Setup

| Parameter | B0 (Baseline) | E1 (Transfer Learning) |
| :--- | :--- | :--- |
| **Backbone & Detector** | Faster R-CNN ResNet-50-FPN | Faster R-CNN ResNet-50-FPN |
| **Initialization** | Random (`weights=None`, `weights_backbone=None`) | COCO Pre-trained (`DEFAULT` weights) |
| **Trainable Backbone Layers** | 5 (Full fine-tuning) | 5 (Full fine-tuning) |
| **Input Resize Range** | `min_size=400`, `max_size=600` | `min_size=400`, `max_size=600` |
| **Number of Classes** | 7 (`background` + 6 defect classes) | 7 (`background` + 6 defect classes) |
| **Seeds** | `42`, `123`, `2026` | `42`, `123`, `2026` |
| **Epochs per Run** | 15 | 15 |
| **Best Model Criterion** | Validation `mAP@[0.5:0.95]` | Validation `mAP@[0.5:0.95]` |

---

## Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/EgeAksoy1/neu-det-faster-rcnn.git](https://github.com/EgeAksoy1/neu-det-faster-rcnn.git)
cd neu-det-faster-rcnn
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

### 3. Install Dependencies
Install PyTorch matching your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining packages:

```bash
pip install -r requirements.txt
```

---

## Usage

### Running via `demo.ipynb` (Recommended)
Open `demo.ipynb` in VS Code, JupyterLab, or Google Colab and execute cells sequentially:

1. **Data Audit & Splitting:** Audits duplicates (MD5 & MAE), removes leakage, builds stratified train/val/test splits, and saves `split_manifest.csv`.
2. **Multi-Seed Training:** Calls `run_all_experiments(train_dataset, val_loader)` to train all 6 runs (3 seeds × 2 models) with checkpoint resume support.
3. **TensorBoard Monitoring:**
   ```python
   from src.config import LOG_DIR
   %load_ext tensorboard
   %tensorboard --logdir "{LOG_DIR}"
   ```
4. **Validation Analysis & Learning Curves:** Calls `run_multiseed_validation_analysis(val_loader, idx_to_label)` to generate Mean ± Std loss/mAP curves and `validation_multiseed_summary.csv`.
5. **Final Test Evaluation & Per-Class AP Chart:** Calls `run_multiseed_test_evaluation(test_loader, idx_to_label)` and `plot_test_per_class_ap_multiseed(test_means, test_stds)`.
6. **Qualitative Inspection:** Calls `visualize_model_predictions(...)` to render 2×3 Ground Truth vs. Prediction grids across all 6 defect classes.

### Re-plotting Saved Test Charts Without Re-running Inference
If `final_test_raw_per_seed.json` already exists in `results/`:

```python
import os
from src.config import RESULTS_DIR
from src.evaluate import load_test_stats_from_json
from src.visualize import plot_test_per_class_ap_multiseed

test_means, test_stds = load_test_stats_from_json(
    os.path.join(RESULTS_DIR, "final_test_raw_per_seed.json")
)
plot_test_per_class_ap_multiseed(test_means, test_stds)
```

---

## Generated Artifacts

Running the full pipeline saves the following outputs:

* **Checkpoints & Histories (`checkpoints/`):**
  * `{b0_baseline,e1_coco_pretrained}_seed{42,123,2026}_best.pth`
  * `{b0_baseline,e1_coco_pretrained}_seed{42,123,2026}_history_epoch_15.json`
* **Evaluation Tables & Raw Logs (`results/`):**
  * `validation_multiseed_summary.csv`
  * `final_test_multiseed_summary.csv`
  * `final_test_raw_per_seed.json`
* **Figures (`results/`, 300 DPI):**
  * `b0_baseline_multiseed_learning_curves.png`
  * `e1_coco_pretrained_multiseed_learning_curves.png`
  * `b0_vs_e1_multiseed_comparison_curves.png`
  * `test_per_class_ap_multiseed.png`
  * `b0_validation_predictions.png` & `e1_validation_predictions.png`

---

## Final Test Results Summary (Mean ± Std across 3 Seeds)

| Metric | B0 (Random Init) | E1 (COCO Pre-trained) | Delta Mean (E1 - B0) |
| :--- | :---: | :---: | :---: |
| **mAP@0.5** | `0.4890 ± 0.0051` | `0.7742 ± 0.0050` | `+0.2852` |
| **mAP@0.5:0.95** | `0.2003 ± 0.0038` | `0.4112 ± 0.0061` | `+0.2108` |
| **AP@0.5 (crazing)** | `0.1940 ± 0.0212` | `0.5305 ± 0.0232` | `+0.3366` |
| **AP@0.5 (inclusion)** | `0.4076 ± 0.0369` | `0.7825 ± 0.0082` | `+0.3749` |
| **AP@0.5 (patches)** | `0.7919 ± 0.0057` | `0.9289 ± 0.0078` | `+0.1370` |
| **AP@0.5 (pitted_surface)** | `0.4419 ± 0.0163` | `0.8581 ± 0.0224` | `+0.4161` |
| **AP@0.5 (rolled-in_scale)** | `0.2970 ± 0.0227` | `0.5728 ± 0.0343` | `+0.2758` |
| **AP@0.5 (scratches)** | `0.8015 ± 0.0076` | `0.9724 ± 0.0072` | `+0.1710` |
| **Latency (ms/image)** | `16.82 ± 0.23` | `16.56 ± 0.08` | `-0.26` |
| **Throughput (FPS)** | `59.46 ± 0.81` | `60.39 ± 0.28` | `+0.93` |

### Key Findings
* **Substantial Transfer Learning Gain:** COCO pre-training (**E1**) outperforms random initialization (**B0**) by **+0.2852** in `mAP@0.5` (`0.4890 → 0.7742`) and more than doubles strict localization accuracy in `mAP@0.5:0.95` (`0.2003 → 0.4112`, **+0.2108**), with low variance across all three seeds.
* **Per-Class Improvements:** Every defect class benefits significantly from transfer learning, led by **`pitted_surface`** (**+0.4161**), **`inclusion`** (**+0.3749**), and **`crazing`** (**+0.3366**), while **`scratches`** (`0.9724`) and **`patches`** (`0.9289`) reach >92% AP@0.5.
* **No Inference Overhead:** Because both models share an identical matched architecture, inference efficiency remains practically unchanged (~16.6 ms/image, ~60 FPS).

---

## Roadmap

* [x] Modularize notebook code into clean `src/` modules
* [x] Implement leakage-free duplicate auditing (MD5 + MAE) and multi-seed Protocol-v2
* [x] Add multi-seed validation/test reporting and synchronized latency benchmarking
* [ ] Build a Flask web interface for single-image defect inference and bounding-box visualization