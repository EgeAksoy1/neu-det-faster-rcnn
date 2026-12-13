# NEU-DET Steel Surface Defect Detection with Faster R-CNN

A modular PyTorch implementation for detecting steel surface defects on the **NEU-DET** dataset using **Faster R-CNN (ResNet-50-FPN)**. The repository implements a controlled, multi-seed experimental pipeline (**Protocol-v2**) comparing training from scratch (**B0: Random Init**) against transfer learning (**E1: COCO Pre-trained**).

All core logic is organized under `src/` for reproducibility, clean experimentation across local and Google Colab environments, and a deployed Flask inference service.

**Live demo:** https://neu-det-faster-rcnn.onrender.com/ (NEU-DET Inspector, INT8 ONNX model on CPU)  
**Colab notebook:** https://colab.research.google.com/drive/1dvqh3z_zPqN-ZV__AH3Ib-9dh2weXHlE?usp=sharing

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
├── scripts/
│   └── export_onnx.py   # E1 -> ONNX (opset 16) + dynamic INT8 (Conv/MatMul/Gemm), 400 px, 150 RoIs
├── web/                 # Flask + Waitress inference app (ONNX Runtime CPU, Neon PostgreSQL, Cloudinary)
├── notebooks/
│   └── int8_deployment_eval.ipynb  # Held-out test mAP and CPU latency of the deployed INT8 model
├── demo.ipynb           # End-to-end orchestration notebook & saved Protocol-v2 submission evidence
├── requirements.txt     # Python dependencies (training, evaluation, ONNX export)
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
    ├── train/
    │   ├── annotations/          # Pascal VOC .xml files
    │   └── images/<class>/       # .jpg images, one folder per class
    └── validation/
        ├── annotations/
        └── images/<class>/
```
This is the layout of the Kaggle NEU-DET mirror. `demo.ipynb` merges both folders and builds its own 70/15/15 split from `results/split_manifest.csv`.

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
git clone https://github.com/EgeAksoy1/neu-det-faster-rcnn.git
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

Protocol-v2 run on Google Colab (Tesla T4), held-out test split (n = 270). Values from `final_test_multiseed_summary.csv`; identical to the project paper (Table 6).

| Metric | B0 (Random Init) | E1 (COCO Pre-trained) | Delta Mean (E1 - B0) |
| :--- | :---: | :---: | :---: |
| **mAP@0.5** | `0.4840 ± 0.0151` | `0.7834 ± 0.0074` | `+0.2994` |
| **mAP@0.5:0.95** | `0.1946 ± 0.0078` | `0.4187 ± 0.0029` | `+0.2241` |
| **AP@0.5 (crazing)** | `0.2096 ± 0.0216` | `0.5321 ± 0.0227` | `+0.3225` |
| **AP@0.5 (inclusion)** | `0.4137 ± 0.0381` | `0.7641 ± 0.0139` | `+0.3504` |
| **AP@0.5 (patches)** | `0.7974 ± 0.0143` | `0.9312 ± 0.0031` | `+0.1338` |
| **AP@0.5 (pitted_surface)** | `0.4349 ± 0.0114` | `0.8768 ± 0.0164` | `+0.4419` |
| **AP@0.5 (rolled-in_scale)** | `0.2964 ± 0.0137` | `0.6108 ± 0.0159` | `+0.3144` |
| **AP@0.5 (scratches)** | `0.7520 ± 0.0414` | `0.9855 ± 0.0050` | `+0.2336` |
| **Latency (ms/image, T4)** | `32.14 ± 0.34` | `33.18 ± 0.47` | `+1.04` |
| **Throughput (FPS, T4)** | `31.12 ± 0.34` | `30.15 ± 0.43` | `-0.98` |

### Key Findings
* **Substantial Transfer Learning Gain:** E1 outperforms B0 by **+0.2994** in `mAP@0.5` (`0.4840 → 0.7834`) and by **+0.2241** in `mAP@0.5:0.95` (`0.1946 → 0.4187`), with low variance across the three seeds.
* **Per-Class Improvements:** Every class improves, led by **`pitted_surface`** (**+0.4419**), **`inclusion`** (**+0.3504**), and **`crazing`** (**+0.3225**). Crazing and rolled-in_scale remain the hardest E1 classes.
* **No Inference Overhead:** Both models share the same architecture, so GPU latency is practically unchanged (~33 ms/image on a T4).

---

## Deployment: INT8 ONNX Web Application

The seed-42 E1 checkpoint is exported with `scripts/export_onnx.py` (ONNX opset 16, internal scale 400 px, 150 RPN proposals, dynamic INT8 quantization of Conv/MatMul/Gemm) to `e1_400_r150_int8.onnx` (≈40 MB, [release v1.0-model](https://github.com/EgeAksoy1/neu-det-faster-rcnn/releases/tag/v1.0-model)). The `web/` Flask app serves it with ONNX Runtime on CPU (Waitress, single process, Render free tier 512 MB; ≈174 MB stable / ≈304 MB peak RAM).

Held-out test evaluation of the deployed configuration (E1 seed 42, n = 270, `notebooks/int8_deployment_eval.ipynb`):

| Configuration | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: |
| FP32 PyTorch, 1000 proposals | `0.7819` | `0.4157` |
| FP32 PyTorch, 150 proposals | `0.7745` | `0.4126` |
| **INT8 ONNX, 150 proposals (deployed)** | **`0.7577`** | **`0.4015`** |

Single-thread CPU latency (AMD Ryzen 7 7840HS, batch 1, 150 proposals, 50 test images): FP32 PyTorch 682.7 ms vs INT8 ONNX 459.8 ms (median).

---

## Roadmap

* [x] Modularize notebook code into clean `src/` modules
* [x] Implement leakage-free duplicate auditing (MD5 + MAE) and multi-seed Protocol-v2
* [x] Add multi-seed validation/test reporting and synchronized latency benchmarking
* [x] Build a Flask web interface for single-image defect inference and bounding-box visualization
* [x] Export E1 to INT8 ONNX and deploy on a CPU-only 512 MB instance
* [x] Evaluate the deployed INT8 model on the held-out test split
* [ ] Repeat the INT8 evaluation for all three seeds

---

## Submission Notes (HW4 Checkpoint 3)

| Item | Details |
| :--- | :--- |
| **Data source and version** | NEU surface defect database (Song & Yan, 2013), Kaggle NEU-DET mirror, accessed 29 Nov 2026; 1,800 images, 4,189 boxes; license listed as Unknown, so images are not stored in Git. Shared copy used by `demo.ipynb`: https://drive.google.com/file/d/13kGO99hQTQLA7b0ol9mvG7hlWidlRbTt/view |
| **Class mapping** | 0 background, 1 crazing, 2 inclusion, 3 patches, 4 pitted_surface, 5 rolled-in_scale, 6 scratches (`src/config.py`) |
| **Split** | `results/split_manifest.csv`: 1,260 train / 269 validation / 270 test, stratified, seed 42, duplicate `patches_105` removed |
| **Configs and seeds** | All hyperparameters in `src/config.py` (SGD lr 0.005, momentum 0.9, wd 5e-4, batch 4, 15 epochs, milestones 10/13, 400–600 px); training seeds 42, 123, 2026 |
| **Run IDs** | `b0_baseline_seed{42,123,2026}` and `e1_coco_pretrained_seed{42,123,2026}` (checkpoint and JSON history names); TensorBoard runs are `B0_RandomInit_seed{N}` and `E1_COCO_Pretrained_seed{N}` |
| **Hardware and runtime** | Google Colab, Tesla T4 (14.6 GB), CUDA 13.0, Python 3.13, PyTorch 2.14.1, torchvision 0.29.1 |
| **Training time** | All six runs took about 2.5–3 hours in total on the T4 (team wall-clock estimate). Training resumes from `*_last.pth` after a disconnect. |
| **Checkpoints** | Public Drive folder: https://drive.google.com/drive/folders/1tZSRMZHnMwQKrsAL_jNlwUKj0ytHxcaX (`*_best.pth` 158 MB, `*_last.pth` resume files). Put them in `checkpoints/` (local) or `MyDrive/NEU_DET_Checkpoints_protocol_v2` (Colab). |
| **Selected model** | `e1_coco_pretrained_seed42_best.pth` (E1, seed 42, best validation mAP@[0.5:0.95]); INT8 ONNX version: `e1_400_r150_int8.onnx` (GitHub release v1.0-model) |
| **TensorBoard logs** | Public Drive folder: https://drive.google.com/drive/folders/1lH0T9yvxAWFj1nNpzxWvST-ZfdcfPp0J (one subfolder per run). New runs write to `logs/` (local) or `MyDrive/NEU_DET_Logs_protocol_v2` (Colab); open with `%tensorboard --logdir "{LOG_DIR}"` |
| **Expected outputs** | Test mAP@0.5 0.4840 ± 0.0151 (B0) and 0.7834 ± 0.0074 (E1), see the table above; GPU latency varies by Colab session (32–38 ms/image) while mAP values are identical |

### Evaluate and infer without retraining
1. Run `demo.ipynb` Sections 1–4 (setup, data download, split, loaders).
2. Run Section 4b: it downloads the six `*_best.pth` checkpoints, their histories and the saved result files from the public Drive folder (about 1 GB). Skip Section 5, which would retrain all six models.
3. Section 6: validation curves and table; Section 8: held-out test evaluation; Section 10: the selected E1 checkpoint is loaded and run on held-out test images, with ground truth and a box-level table for `inclusion_75`.

### Restrictions
* A GPU runtime (T4) is needed for training; evaluation and Section 10 also run on CPU, but slowly.
* The dataset license is not stated by the mirror; the shared zip is for course evaluation only.
* The web application asks for a free account (Create one on the login page). It runs on Render's free tier and may need about one minute to wake up.

