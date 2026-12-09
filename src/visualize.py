from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np
import os
import pandas as pd
import torch
from matplotlib.lines import Line2D
from torchvision.transforms import functional as F

from src.config import (
    DEVICE,
    NUM_CLASSES,
    ID_TO_LABEL,
    VIS_SCORE_THRESHOLD,
    RESULTS_DIR,
)
from src.config import (
    DEVICE,
    NUM_CLASSES,
    ID_TO_LABEL,
    VIS_SCORE_THRESHOLD,
    RESULTS_DIR,
    SEEDS,
)
from src.model import build_b0


def plot_eda_samples(df: pd.DataFrame, save_path: Optional[str] = None) -> None:
    """Her kusur sınıfından 1 örnek görseli gerçek bounding box'larıyla çizer."""
    classes = sorted(df["primary_class"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()

    for idx, cls in enumerate(classes):
        sample = df[df["primary_class"] == cls].iloc[0]
        img = Image.open(sample["img_path"]).convert("RGB")
        axes[idx].imshow(img)
        axes[idx].set_title(f"{cls} ({sample['image_id']})")
        axes[idx].axis("off")

        # Gerçek (ground truth) kutuları ve sınıf etiketlerini görsel üzerine ekle
        for box, lbl in zip(sample["boxes"], sample["labels"]):
            xmin, ymin, xmax, ymax = box
            rect = patches.Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                linewidth=2, edgecolor="lime", facecolor="none"
            )
            axes[idx].add_patch(rect)
            axes[idx].text(
                xmin, max(0, ymin - 3), lbl, color="yellow",
                fontsize=8, backgroundcolor="black"
            )

    plt.suptitle("NEU-DET Sample Images with Ground Truth Bounding Boxes", fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

def plot_top_similar_pairs(
    df: pd.DataFrame,
    mae_matrix: np.ndarray,
    id_to_split: dict,
    top_k: int = 3,
    save_path: Optional[str] = None,
) -> None:
    """MAE matrisine göre veri setindeki birbirine en yakın top_k görsel çiftini yan yana çizer."""
    iu, ju = np.triu_indices(len(df), k=1)
    pair_maes = mae_matrix[iu, ju]
    top_indices = np.argsort(pair_maes)[:top_k]

    fig, axes = plt.subplots(top_k, 2, figsize=(8, 3.3 * top_k))
    # top_k=1 verilirse axes 1D döneceği için 2D garanti altına al
    if top_k == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_i, k in enumerate(top_indices):
        i, j = iu[k], ju[k]
        mae_val = pair_maes[k]

        with Image.open(df.iloc[i]["img_path"]) as im_i:
            img_i = im_i.convert("L").copy()
        with Image.open(df.iloc[j]["img_path"]) as im_j:
            img_j = im_j.convert("L").copy()

        id_i, id_j = df.iloc[i]["image_id"], df.iloc[j]["image_id"]

        axes[row_i, 0].imshow(img_i, cmap="gray")
        axes[row_i, 0].set_title(f"{id_i} ({id_to_split[id_i]})")
        axes[row_i, 0].axis("off")

        axes[row_i, 1].imshow(img_j, cmap="gray")
        axes[row_i, 1].set_title(f"{id_j} ({id_to_split[id_j]}) | MAE: {mae_val:.2f}")
        axes[row_i, 1].axis("off")

    plt.suptitle(f"Top {top_k} Most Similar Image Pairs in NEU-DET (Visual Verification)", fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

def plot_single_learning_curves_multiseed(
    agg_hist: dict,
    model_title: str,
    n_seeds: int,
    save_path: Optional[str] = None,
) -> None:
    """Tek bir model için çoklu seed Mean ± Std gölgeli Loss ve Validation mAP eğrilerini çizer."""
    epochs_range = np.arange(1, len(agg_hist["train_loss"]["mean"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Sol grafik: Eğitim ve Doğrulama Kaybı (Mean ± Std gölgeli bant)
    for key, label, color, marker in [
        ("train_loss", "Train Loss", "tab:blue", "o"),
        ("val_loss", "Validation Loss", "tab:orange", "s"),
    ]:
        mean_v = agg_hist[key]["mean"]
        std_v = agg_hist[key]["std"]
        axes[0].plot(epochs_range, mean_v, label=label, color=color, marker=marker, markersize=4)
        axes[0].fill_between(epochs_range, mean_v - std_v, mean_v + std_v, color=color, alpha=0.2)

    axes[0].set_title(f"{model_title} - Loss Curves (Mean ± Std, n={n_seeds})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Total Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Sağ grafik: Doğrulama mAP@0.5 ve COCO mAP@0.5:0.95 (Mean ± Std gölgeli bant)
    for key, label, color, marker in [
        ("val_map_50", "Val mAP@0.5", "green", "o"),
        ("val_map", "Val mAP@0.5:0.95", "darkorange", "s"),
    ]:
        mean_v = agg_hist[key]["mean"]
        std_v = agg_hist[key]["std"]
        axes[1].plot(epochs_range, mean_v, label=label, color=color, marker=marker, markersize=4)
        axes[1].fill_between(epochs_range, mean_v - std_v, mean_v + std_v, color=color, alpha=0.2)

    axes[1].set_title(f"{model_title} - Validation mAP (Mean ± Std, n={n_seeds})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Saved multi-seed learning curves to: {save_path}")
    plt.show()


def plot_comparison_curves_multiseed(
    agg_b0: dict,
    agg_e1: dict,
    n_seeds: int,
    save_path: Optional[str] = None,
) -> None:
    """B0 ve E1 modellerinin Validation Loss ve Validation mAP@0.5 (Mean ± Std) eğrilerini üst üste çizer."""
    ep_b0 = np.arange(1, len(agg_b0["val_loss"]["mean"]) + 1)
    ep_e1 = np.arange(1, len(agg_e1["val_loss"]["mean"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Sol grafik: Validation Loss Karşılaştırması (B0 vs. E1)
    b0_m, b0_s = agg_b0["val_loss"]["mean"], agg_b0["val_loss"]["std"]
    e1_m, e1_s = agg_e1["val_loss"]["mean"], agg_e1["val_loss"]["std"]

    axes[0].plot(ep_b0, b0_m, label="B0 (Random Init)", color="tab:red", linestyle="--", marker="o", markersize=4)
    axes[0].fill_between(ep_b0, b0_m - b0_s, b0_m + b0_s, color="tab:red", alpha=0.18)

    axes[0].plot(ep_e1, e1_m, label="E1 (COCO Pre-trained)", color="tab:blue", linestyle="-", marker="s", markersize=4)
    axes[0].fill_between(ep_e1, e1_m - e1_s, e1_m + e1_s, color="tab:blue", alpha=0.18)

    axes[0].set_title(f"B0 vs. E1 - Validation Loss (Mean ± Std, n={n_seeds})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Sağ grafik: Validation mAP@0.5 Karşılaştırması (B0 vs. E1)
    b0_m, b0_s = agg_b0["val_map_50"]["mean"], agg_b0["val_map_50"]["std"]
    e1_m, e1_s = agg_e1["val_map_50"]["mean"], agg_e1["val_map_50"]["std"]

    axes[1].plot(ep_b0, b0_m, label="B0 (Random Init)", color="tab:red", linestyle="--", marker="o", markersize=4)
    axes[1].fill_between(ep_b0, b0_m - b0_s, b0_m + b0_s, color="tab:red", alpha=0.18)

    axes[1].plot(ep_e1, e1_m, label="E1 (COCO Pre-trained)", color="tab:blue", linestyle="-", marker="s", markersize=4)
    axes[1].fill_between(ep_e1, e1_m - e1_s, e1_m + e1_s, color="tab:blue", alpha=0.18)

    axes[1].set_title(f"B0 vs. E1 - Validation mAP@0.5 (Mean ± Std, n={n_seeds})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP@0.5")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Saved B0 vs. E1 comparison curves to: {save_path}")
    plt.show()

def visualize_model_predictions(
    weights_path: str,
    data_df: pd.DataFrame,
    model_title: str,
    save_filename: Optional[str] = None,
    device: torch.device = DEVICE,
    num_classes: int = NUM_CLASSES,
    idx_to_label: dict = ID_TO_LABEL,
    score_threshold: float = VIS_SCORE_THRESHOLD,
    save_dir: str = RESULTS_DIR,
    split_name: str = "Validation",
) -> None:
    """Kayıtlı en iyi ağırlıkları (.pth) yükleyip her kusur sınıfından 1 görselde GT ve tahmin kutularını çizer."""
    # 1. Model iskeletini kur ve kayıtlı ağırlıkları yükle (B0 ve E1 aynı mimariyi kullanır)
    model = build_b0(num_classes=num_classes)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    print(f"Loaded weights for visualization: {weights_path}")

    # 2. Her sınıftan ilk görseli seçerek 2x3 ızgara üzerinde GT ve tahminleri çiz
    classes = sorted(data_df["primary_class"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, cls in enumerate(classes):
        sample = data_df[data_df["primary_class"] == cls].iloc[0]

        with Image.open(sample["img_path"]) as img_pil:
            img = img_pil.convert("RGB").copy()

        img_tensor = F.to_tensor(img).to(device)

        with torch.no_grad():
            pred = model([img_tensor])[0]

        axes[idx].imshow(img)
        axes[idx].axis("off")

        # A) Gerçek etiket (Ground Truth) kutuları — yeşil kesikli çizgi
        gt_boxes = sample["boxes"]
        gt_labels = sample["labels"]

        for box, lbl in zip(gt_boxes, gt_labels):
            xmin, ymin, xmax, ymax = box
            rect = patches.Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin,
                linewidth=2, edgecolor="lime", facecolor="none", linestyle="--"
            )
            axes[idx].add_patch(rect)
            axes[idx].text(
                xmin, max(4, ymin - 4), f"GT: {lbl}",
                color="lime", fontsize=8, backgroundcolor="black", clip_on=True
            )

        # B) Model tahmin (Prediction) kutuları — kırmızı düz çizgi
        pred_boxes = pred["boxes"].cpu().numpy()
        pred_labels = pred["labels"].cpu().numpy()
        pred_scores = pred["scores"].cpu().numpy()

        shown_preds = 0
        for box, lbl_idx, score in zip(pred_boxes, pred_labels, pred_scores):
            if score >= score_threshold:
                shown_preds += 1
                xmin, ymin, xmax, ymax = box
                lbl_name = idx_to_label.get(int(lbl_idx), str(lbl_idx))

                rect = patches.Rectangle(
                    (xmin, ymin), xmax - xmin, ymax - ymin,
                    linewidth=2, edgecolor="red", facecolor="none"
                )
                axes[idx].add_patch(rect)
                axes[idx].text(
                    xmin, min(img.height - 8, ymax + 10), f"{lbl_name}: {score:.2f}",
                    color="white", fontsize=8, backgroundcolor="red", clip_on=True
                )

        axes[idx].set_title(
            f"{cls} ({sample['image_id']}) | GT: {len(gt_boxes)}, Pred: {shown_preds}",
            fontsize=10
        )

    # 3. Ortak lejant, başlık, kaydetme ve GPU bellek temizliği
    legend_elements = [
        Line2D([0], [0], color="lime", lw=2, linestyle="--", label="Ground Truth"),
        Line2D([0], [0], color="red", lw=2, label=f"Prediction (score >= {score_threshold})"),
    ]
    fig.legend(handles=legend_elements, loc="upper center", ncol=2, fontsize=12, frameon=True)

    plt.suptitle(f"{model_title} - {split_name} Predictions vs. Ground Truth", fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    if save_filename:
        os.makedirs(save_dir, exist_ok=True)
        preds_path = os.path.join(save_dir, save_filename)
        plt.savefig(preds_path, dpi=300)
        print(f"Prediction visualizations saved to: {preds_path}")

    plt.show()

    # Bir sonraki model için GPU belleğini temizle
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def plot_test_per_class_ap_multiseed(
    test_means: dict,
    test_stds: dict,
    n_seeds: int = len(SEEDS),
    b0_label: str = "B0 (Random Init)",
    e1_label: str = "E1 (COCO Pre-trained)",
    save_dir: str = RESULTS_DIR,
    save_filename: Optional[str] = "test_per_class_ap_multiseed.png",
) -> None:
    """Test setindeki sınıf bazlı AP@0.5 ortalamalarını ve standart sapmalarını grup çubuk grafiğinde çizer."""
    # 1. Sınıf bazlı AP@0.5 anahtarlarını ayıklayıp alfabetik sırala
    ap_keys = sorted(k for k in test_means[b0_label].keys() if k.startswith("AP@0.5 ("))
    class_names = [k.replace("AP@0.5 (", "").rstrip(")") for k in ap_keys]

    b0_means = [test_means[b0_label][k] for k in ap_keys]
    b0_stds = [test_stds[b0_label][k] for k in ap_keys]
    e1_means = [test_means[e1_label][k] for k in ap_keys]
    e1_stds = [test_stds[e1_label][k] for k in ap_keys]

    # 2. Hata çubuklu (error bar) grup çubuk grafiğini oluştur
    x = np.arange(len(class_names))
    bar_width = 0.36

    fig, ax = plt.subplots(figsize=(12, 6))

    # B0 (Random Init) çubukları — sol taraf
    bars_b0 = ax.bar(
        x - bar_width / 2,
        b0_means,
        width=bar_width,
        yerr=b0_stds,
        capsize=4,
        label=b0_label,
        color="tab:red",
        alpha=0.85,
        edgecolor="black",
        linewidth=0.8,
        error_kw={"elinewidth": 1.2, "ecolor": "black"},
    )

    # E1 (COCO Pre-trained) çubukları — sağ taraf
    bars_e1 = ax.bar(
        x + bar_width / 2,
        e1_means,
        width=bar_width,
        yerr=e1_stds,
        capsize=4,
        label=e1_label,
        color="tab:blue",
        alpha=0.85,
        edgecolor="black",
        linewidth=0.8,
        error_kw={"elinewidth": 1.2, "ecolor": "black"},
    )

    # Her çubuğun tepesine hata çubuğuyla çakışmayacak şekilde ortalama değeri yazdır
    for bars, stds in [(bars_b0, b0_stds), (bars_e1, e1_stds)]:
        for bar, std_val in zip(bars, stds):
            height = bar.get_height()
            y_pos = height + std_val + 0.015
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    # Genel mAP@0.5 ortalamalarını referans yatay kesikli çizgi olarak ekle
    b0_overall = test_means[b0_label]["mAP@0.5"]
    e1_overall = test_means[e1_label]["mAP@0.5"]
    ax.axhline(
        b0_overall,
        color="tab:red",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
        label=f"B0 Overall mAP@0.5 ({b0_overall:.3f})",
    )
    ax.axhline(
        e1_overall,
        color="tab:blue",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
        label=f"E1 Overall mAP@0.5 ({e1_overall:.3f})",
    )

    # Eksen, başlık ve ızgara düzenlemeleri
    ax.set_title(
        f"Final Test Set Per-Class AP@0.5 Comparison (Mean ± Std, n={n_seeds} seeds)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Steel Surface Defect Class", fontsize=11)
    ax.set_ylabel("AP@0.5", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=10, rotation=15)

    # Etiketlerin üstten kesilmemesi için Y ekseni tavanını 1.12'ye sabitle
    ax.set_ylim(0.0, 1.12)
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=9.5, frameon=True)

    plt.tight_layout()

    # 3. Grafiği 300 DPI çözünürlükte kaydet
    if save_filename:
        os.makedirs(save_dir, exist_ok=True)
        bar_chart_path = os.path.join(save_dir, save_filename)
        plt.savefig(bar_chart_path, dpi=300)
        print(f"Per-class AP@0.5 comparison chart saved to: {bar_chart_path}")

    plt.show()