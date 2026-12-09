import os
import json
import numpy as np
import pandas as pd
import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision
import time

from src.config import (
    DEVICE,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    SEEDS,
    NUM_EPOCHS,
    NUM_CLASSES,
    ID_TO_LABEL,
    MODEL_GROUPS,
)
from src.model import build_b0
from src.visualize import (
    plot_single_learning_curves_multiseed,
    plot_comparison_curves_multiseed,
)


def aggregate_histories(hist_list: list) -> dict:
    """Aynı modele ait çoklu seed eğitim geçmişlerinden epoch bazlı Mean ve Std hesaplar."""
    keys = ["train_loss", "val_loss", "val_map_50", "val_map"]
    agg = {}
    for k in keys:
        # (num_seeds, num_epochs) boyutunda matris oluşturup her epoch için özet çıkar
        arr = np.array([h[k] for h in hist_list], dtype=np.float64)
        agg[k] = {
            "mean": np.mean(arr, axis=0),
            "std": np.std(arr, axis=0),
        }
    return agg


def evaluate_checkpoint(
    weights_path: str,
    data_loader,
    device: torch.device = DEVICE,
    num_classes: int = NUM_CLASSES,
    idx_to_label: dict = ID_TO_LABEL,
) -> dict:
    """Kaydedilmiş .pth ağırlıklarını yükler; verilen DataLoader üzerinde mAP ve sınıf bazlı AP@0.5 hesaplar."""
    # B0 ve E1 aynı standart BatchNorm Faster R-CNN mimarisini paylaştığı için build_b0 ile kur
    model = build_b0(num_classes=num_classes)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    metric_coco = MeanAveragePrecision(iou_type="bbox")
    metric_50_per_class = MeanAveragePrecision(
        iou_type="bbox", iou_thresholds=[0.5], class_metrics=True
    )

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            outputs = model(images)

            preds_cpu = [{k: v.cpu() for k, v in out.items()} for out in outputs]
            targets_cpu = [{k: v.cpu() for k, v in t.items()} for t in targets]

            metric_coco.update(preds_cpu, targets_cpu)
            metric_50_per_class.update(preds_cpu, targets_cpu)

    coco_res = metric_coco.compute()
    class_res = metric_50_per_class.compute()

    results = {
        "mAP@0.5": coco_res["map_50"].item(),
        "mAP@0.5:0.95": coco_res["map"].item(),
    }
    for cls_id, ap_val in zip(class_res["classes"].tolist(), class_res["map_per_class"].tolist()):
        results[f"AP@0.5 ({idx_to_label[cls_id]})"] = ap_val

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


def run_multiseed_validation_analysis(
    val_loader,
    idx_to_label: dict = ID_TO_LABEL,
    model_groups: dict = MODEL_GROUPS,
    seeds=SEEDS,
    epochs_trained: int = NUM_EPOCHS,
    checkpoint_dir: str = CHECKPOINT_DIR,
    output_dir: str = RESULTS_DIR,
    device: torch.device = DEVICE,
    num_classes: int = NUM_CLASSES,
):
    """Tüm seed'lerin öğrenme eğrilerini çizer, validation mAP (Mean ± Std + Delta) tablosunu üretip kaydeder."""
    print("Using device:", device)
    os.makedirs(output_dir, exist_ok=True)

    agg_histories = {}
    val_means = {}
    val_formatted = {}

    for model_name, base_prefix in model_groups.items():
        print("\n" + "=" * 75)
        print(f"PROCESSING {model_name} ACROSS SEEDS: {list(seeds)}")
        print("=" * 75)

        seed_histories = []
        seed_val_results = []

        for seed in seeds:
            prefix = f"{base_prefix}_seed{seed}"
            hist_path = os.path.join(checkpoint_dir, f"{prefix}_history_epoch_{epochs_trained}.json")
            weights_path = os.path.join(checkpoint_dir, f"{prefix}_best.pth")

            # 1) İlgili seed'in eğitim geçmişini (JSON) yükle
            with open(hist_path, "r") as f:
                seed_histories.append(json.load(f))

            # 2) İlgili seed'in en iyi ağırlıklarını validation setinde değerlendir
            res = evaluate_checkpoint(
                weights_path=weights_path,
                data_loader=val_loader,
                device=device,
                num_classes=num_classes,
                idx_to_label=idx_to_label,
            )
            seed_val_results.append(res)
            print(
                f"  [Seed {seed}] Val mAP@0.5: {res['mAP@0.5']:.4f} | "
                f"Val mAP@0.5:0.95: {res['mAP@0.5:0.95']:.4f}"
            )

        # 3) Bu modelin çoklu seed geçmişini birleştirip Mean ± Std grafiğini çiz
        agg_hist = aggregate_histories(seed_histories)
        agg_histories[model_name] = agg_hist

        single_curve_path = os.path.join(output_dir, f"{base_prefix}_multiseed_learning_curves.png")
        plot_single_learning_curves_multiseed(agg_hist, model_name, len(seeds), single_curve_path)

        # 4) Validation metriklerinin seed'ler üzerinden Mean ± Std istatistiğini hesapla
        metric_keys = list(seed_val_results[0].keys())
        val_means[model_name] = {}
        val_formatted[model_name] = {}

        for k in metric_keys:
            vals = [r[k] for r in seed_val_results]
            m, s = float(np.mean(vals)), float(np.std(vals))
            val_means[model_name][k] = m
            val_formatted[model_name][k] = f"{m:.4f} ± {s:.4f}"

    # 5) B0 vs. E1 Üst Üste Mean ± Std Karşılaştırma Grafiği
    b0_label, e1_label = list(model_groups.keys())[:2]
    comp_curve_path = os.path.join(output_dir, "b0_vs_e1_multiseed_comparison_curves.png")
    plot_comparison_curves_multiseed(
        agg_histories[b0_label],
        agg_histories[e1_label],
        len(seeds),
        comp_curve_path,
    )

    # 6) İki Modelin Validation Skorlarını (Mean ± Std + Delta) Tablo Halinde Kaydet
    val_summary_df = pd.DataFrame(val_formatted)
    val_summary_df["Delta Mean (E1 - B0)"] = [
        f"{val_means[e1_label][k] - val_means[b0_label][k]:+.4f}"
        for k in val_summary_df.index
    ]

    val_csv_path = os.path.join(output_dir, "validation_multiseed_summary.csv")
    val_summary_df.to_csv(val_csv_path)

    print("\n" + "=" * 75)
    print(f"VALIDATION SET COMPARISON TABLE (Mean ± Std across {len(seeds)} seeds)")
    print("=" * 75)
    print(f"Validation summary saved to: {val_csv_path}")

    return val_summary_df, agg_histories, val_means

def evaluate_checkpoint_on_test(
    weights_path: str,
    test_loader,
    device: torch.device = DEVICE,
    num_classes: int = NUM_CLASSES,
    idx_to_label: dict = ID_TO_LABEL,
    warmup_batches: int = 2,
) -> dict:
    """
    Tek bir en iyi ağırlık dosyasını (*_best.pth) hiç dokunulmamış test_loader üzerinde değerlendirir:
      1) Genel mAP@0.5 ve COCO mAP@0.5:0.95
      2) 6 kusur sınıfı için ayrı ayrı AP@0.5
      3) Warm-up + CUDA senkronizasyonlu saf çıkarım hızı (Latency ms/image ve FPS)
    """
    # 1. Model iskeletini kur ve kayıtlı en iyi ağırlıkları yükle (B0 ve E1 aynı mimariyi kullanır)
    model = build_b0(num_classes=num_classes)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # 2. GPU ısınma (warm-up) geçişi — ilk batch gecikmelerini ölçümden hariç tut
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(test_loader):
            if batch_idx >= warmup_batches:
                break
            images = [img.to(device) for img in images]
            _ = model(images)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # 3. Nihai test değerlendirmesi (doğruluk + saf çıkarım hızı)
    metric_coco = MeanAveragePrecision(iou_type="bbox")
    metric_50_per_class = MeanAveragePrecision(
        iou_type="bbox",
        iou_thresholds=[0.5],
        class_metrics=True,
    )

    total_inference_time = 0.0
    total_images = 0

    with torch.no_grad():
        for images, targets in test_loader:
            # Görselleri cihaza taşıma süresini saf model çıkarım süresinden ayrı tut
            images = [img.to(device) for img in images]

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_start = time.perf_counter()

            outputs = model(images)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_end = time.perf_counter()

            total_inference_time += t_end - t_start
            total_images += len(images)

            # CPU metrik güncellemesi kronometre dışındadır
            preds_cpu = [{k: v.cpu() for k, v in out.items()} for out in outputs]
            targets_cpu = [{k: v.cpu() for k, v in t.items()} for t in targets]

            metric_coco.update(preds_cpu, targets_cpu)
            metric_50_per_class.update(preds_cpu, targets_cpu)

    # 4. Metrikleri ve hız istatistiklerini derle
    coco_res = metric_coco.compute()
    class_res = metric_50_per_class.compute()

    avg_latency_ms = (total_inference_time / total_images) * 1000.0
    throughput_fps = total_images / total_inference_time

    results = {
        "mAP@0.5": coco_res["map_50"].item(),
        "mAP@0.5:0.95": coco_res["map"].item(),
    }

    for cls_id, ap_val in zip(class_res["classes"].tolist(), class_res["map_per_class"].tolist()):
        results[f"AP@0.5 ({idx_to_label[cls_id]})"] = ap_val

    results["Latency (ms/image)"] = avg_latency_ms
    results["Throughput (FPS)"] = throughput_fps

    # 5. Bir sonraki seed için GPU belleğini (VRAM) temizle
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return results

def run_multiseed_test_evaluation(
    test_loader,
    idx_to_label: dict = ID_TO_LABEL,
    model_groups: dict = MODEL_GROUPS,
    seeds=SEEDS,
    checkpoint_dir: str = CHECKPOINT_DIR,
    output_dir: str = RESULTS_DIR,
    device: torch.device = DEVICE,
    num_classes: int = NUM_CLASSES,
    warmup_batches: int = 2,
):
    """Tüm modellerin ve seed'lerin en iyi ağırlıklarını test setinde ölçer; JSON ve özet CSV kaydeder."""
    os.makedirs(output_dir, exist_ok=True)

    raw_test_results = {}  # Her model ve seed için ham skorlar (JSON kaydı için)
    test_means = {}        # Bar grafiği ve Delta hesabı için sayısal ortalamalar
    test_stds = {}         # Hata çubukları (error bars) için sayısal standart sapmalar
    test_formatted = {}    # Nihai tablo için "Mean ± Std" formatlı metinler

    for model_name, base_prefix in model_groups.items():
        print("\n" + "=" * 80)
        print(f"FINAL TEST EVALUATION: {model_name} | Seeds: {list(seeds)}")
        print("=" * 80)

        raw_test_results[model_name] = {}
        seed_results_list = []

        for seed in seeds:
            weights_path = os.path.join(checkpoint_dir, f"{base_prefix}_seed{seed}_best.pth")

            if not os.path.exists(weights_path):
                raise FileNotFoundError(
                    f"Checkpoint not found: {weights_path}. Make sure all {len(seeds)} seeds finished training."
                )

            # Tekil en iyi ağırlık dosyasını hiç dokunulmamış test_loader üzerinde ölç
            res = evaluate_checkpoint_on_test(
                weights_path=weights_path,
                test_loader=test_loader,
                device=device,
                num_classes=num_classes,
                idx_to_label=idx_to_label,
                warmup_batches=warmup_batches,
            )

            raw_test_results[model_name][f"seed_{seed}"] = res
            seed_results_list.append(res)

            print(
                f"  [Seed {seed:4d}] Test mAP@0.5: {res['mAP@0.5']:.4f} | "
                f"mAP@0.5:0.95: {res['mAP@0.5:0.95']:.4f} | "
                f"Latency: {res['Latency (ms/image)']:.2f} ms/img ({res['Throughput (FPS)']:.2f} FPS)"
            )

        # Seed'ler üzerinden her metrik için Ortalama (Mean) ve Standart Sapma (Std) hesapla
        metric_keys = list(seed_results_list[0].keys())
        test_means[model_name] = {}
        test_stds[model_name] = {}
        test_formatted[model_name] = {}

        for k in metric_keys:
            vals = [r[k] for r in seed_results_list]
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals))

            test_means[model_name][k] = mean_val
            test_stds[model_name][k] = std_val

            # Hız metriklerini 2 ondalık, mAP/AP metriklerini 4 ondalık basamakla formatla
            if "Latency" in k or "Throughput" in k:
                test_formatted[model_name][k] = f"{mean_val:.2f} ± {std_val:.2f}"
            else:
                test_formatted[model_name][k] = f"{mean_val:.4f} ± {std_val:.4f}"

    # Nihai karşılaştırma tablosu ve Delta (E1 - B0) sütunu
    final_test_summary_df = pd.DataFrame(test_formatted)
    b0_label, e1_label = list(model_groups.keys())[:2]

    delta_col = []
    for k in final_test_summary_df.index:
        diff = test_means[e1_label][k] - test_means[b0_label][k]
        if "Latency" in k or "Throughput" in k:
            delta_col.append(f"{diff:+.2f}")
        else:
            delta_col.append(f"{diff:+.4f}")

    final_test_summary_df["Delta Mean (E1 - B0)"] = delta_col

    # 1) Ham seed sonuçlarını JSON olarak kaydet
    raw_json_path = os.path.join(output_dir, "final_test_raw_per_seed.json")
    with open(raw_json_path, "w") as f:
        json.dump(raw_test_results, f, indent=4)

    # 2) Nihai Mean ± Std tablosunu CSV olarak kaydet
    summary_csv_path = os.path.join(output_dir, "final_test_multiseed_summary.csv")
    final_test_summary_df.to_csv(summary_csv_path)

    n_test_images = len(test_loader.dataset)
    print("\n" + "=" * 80)
    print(f"FINAL TEST SET COMPARISON TABLE (Mean ± Std across {len(seeds)} seeds, n={n_test_images} images)")
    print("=" * 80)
    print(f"\nRaw per-seed test metrics saved to : {raw_json_path}")
    print(f"Final summary table saved to       : {summary_csv_path}")

    return final_test_summary_df, raw_test_results, test_means, test_stds