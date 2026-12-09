import os
import time
import json
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from src.config import PROTOCOL_VERSION
from src.config import (
    SEEDS,
    NUM_EPOCHS,
    LR_MILESTONES,
    LEARNING_RATE,
    MOMENTUM,
    WEIGHT_DECAY,
    LR_GAMMA,
    CHECKPOINT_DIR,
    LOG_DIR,
    DEVICE,
    NUM_CLASSES,
    BATCH_SIZE,
    NUM_WORKERS,
)
from src.dataset import set_seed, make_train_loader
from src.model import build_b0, build_e1


def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs,
    save_path,
    resume_path,
    device,
    model_name="Model",
    lr=0.005,
    momentum=0.9,
    weight_decay=0.0005,
    milestones=(10, 13),
    gamma=0.1,
    history_path=None,
    tb_log_dir=None,
):
    """AMP, BatchNorm-güvenli validation loss, birincil mAP seçimi ve resume desteğiyle modeli eğitir."""
    for path in [save_path, resume_path, history_path]:
        if path and os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)

    writer = SummaryWriter(log_dir=tb_log_dir) if tb_log_dir else None
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=list(milestones), gamma=gamma
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "val_loss": [], "val_map_50": [], "val_map": []}
    best_map = -1.0
    start_epoch = 0

    # Önceden kaydedilmiş resume checkpoint'i varsa kaldığı epoch'tan devam et
    if resume_path and os.path.exists(resume_path):
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        history = checkpoint["history"]
        best_map = checkpoint["best_map"]
        start_epoch = checkpoint["epoch"]
        print(f"RESUMING {model_name} FROM EPOCH {start_epoch}")

    print(f"STARTING: {model_name} | epochs={num_epochs} | AMP={use_amp}")
    for epoch in range(start_epoch, num_epochs):
        start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        # Eğitim adımı
        model.train()
        running_train_loss = 0.0
        for images, targets in train_loader:
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(images, targets)
                losses = sum(loss_dict.values())
            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            running_train_loss += losses.item()
        avg_train_loss = running_train_loss / len(train_loader)

        # Validation loss için modeli train modunda tut ama tüm BatchNorm katmanlarını eval moduna al
        model.train()
        bn_modules = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        bn_states = [m.training for m in bn_modules]
        for module in bn_modules:
            module.eval()
        running_val_loss = 0.0
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            for images, targets in val_loader:
                images = [img.to(device, non_blocking=True) for img in images]
                targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
                loss_dict = model(images, targets)
                running_val_loss += sum(loss_dict.values()).item()
        for module, state in zip(bn_modules, bn_states):
            module.train(state)
        avg_val_loss = running_val_loss / len(val_loader)

        # Validation mAP hesabı
        model.eval()
        metric = MeanAveragePrecision(iou_type="bbox")
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            for images, targets in val_loader:
                images = [img.to(device, non_blocking=True) for img in images]
                outputs = model(images)
                metric.update(
                    [{k: v.cpu() for k, v in out.items()} for out in outputs],
                    [{k: v.cpu() for k, v in t.items()} for t in targets],
                )
        result = metric.compute()
        val_map50 = result["map_50"].item()
        val_map = result["map"].item()

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_map_50"].append(val_map50)
        history["val_map"].append(val_map)

        if writer:
            writer.add_scalar("Loss/Train", avg_train_loss, epoch + 1)
            writer.add_scalar("Loss/Validation", avg_val_loss, epoch + 1)
            writer.add_scalar("mAP/Val_mAP_50", val_map50, epoch + 1)
            writer.add_scalar("mAP/Val_mAP_COCO", val_map, epoch + 1)
            writer.add_scalar("Hyperparams/Learning_Rate", current_lr, epoch + 1)

        # En iyi COCO mAP@[0.5:0.95] skorunda ağırlıkları kaydet
        saved = ""
        if val_map > best_map:
            best_map = val_map
            torch.save(model.state_dict(), save_path)
            saved = " [BEST COCO mAP SAVED]"

        scheduler.step()
        if history_path:
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)
        torch.save(
            {
                "protocol_version": PROTOCOL_VERSION,
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_map": best_map,
                "history": history,
            },
            resume_path,
        )

        print(
            f"[{model_name}] {epoch + 1:02d}/{num_epochs:02d} ({time.time() - start:.1f}s) | "
            f"LR {current_lr:.5f} | Train {avg_train_loss:.4f} | Val {avg_val_loss:.4f} | "
            f"mAP@0.5 {val_map50:.4f} | mAP@[.5:.95] {val_map:.4f}{saved}"
        )

    if writer:
        writer.flush()
        writer.close()
    return history, best_map, optimizer, scheduler

def run_condition(
    prefix_base: str,
    display_base: str,
    builder,
    train_dataset,
    val_loader,
    seeds=SEEDS,
    num_epochs: int = NUM_EPOCHS,
    milestones=LR_MILESTONES,
    save_dir: str = CHECKPOINT_DIR,
    tb_log_dir: str = LOG_DIR,
    device: torch.device = DEVICE,
    num_classes: int = NUM_CLASSES,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> None:
    """Verilen model koşulunu (B0 veya E1) tüm seed'ler için sırayla eğitir ve kaydeder."""
    for seed in seeds:
        prefix = f"{prefix_base}_seed{seed}"
        best_path = os.path.join(save_dir, f"{prefix}_best.pth")
        resume_path = os.path.join(save_dir, f"{prefix}_last.pth")
        history_path = os.path.join(save_dir, f"{prefix}_history_epoch_{num_epochs}.json")
        tb_dir = os.path.join(tb_log_dir, f"{display_base}_seed{seed}")

        # Her seed için RNG durumunu sıfırla ve izole eğitim DataLoader'ı oluştur
        set_seed(seed)
        run_train_loader = make_train_loader(
            train_dataset=train_dataset,
            run_seed=seed,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        model = builder(num_classes=num_classes, head_seed=seed)

        history, best_map, optimizer, scheduler = train_model(
            model=model,
            train_loader=run_train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            lr=LEARNING_RATE,
            momentum=MOMENTUM,
            weight_decay=WEIGHT_DECAY,
            milestones=milestones,
            gamma=LR_GAMMA,
            save_path=best_path,
            resume_path=resume_path,
            history_path=history_path,
            tb_log_dir=tb_dir,
            device=device,
            model_name=f"{display_base}_seed{seed}",
        )

        assert len(history["train_loss"]) == num_epochs
        print(f"COMPLETED {prefix}: best validation mAP@[.5:.95] = {best_map:.4f}")

        # Bir sonraki seed'e geçmeden önce GPU belleğini temizle
        del model, optimizer, scheduler, run_train_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_all_experiments(train_dataset, val_loader) -> None:
    """B0 (RandomInit) ve E1 (COCO Pretrained) koşulları için 6 deneyin tamamını çalıştırır."""
    run_condition("b0_baseline", "B0_RandomInit", build_b0, train_dataset, val_loader)
    run_condition("e1_coco_pretrained", "E1_COCO_Pretrained", build_e1, train_dataset, val_loader)
    print("ALL 6 CORRECTED RUNS COMPLETED")