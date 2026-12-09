import torch
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from src.config import (
    NUM_CLASSES,
    TRAINABLE_BACKBONE_LAYERS,
    MIN_SIZE,
    MAX_SIZE,
)


def make_seeded_predictor(in_features: int, num_classes: int, head_seed: int) -> FastRCNNPredictor:
    """Sınıflandırma ve kutu başlığını dış RNG durumunu bozmadan deterministik başlatır."""
    # fork_rng sayesinde başlık başlatımı dışarıdaki deney rastgelelik sırasını etkilemez
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(head_seed) + 10_000)
        return FastRCNNPredictor(in_features, num_classes)


def build_b0(num_classes: int = NUM_CLASSES, head_seed: int = 42):
    """E1 transfer hedefiyle aynı standart BatchNorm iskeletine sahip B0 (rastgele başlatılmış) modeli kurar."""
    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=91,
        trainable_backbone_layers=TRAINABLE_BACKBONE_LAYERS,
        min_size=MIN_SIZE,
        max_size=MAX_SIZE,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = make_seeded_predictor(in_features, num_classes, head_seed)
    return model


def build_e1(num_classes: int = NUM_CLASSES, head_seed: int = 42):
    """COCO ön eğitimli ağırlıkları B0 ile birebir aynı standart BatchNorm mimarisine aktarır."""
    # Kaynak model COCO ağırlıklarını taşır (torchvision içeride FrozenBatchNorm kullanabilir)
    source = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        trainable_backbone_layers=TRAINABLE_BACKBONE_LAYERS,
        min_size=MIN_SIZE,
        max_size=MAX_SIZE,
    )
    # Hedef model B0 ile birebir aynıdır: standart eğitilebilir BatchNorm ve aynı tensör şekilleri
    target = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=91,
        trainable_backbone_layers=TRAINABLE_BACKBONE_LAYERS,
        min_size=MIN_SIZE,
        max_size=MAX_SIZE,
    )

    # COCO parametrelerini hedef iskelete aktar ve yalnızca BatchNorm sayaç anahtarlarının eksik olduğunu doğrula
    incompatible = target.load_state_dict(source.state_dict(), strict=False)
    unexpected = list(incompatible.unexpected_keys)
    disallowed_missing = [
        k for k in incompatible.missing_keys if not k.endswith("num_batches_tracked")
    ]
    assert not unexpected, f"Unexpected COCO transfer keys: {unexpected}"
    assert not disallowed_missing, f"Missing non-BN keys: {disallowed_missing}"

    # 91 sınıflı COCO başlığını deterministik 7 sınıflı NEU-DET başlığıyla değiştir
    in_features = target.roi_heads.box_predictor.cls_score.in_features
    target.roi_heads.box_predictor = make_seeded_predictor(in_features, num_classes, head_seed)
    del source
    return target