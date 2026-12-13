import os
import torch

# ==============================================================================
# ORTAM TESPİTİ (COLAB vs. LOKAL)
# ==============================================================================
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# DOSYA YOLLARI
# ==============================================================================
if IN_COLAB:
    DRIVE_ROOT = "/content/drive/MyDrive"
    ZIP_PATH = os.path.join(DRIVE_ROOT, "NEU-DET.zip")
    EXTRACT_DIR = "/content/neu_det"
    BASE_DIR = os.path.join(EXTRACT_DIR, "NEU-DET")
    # Drive'daki mevcut protocol-v2 klasör adlarınla birebir aynı tut
    CHECKPOINT_DIR = os.path.join(DRIVE_ROOT, "NEU_DET_Checkpoints_protocol_v2")
    LOG_DIR = os.path.join(DRIVE_ROOT, "NEU_DET_Logs_protocol_v2")
    RESULTS_DIR = os.path.join(DRIVE_ROOT, "NEU_DET_Results_protocol_v2")
else:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ZIP_PATH = os.path.join(PROJECT_ROOT, "data", "NEU-DET.zip")
    EXTRACT_DIR = os.path.join(PROJECT_ROOT, "data")
    BASE_DIR = os.path.join(EXTRACT_DIR, "NEU-DET")
    CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
    LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
    RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# İsteğe bağlı: Lokal ortamda Drive'dan doğrudan indirmek için herkese açık dosya ID'si
DRIVE_ZIP_FILE_ID = "13kGO99hQTQLA7b0ol9mvG7hlWidlRbTt"  # Örn: "1AbCdEfGhIjKlMnOpQrStUvWxYz"

# ==============================================================================
# TEKRARLANABİLİRLİK VE VERİ BÖLÜNME AYARLARI
# ==============================================================================
SPLIT_SEED = 42
SEEDS = [42, 123, 2026]
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # Train / Val / Test

# ==============================================================================
# SINIF TANIMLARI (0 = ARKA PLAN, 1-6 = ÇELİK KUSUR SINIFLARI)
# ==============================================================================
CLASS_LIST = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
NUM_CLASSES = len(CLASS_LIST) + 1  # 7 sınıf (arka plan dahil)

LABEL_TO_ID = {name: idx + 1 for idx, name in enumerate(CLASS_LIST)}
ID_TO_LABEL = {idx + 1: name for idx, name in enumerate(CLASS_LIST)}
ID_TO_LABEL[0] = "background"

# ==============================================================================
# MODEL VE EĞİTİM HİPERPARAMETRELERİ (PROTOCOL-V2)
# ==============================================================================
MIN_SIZE = 400
MAX_SIZE = 600
TRAINABLE_BACKBONE_LAYERS = 5

BATCH_SIZE = 4
NUM_WORKERS = 2
NUM_EPOCHS = 15

LEARNING_RATE = 0.005
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
LR_MILESTONES = (10, 13)
LR_GAMMA = 0.1
GRAD_CLIP_MAX_NORM = 10.0

# Görselleştirme için güven eşiği (mAP hesabında kullanılmaz)
VIS_SCORE_THRESHOLD = 0.50

# ==============================================================================
# DUPLICATE DENETİMİ VE MANIFEST AYARLARI
# ==============================================================================
MAE_THRESHOLD = 2.0  # 32x32 gri tonlamalı görsellerde yakın kopya eşiği (0-255 ölçeği)
MANIFEST_FILENAME = "split_manifest.csv"

# Kopya denetiminde tespit edilen ve yalnızca validation setinden çıkarılacak görseller
EXCLUDED_VAL_IMAGE_IDS = ("patches_105",)

# Colab (Linux) ortamında 2 worker hızlıdır; Windows + Jupyter'da kilitlenmeyi önlemek için 0 kullanılır
NUM_WORKERS = 2 if IN_COLAB else 0

# ==============================================================================
# PROTOKOL SÜRÜMÜ VE KLASÖR HAZIRLIĞI
# ==============================================================================
PROTOCOL_VERSION = "v2_primary_map_bn_safe"


def ensure_artifact_dirs(verbose: bool = True) -> None:
    """Checkpoint, log ve sonuç klasörlerini oluşturur (Colab'de drive.mount sonrası çağrılmalıdır)."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if verbose:
        print(f"Protocol : {PROTOCOL_VERSION}")
        print(f"Artifacts: {CHECKPOINT_DIR}")
        print(f"TB Logs  : {LOG_DIR}")

# ==============================================================================
# DENEY MODEL GRUPLARI (EKRAN ADI -> CHECKPOINT DOSYA ÖN EKİ)
# ==============================================================================
MODEL_GROUPS = {
    "B0 (Random Init)": "b0_baseline",
    "E1 (COCO Pre-trained)": "e1_coco_pretrained",
}