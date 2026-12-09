import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)


class Config:
    """Flask uygulaması, veritabanı, Cloudinary ve ONNX modeli ayarları."""

    SECRET_KEY = os.getenv("SECRET_KEY", "dev-only-change-me-in-production")
    DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
    CLOUDINARY_URL = os.getenv("CLOUDINARY_URL", "").strip()
    MODEL_URL = os.getenv("MODEL_URL", "").strip()

    _raw_model_path = os.getenv("MODEL_PATH", "models/e1_neu_det_full_int8.onnx").strip()
    MODEL_PATH = (
        Path(_raw_model_path)
        if Path(_raw_model_path).is_absolute()
        else (BASE_DIR / _raw_model_path)
    )

    # Yükleme ve bellek koruma limitleri
    MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB maksimum dosya boyutu
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}
    MAX_IMAGE_SIDE = 640  # Yüksek çözünürlüklü görsellerde RAM sıçramasını önler
    DEFAULT_SCORE_THRESHOLD = 0.50

    # NEU-DET sınıf eşleştirmesi (0 = background)
    CLASS_NAMES = {
        1: "crazing",
        2: "inclusion",
        3: "patches",
        4: "pitted_surface",
        5: "rolled-in_scale",
        6: "scratches",
    }

    # Görsel çiziminde her kusur sınıfı için yüksek kontrastlı renkler
    CLASS_COLORS = {
        "crazing": "#E63946",
        "inclusion": "#F77F00",
        "patches": "#2A9D8F",
        "pitted_surface": "#3A86FF",
        "rolled-in_scale": "#8338EC",
        "scratches": "#D90429",
    }