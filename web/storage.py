import io
import uuid

import cloudinary
import cloudinary.uploader

from config import Config


_cloudinary_configured = False


def _ensure_cloudinary() -> None:
    """Cloudinary SDK yapılandırmasını bir kez başlatır."""
    global _cloudinary_configured
    if _cloudinary_configured:
        return

    if not Config.CLOUDINARY_URL:
        raise RuntimeError("CLOUDINARY_URL environment variable is not set.")

    cloudinary.config(cloudinary_url=Config.CLOUDINARY_URL, secure=True)
    _cloudinary_configured = True


def upload_png_bytes(
    image_bytes: bytes,
    user_id: int,
    kind: str,
) -> tuple[str, str]:
    """PNG baytlarını Cloudinary'ye yükler ve (secure_url, public_id) döndürür."""
    _ensure_cloudinary()

    folder = f"neu_det/user_{user_id}/{kind}"
    unique_name = f"{kind}_{uuid.uuid4().hex[:12]}"

    result = cloudinary.uploader.upload(
        io.BytesIO(image_bytes),
        folder=folder,
        public_id=unique_name,
        resource_type="image",
        format="png",
        overwrite=False,
    )
    return result["secure_url"], result["public_id"]


def delete_image(public_id: str | None) -> None:
    """Cloudinary'den verilen public_id'ye ait görseli güvenli biçimde siler."""
    if not public_id:
        return

    _ensure_cloudinary()
    try:
        cloudinary.uploader.destroy(public_id, resource_type="image", invalidate=True)
    except Exception:
        # Silme hatası kullanıcı akışını kesmemelidir
        pass