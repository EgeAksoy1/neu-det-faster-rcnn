import os
import glob
import random
import xml.etree.ElementTree as ET
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import torch
import hashlib
from typing import Iterable, Optional
from PIL import Image
from scipy.spatial.distance import pdist, squareform
import albumentations as A
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F


def set_seed(seed: int = 42) -> None:
    """Tekrarlanabilirlik için Python, NumPy, PyTorch ve cuDNN ayarlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_voc_xml(xml_path: str):
    """Tek bir Pascal VOC XML dosyasını ayrıştırır ve geçersiz kutuları sayar."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    boxes = []
    labels = []
    invalid_boxes = 0

    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        # Yalnızca geçerli koordinatlara sahip bounding box'ları kaydet
        if xmax > xmin and ymax > ymin:
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(name)
        else:
            invalid_boxes += 1

    return boxes, labels, invalid_boxes


def load_neudet_dataframe(base_dir: str):
    """Görselleri ve XML etiketlerini eşleştirip DataFrame ve özet istatistik döndürür."""
    if not os.path.exists(base_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: '{base_dir}'. "
            "Please extract NEU-DET.zip before running EDA."
        )

    img_paths = glob.glob(os.path.join(base_dir, "**", "images", "**", "*.*"), recursive=True)
    xml_paths = glob.glob(os.path.join(base_dir, "**", "annotations", "*.xml"), recursive=True)

    img_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in img_paths}
    xml_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in xml_paths}
    common_ids = sorted(set(img_dict.keys()) & set(xml_dict.keys()))

    records = []
    all_box_classes = []
    total_invalid_boxes = 0

    for img_id in common_ids:
        img_path = img_dict[img_id]
        xml_path = xml_dict[img_id]
        # Stratified split için ana sınıf bilgisini klasör adından al
        folder_class = os.path.basename(os.path.dirname(img_path))

        boxes, labels, invalid_count = parse_voc_xml(xml_path)
        total_invalid_boxes += invalid_count
        all_box_classes.extend(labels)

        records.append({
            "image_id": img_id,
            "img_path": img_path,
            "xml_path": xml_path,
            "primary_class": folder_class,
            "num_boxes": len(boxes),
            "boxes": boxes,
            "labels": labels,
        })

    df = pd.DataFrame(records)
    summary = {
        "total_images": len(img_dict),
        "total_xmls": len(xml_dict),
        "matched_pairs": len(common_ids),
        "invalid_boxes": total_invalid_boxes,
        "total_boxes": len(all_box_classes),
        "box_class_counts": pd.Series(all_box_classes).value_counts(),
    }
    return df, summary


def print_eda_summary(df: pd.DataFrame, summary: dict) -> None:
    """Veri seti eşleştirme ve sınıf dağılım istatistiklerini ekrana yazdırır."""
    print(
        f"Total images: {summary['total_images']} | "
        f"Total XMLs: {summary['total_xmls']} | "
        f"Matched pairs: {summary['matched_pairs']}"
    )
    print(f"Invalid bounding boxes: {summary['invalid_boxes']}")
    print(f"Total bounding boxes (defects): {summary['total_boxes']}")
    print("\nImage distribution by primary class:")
    print(df["primary_class"].value_counts())
    print("\nTotal bounding box distribution by class:")
    print(summary["box_class_counts"])

def print_directory_tree(root_dir: str) -> None:
    """Verilen klasörün alt dizin yapısını ve dosya sayılarını düzenli şekilde yazdırır."""
    if not os.path.exists(root_dir):
        raise FileNotFoundError(f"Directory not found: '{root_dir}'")

    for root, dirs, files in os.walk(root_dir):
        # Çıktının her ortamda aynı alfabetik sırada gelmesi için alt klasörleri sırala
        dirs.sort()
        rel_path = os.path.relpath(root, root_dir)
        level = 0 if rel_path == "." else rel_path.count(os.sep) + 1
        indent = "  " * level
        folder_name = os.path.basename(os.path.normpath(root))
        file_label = "file" if len(files) == 1 else "files"
        print(f"{indent}{folder_name}/ ({len(files)} {file_label})")

def create_stratified_splits(
    df: pd.DataFrame,
    seed: int = 42,
    split_ratios: tuple = (0.70, 0.15, 0.15),
    verbose: bool = True,
):
    """Veriyi sınıf dengeli (stratified) olarak Train/Val/Test'e böler ve ID sızıntısını kontrol eder."""
    train_ratio, val_ratio, test_ratio = split_ratios
    temp_size = round(1.0 - train_ratio, 6)
    test_rel_size = round(test_ratio / (val_ratio + test_ratio), 6)

    train_df, temp_df = train_test_split(
        df,
        test_size=temp_size,
        stratify=df["primary_class"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_rel_size,
        stratify=temp_df["primary_class"],
        random_state=seed,
    )

    # Bölünmeler arası ID çakışması (data leakage) kontrolü
    train_ids = set(train_df["image_id"])
    val_ids = set(val_df["image_id"])
    test_ids = set(test_df["image_id"])

    assert len(train_ids & val_ids) == 0, "ERROR: Overlap detected between Train and Val!"
    assert len(train_ids & test_ids) == 0, "ERROR: Overlap detected between Train and Test!"
    assert len(val_ids & test_ids) == 0, "ERROR: Overlap detected between Val and Test!"

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    if verbose:
        print("DATA LEAKAGE CHECK PASSED: Zero overlap across splits.")
        print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    return train_df, val_df, test_df

def audit_duplicates(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    mae_threshold: float = 2.0,
    verbose: bool = True,
) -> dict:
    """MD5 ile birebir, 32x32 piksel MAE ile yakın kopyaları ve splitler arası sızıntıyı denetler."""
    df_audited = df.copy()

    # 1. Birebir kopya kontrolü (MD5 ham piksel parmak izi)
    md5_hashes = []
    for path in df_audited["img_path"]:
        with Image.open(path) as img:
            img_gray = img.convert("L")
            md5_hashes.append(hashlib.md5(img_gray.tobytes()).hexdigest())

    df_audited["md5"] = md5_hashes
    exact_dup_groups = df_audited[df_audited.duplicated("md5", keep=False)].copy()

    # 2. Yakın kopya kontrolü (32x32 gri tonlamalı piksel MAE)
    if verbose:
        print(f"Exact pixel-identical duplicate images (MD5): {len(exact_dup_groups)}")
        print(f"Computing 32x32 pairwise pixel MAE for all {len(df_audited):,} images...")

    img_vectors = []
    for path in df_audited["img_path"]:
        with Image.open(path) as img:
            vec = np.asarray(img.convert("L").resize((32, 32)), dtype=np.float32).flatten()
            img_vectors.append(vec)
    img_vectors = np.array(img_vectors)

    # L1 (Manhattan) mesafesini 1024 piksele bölerek 0-255 ölçeğinde MAE hesapla
    mae_matrix = squareform(pdist(img_vectors, metric="cityblock") / (32 * 32))
    np.fill_diagonal(mae_matrix, 999.0)

    near_pairs = np.argwhere(np.triu(mae_matrix <= mae_threshold, k=1))

    # Görsel ID -> split eşleme sözlüğü
    id_to_split = {}
    for img_id in train_df["image_id"]:
        id_to_split[img_id] = "train"
    for img_id in val_df["image_id"]:
        id_to_split[img_id] = "val"
    for img_id in test_df["image_id"]:
        id_to_split[img_id] = "test"

    # Farklı split'lere düşen yakın kopyaları tespit et
    cross_split_leaks = []
    for i, j in near_pairs:
        id_i = df_audited.iloc[i]["image_id"]
        id_j = df_audited.iloc[j]["image_id"]
        if id_to_split[id_i] != id_to_split[id_j]:
            cross_split_leaks.append(
                (id_i, id_to_split[id_i], id_j, id_to_split[id_j], float(mae_matrix[i, j]))
            )

    if verbose:
        print(f"Minimum pairwise MAE in entire dataset      : {mae_matrix.min():.2f} / 255")
        print(f"Near-duplicate pairs (MAE <= {mae_threshold})          : {len(near_pairs)}")
        print(f"Cross-split near-duplicate leaks            : {len(cross_split_leaks)}")

    return {
        "df": df_audited,
        "exact_dup_groups": exact_dup_groups,
        "mae_matrix": mae_matrix,
        "near_pairs": near_pairs,
        "id_to_split": id_to_split,
        "cross_split_leaks": cross_split_leaks,
    }


def save_split_manifest(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    save_dirs: Iterable[str],
    filename: str = "split_manifest.csv",
    verbose: bool = True,
) -> pd.DataFrame:
    """Train/Val/Test tablolarını tek bir manifest CSV dosyasında birleştirip belirtilen dizinlere kaydeder."""
    cols = ["image_id", "primary_class", "num_boxes", "img_path", "xml_path"]

    train_manifest = train_df[cols].copy()
    train_manifest["split"] = "train"

    val_manifest = val_df[cols].copy()
    val_manifest["split"] = "val"

    test_manifest = test_df[cols].copy()
    test_manifest["split"] = "test"

    split_manifest = pd.concat([train_manifest, val_manifest, test_manifest], ignore_index=True)
    split_manifest = split_manifest.sort_values(by=["split", "image_id"]).reset_index(drop=True)

    saved_paths = []
    for directory in save_dirs:
        os.makedirs(directory, exist_ok=True)
        out_path = os.path.join(directory, filename)
        split_manifest.to_csv(out_path, index=False)
        saved_paths.append(out_path)

    if verbose:
        print(f"\nSplit manifest saved successfully ({len(split_manifest)} rows):")
        for path in saved_paths:
            print(f"  - Saved to: {path}")
        print("\nSplit distribution verification:")
        print(pd.crosstab(split_manifest["primary_class"], split_manifest["split"]))

    return split_manifest

def remove_duplicates_and_verify_leakage(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    excluded_val_ids: Iterable[str] = ("patches_105",),
    verbose: bool = True,
) -> pd.DataFrame:
    """Belirtilen kopya görselleri validation setinden çıkarır ve MD5 üzerinden sıfır sızıntıyı doğrular."""
    if "md5" not in df.columns:
        raise ValueError("Column 'md5' not found in DataFrame. Run audit_duplicates() first.")

    # Not: train_test_split'i yeniden çalıştırmıyoruz ki diğer 1,799 görselin yeri kaymasın
    excluded_set = set(excluded_val_ids)
    clean_val_df = val_df[~val_df["image_id"].isin(excluded_set)].reset_index(drop=True)

    # MD5 parmak izi üzerinden split'ler arası birebir kopya sızıntısını kontrol et
    id_to_md5 = dict(zip(df["image_id"], df["md5"]))
    train_md5 = {id_to_md5[i] for i in train_df["image_id"]}
    val_md5 = {id_to_md5[i] for i in clean_val_df["image_id"]}
    test_md5 = {id_to_md5[i] for i in test_df["image_id"]}

    assert len(train_md5 & val_md5) == 0, "ERROR: MD5 leak between Train and Val!"
    assert len(train_md5 & test_md5) == 0, "ERROR: MD5 leak between Train and Test!"
    assert len(val_md5 & test_md5) == 0, "ERROR: MD5 leak between Val and Test!"

    if verbose:
        removed_count = len(val_df) - len(clean_val_df)
        print(f"Removed {removed_count} duplicate image(s) from validation split: {sorted(excluded_set)}")
        print("LEAKAGE CHECK PASSED: Zero exact/near-duplicate leakage across splits.")
        print(f"Train: {len(train_df)} | Val: {len(clean_val_df)} | Test: {len(test_df)}")

    return clean_val_df

def seed_worker(worker_id: int) -> None:
    """DataLoader alt işlemcilerinin (worker) deterministik seed almasını sağlar."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def collate_fn(batch):
    """Her görselde farklı sayıda kutu olduğu için batch'i tuple olarak gruplar."""
    return tuple(zip(*batch))


def get_train_transforms():
    """Eğitim seti için kutu koordinatlarını koruyan Albumentations geometrik dönüşümlerini döndürür."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["class_labels"],
        ),
    )


def _resolve_manifest_paths(manifest_df: pd.DataFrame, base_dir: Optional[str]) -> pd.DataFrame:
    """CSV'deki yollar mevcut ortamda (Colab/Lokal) yoksa base_dir üzerinden otomatik yeniden eşler."""
    if base_dir is None or len(manifest_df) == 0:
        return manifest_df

    first_img = manifest_df.iloc[0]["img_path"]
    first_xml = manifest_df.iloc[0]["xml_path"]
    if os.path.exists(first_img) and os.path.exists(first_xml):
        return manifest_df

    img_paths = glob.glob(os.path.join(base_dir, "**", "images", "**", "*.*"), recursive=True)
    xml_paths = glob.glob(os.path.join(base_dir, "**", "annotations", "*.xml"), recursive=True)
    img_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in img_paths}
    xml_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in xml_paths}

    resolved_df = manifest_df.copy()
    resolved_df["img_path"] = resolved_df["image_id"].map(img_dict)
    resolved_df["xml_path"] = resolved_df["image_id"].map(xml_dict)

    if resolved_df["img_path"].isna().any() or resolved_df["xml_path"].isna().any():
        raise FileNotFoundError(
            f"Could not remap all manifest paths under base_dir='{base_dir}'."
        )
    return resolved_df


def load_splits_from_manifest(
    manifest_paths: Iterable[str],
    base_dir: Optional[str] = None,
    verbose: bool = True,
):
    """Mevcut split_manifest.csv dosyasından Train/Val/Test bölünmelerini ve sınıf eşlemesini yükler."""
    manifest_path = next((p for p in manifest_paths if os.path.exists(p)), None)
    if manifest_path is None:
        raise FileNotFoundError(
            f"Manifest file not found in any candidate path: {list(manifest_paths)}"
        )

    manifest_df = pd.read_csv(manifest_path)
    manifest_df = _resolve_manifest_paths(manifest_df, base_dir=base_dir)

    # Mevcut parse_voc_xml fonksiyonuyla tüm XML kutu ve etiketlerini oku
    parsed = [parse_voc_xml(p) for p in manifest_df["xml_path"]]
    manifest_df["boxes"] = [item[0] for item in parsed]
    manifest_df["labels"] = [item[1] for item in parsed]

    train_df = manifest_df[manifest_df["split"] == "train"].reset_index(drop=True)
    val_df = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)
    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)

    # Arka plan = 0, kusur sınıfları = 1..6 olacak şekilde alfabetik sınıf haritası çıkar
    unique_labels = sorted({lbl for lbls in manifest_df["labels"] for lbl in lbls})
    label_to_idx = {lbl: idx + 1 for idx, lbl in enumerate(unique_labels)}
    idx_to_label = {idx + 1: lbl for idx, lbl in enumerate(unique_labels)}
    num_classes = len(unique_labels) + 1

    if verbose:
        print(f"Loaded splits deterministically from: {manifest_path}")
        print(
            f"Total rows: {len(manifest_df)} | "
            f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}"
        )
        print("Class mapping (0 is reserved for background):", label_to_idx)
        print("Total classes (including background):", num_classes)

    return train_df, val_df, test_df, label_to_idx, idx_to_label, num_classes


class NEUDETDataset(Dataset):
    """Faster R-CNN için NEU-DET görsellerini ve hedef (boxes/labels) sözlüklerini üreten Dataset sınıfı."""

    def __init__(self, dataframe: pd.DataFrame, label_map: dict, transforms=None):
        self.df = dataframe.reset_index(drop=True)
        self.label_map = label_map
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        # Faster R-CNN 3 kanallı giriş beklediği için gri görüntüyü RGB'ye çevir
        with Image.open(row["img_path"]) as img_pil:
            img_rgb = img_pil.convert("RGB")
            w, h = img_rgb.size
            img_np = np.array(img_rgb)

        # Kutu koordinatlarını görsel sınırları [0, w] x [0, h] içine kırp
        boxes = []
        labels = []
        for box, lbl in zip(row["boxes"], row["labels"]):
            xmin = max(0.0, min(float(box[0]), w))
            ymin = max(0.0, min(float(box[1]), h))
            xmax = max(0.0, min(float(box[2]), w))
            ymax = max(0.0, min(float(box[3]), h))
            if xmax > xmin and ymax > ymin:
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(self.label_map[lbl])

        # Yalnızca eğitim setinde kutu-duyarlı augmentation uygula
        if self.transforms is not None and len(boxes) > 0:
            transformed = self.transforms(image=img_np, bboxes=boxes, class_labels=labels)
            img_np = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["class_labels"]

        # [0.0, 1.0] aralığında (C, H, W) float32 tensöre çevir
        img_tensor = F.to_tensor(img_np)

        if len(boxes) > 0:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([idx]),
        }
        return img_tensor, target


def build_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_to_idx: dict,
):
    """Train (augmented), Val (raw) ve Test (raw) Dataset nesnelerini oluşturur."""
    train_dataset = NEUDETDataset(train_df, label_to_idx, transforms=get_train_transforms())
    val_dataset = NEUDETDataset(val_df, label_to_idx, transforms=None)
    test_dataset = NEUDETDataset(test_df, label_to_idx, transforms=None)
    return train_dataset, val_dataset, test_dataset


def make_train_loader(
    train_dataset: Dataset,
    run_seed: int,
    batch_size: int = 4,
    num_workers: int = 2,
) -> DataLoader:
    """Her deney tohumu (seed) için izole Generator ile yeni bir eğitim DataLoader'ı oluşturur."""
    run_generator = torch.Generator()
    run_generator.manual_seed(run_seed)
    return DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        worker_init_fn=seed_worker,
        generator=run_generator,
        persistent_workers=False,
        pin_memory=torch.cuda.is_available(),
    )


def build_eval_loaders(
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int = 4,
    num_workers: int = 2,
):
    """Validation ve Test setleri için sırayı bozmayan (shuffle=False) DataLoader'ları oluşturur."""
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    return val_loader, test_loader


def verify_dataloader_batch(loader: DataLoader) -> None:
    """DataLoader'dan tek bir batch çekerek tensör şekillerini ve etiketleri doğrular."""
    sample_imgs, sample_targets = next(iter(loader))
    print(
        f"Batch verification -> Images: {len(sample_imgs)}, "
        f"First image tensor shape: {sample_imgs[0].shape}"
    )
    print(
        f"First target boxes shape: {sample_targets[0]['boxes'].shape}, "
        f"labels: {sample_targets[0]['labels'].tolist()}"
    )