import argparse
import ctypes
import inspect
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parent.parent


def get_memory_mb() -> tuple[float, float]:
    """Mevcut sürecin anlık ve tepe (peak) RAM kullanımını MB cinsinden döndürür."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return -1.0, -1.0

        curr_mb = counters.WorkingSetSize / (1024 * 1024)
        peak_mb = counters.PeakWorkingSetSize / (1024 * 1024)
        return curr_mb, peak_mb

    import resource
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return peak_mb, peak_mb

def load_image_array(image_path: str | None) -> np.ndarray:
    """Görseli [3, H, W] float32 [0, 1] numpy dizisine çevirir."""
    if image_path and os.path.exists(image_path):
        img = Image.open(image_path).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
    else:
        rng = np.random.default_rng(42)
        arr = rng.random((200, 200, 3), dtype=np.float32)
    return np.transpose(arr, (2, 0, 1))


def create_ort_session(onnx_path: str):
    """Render 512 MB RAM sınırı için bellek dostu ONNX Runtime oturumu oluşturur."""
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.enable_mem_pattern = False
    sess_opts.enable_cpu_mem_arena = False
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return ort.InferenceSession(
        onnx_path,
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )


def run_isolated_benchmark(onnx_path: str, image_path: str | None) -> None:
    """PyTorch import edilmeden gerçek bellek ve CPU çıkarım süresini ölçer."""
    img_np = load_image_array(image_path)
    file_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    t0 = time.perf_counter()
    session = create_ort_session(onnx_path)
    load_ms = (time.perf_counter() - t0) * 1000.0

    # İlk çalıştırma (ısınma)
    boxes, labels, scores = session.run(None, {"image": img_np})

    # İkinci çalıştırma (saf çıkarım süresi)
    t1 = time.perf_counter()
    boxes, labels, scores = session.run(None, {"image": img_np})
    infer_ms = (time.perf_counter() - t1) * 1000.0

    curr_mb, peak_mb = get_memory_mb()
    kept = int((scores >= 0.5).sum())

    print(f"Model      : {Path(onnx_path).name}")
    print(f"File Size  : {file_mb:.1f} MB")
    print(f"Load Time  : {load_ms:.1f} ms")
    print(f"Infer Time : {infer_ms:.1f} ms (CPU, 1 thread)")
    print(f"RAM Current: {curr_mb:.1f} MB | RAM Peak: {peak_mb:.1f} MB")
    print(f"Detections : {kept} (score >= 0.50)")


def find_sample_image() -> str | None:
    """data/ klasöründe doğrulama için örnek bir NEU-DET görseli arar."""
    data_dir = ROOT_DIR / "data"
    if not data_dir.exists():
        return None
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        matches = list(data_dir.rglob(ext))
        if matches:
            return str(matches[0])
    return None


def export_and_verify() -> None:
    """E1 Faster R-CNN checkpoint dosyasını ONNX'e çevirir ve doğrular."""
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

    import torch
    from src.config import CHECKPOINT_DIR, NUM_CLASSES
    from src.model import build_e1

    # Checkpoint dosyasını bul
    ckpt_name = "e1_coco_pretrained_seed42_best.pth"
    candidates = [
        ROOT_DIR / "checkpoints" / ckpt_name,
        Path(CHECKPOINT_DIR) / ckpt_name,
    ]
    ckpt_path = next((p for p in candidates if p.exists()), None)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"Checkpoint not found. Checked: {[str(c) for c in candidates]}"
        )

    out_dir = ROOT_DIR / "web" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "e1_400_r150_fp32.onnx"
    int8_path = out_dir / "e1_400_r150_int8.onnx"

    print(f"Loading PyTorch checkpoint: {ckpt_path}")
    model = build_e1(NUM_CLASSES, head_seed=42)

    # PyTorch sürümleri arasında güvenli checkpoint yükleme
    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False
    ckpt = torch.load(ckpt_path, **load_kwargs)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict)
    model.eval()

    # Deploy ayarı: kutu başlığına giden RPN önerisi 1000 yerine 150 (CPU süresi ve RAM için)
    model.rpn._post_nms_top_n["testing"] = 150

    # ONNX uyumlu tek tensör girişli sarıcı sınıf
    class FasterRCNNOnnxWrapper(torch.nn.Module):
        def __init__(self, det_model):
            super().__init__()
            self.det_model = det_model

        def forward(self, image: torch.Tensor):
            outputs = self.det_model([image])
            out = outputs[0]
            return out["boxes"], out["labels"], out["scores"]

    wrapper = FasterRCNNOnnxWrapper(model).eval()

    sample_image = find_sample_image()
    print(f"Sample image for verification: {sample_image or 'synthetic (200x200)'}")
    img_np = load_image_array(sample_image)
    img_tensor = torch.from_numpy(img_np)

    # PyTorch referans çıktısı
    with torch.no_grad():
        pt_boxes, pt_labels, pt_scores = wrapper(img_tensor)
    pt_boxes = pt_boxes.numpy()
    pt_labels = pt_labels.numpy()
    pt_scores = pt_scores.numpy()

    # FP32 ONNX dışa aktarım
    print(f"\nExporting FP32 ONNX -> {fp32_path}")
    export_kwargs = {
        "input_names": ["image"],
        "output_names": ["boxes", "labels", "scores"],
        "dynamic_axes": {
            "image": {1: "height", 2: "width"},
            "boxes": {0: "num_detections"},
            "labels": {0: "num_detections"},
            "scores": {0: "num_detections"},
        },
        "opset_version": 16,
        "do_constant_folding": True,
    }
    # Yeni PyTorch sürümlerinde Faster R-CNN için klasik TorchScript dışa aktarıcıyı seç
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapper, (img_tensor,), str(fp32_path), **export_kwargs)

    # Dynamic INT8 dışa aktarım (Conv, MatMul ve Gemm katmanları)
    int8_ready = False
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        print(f"Exporting Dynamic INT8 ONNX -> {int8_path}")
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        )
        int8_ready = True
    except Exception as exc:
        print(f"Dynamic INT8 quantization skipped due to error: {exc}")

    # PyTorch vs ONNX doğruluk tutarlılığı karşılaştırması
    def compare_with_pytorch(onnx_file: Path) -> None:
        sess = create_ort_session(str(onnx_file))
        ox_boxes, ox_labels, ox_scores = sess.run(None, {"image": img_np})

        pt_mask = pt_scores >= 0.5
        ox_mask = ox_scores >= 0.5
        print(f"\n--- Parity Check: {onnx_file.name} ---")
        print(
            f"PyTorch dets (>=0.5): {int(pt_mask.sum())} | "
            f"ONNX dets (>=0.5): {int(ox_mask.sum())}"
        )
        n = min(int(pt_mask.sum()), int(ox_mask.sum()))
        if n > 0:
            score_diff = float(np.max(np.abs(pt_scores[:n] - ox_scores[:n])))
            box_diff = float(np.max(np.abs(pt_boxes[:n] - ox_boxes[:n])))
            labels_match = bool(np.array_equal(pt_labels[:n], ox_labels[:n]))
            print(
                f"Top-{n} labels match: {labels_match} | "
                f"Max score diff: {score_diff:.6f} | Max box diff (px): {box_diff:.4f}"
            )

    compare_with_pytorch(fp32_path)
    if int8_ready:
        compare_with_pytorch(int8_path)

    # PyTorch olmadan izole süreçte gerçek RAM ve hız testi
    print("\n=== Isolated ONNX Runtime Benchmark (No PyTorch Loaded) ===")
    models_to_bench = [fp32_path] + ([int8_path] if int8_ready else [])
    for m_path in models_to_bench:
        print("-" * 55)
        cmd = [
            sys.executable,
            __file__,
            "--benchmark-only",
            str(m_path),
        ]
        if sample_image:
            cmd.extend(["--image", sample_image])
        subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark E1 Faster R-CNN ONNX")
    parser.add_argument("--benchmark-only", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    args = parser.parse_args()

    # İzole bellek ölçümü: PyTorch hiç import edilmeden çalışır
    if args.benchmark_only:
        run_isolated_benchmark(args.benchmark_only, args.image)
        return

    export_and_verify()


if __name__ == "__main__":
    main()