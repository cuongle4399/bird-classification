"""
Script xuất và đóng gói mô hình tốt nhất (Best Checkpoint) kèm metadata để triển khai.
"""

import argparse
import sys
from pathlib import Path
import torch

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


# Thêm src/ vào sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from bird_cnn.config import load_config
from bird_cnn.models import build_model, count_parameters
from bird_cnn.utils import ensure_dir, save_json


def main():
    parser = argparse.ArgumentParser(description="Xuất mô hình phục vụ triển khai")
    parser.add_argument("--checkpoint", type=str, default=None, help="Đường dẫn file .pt nguồn")
    parser.add_argument("--output-dir", type=str, default=None, help="Thư mục xuất kết quả")
    args = parser.parse_args()

    config = load_config()
    checkpoints_dir = Path(config["paths"]["checkpoints_dir"])

    if args.checkpoint:
        src_ckpt = Path(args.checkpoint)
    else:
        # Tìm checkpoint có val_acc cao nhất hoặc exp1_cnn_a_aug_best.pt
        best_files = list(checkpoints_dir.glob("*_best.pt"))
        if not best_files:
            raise FileNotFoundError(f"Không tìm thấy checkpoint nào trong: {checkpoints_dir}")
        src_ckpt = best_files[0]

    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "artifacts"
    ensure_dir(out_dir)

    print(f"[Export] Đang đọc checkpoint từ: {src_ckpt}")
    checkpoint = torch.load(src_ckpt, map_location="cpu")

    arch_name = checkpoint.get("arch_name", "CNN_A_Baseline")
    num_classes = checkpoint.get("num_classes", 6)

    # Khởi tạo mô hình trên CPU và nạp trọng số
    model = build_model(arch_name, num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Xuất metadata gọn gàng
    metadata = {
        "model_architecture": arch_name,
        "num_classes": num_classes,
        "parameters": count_parameters(model),
        "best_epoch": checkpoint.get("epoch"),
        "best_val_loss": checkpoint.get("val_loss"),
        "best_val_acc": checkpoint.get("val_acc"),
        "class_info": checkpoint.get("class_info"),
        "preprocessing": checkpoint.get("preprocessing"),
    }

    meta_path = out_dir / f"{src_ckpt.stem}_metadata.json"
    save_json(metadata, meta_path)

    # Copy checkpoint
    target_ckpt = out_dir / src_ckpt.name
    torch.save(checkpoint, target_ckpt)

    print(f"[Export] Đã xuất thành công mô hình tại: {target_ckpt}")
    print(f"[Export] Metadata tại: {meta_path}")


if __name__ == "__main__":
    main()
