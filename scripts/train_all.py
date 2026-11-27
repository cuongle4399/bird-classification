"""
Script huấn luyện toàn bộ chuỗi thí nghiệm có kiểm soát:
- exp1_cnn_a_aug: CNN A (Baseline) với Data Augmentation
- exp2_cnn_b_aug: CNN B (Deeper) với Data Augmentation
- exp3_cnn_a_no_aug: CNN A (Baseline) không dùng Data Augmentation
"""

import argparse
import sys
from pathlib import Path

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
from bird_cnn.dataset import download_and_extract_cub
from bird_cnn.experiment import run_all_experiments, run_single_experiment
from bird_cnn.utils import get_device, setup_logger


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện các thí nghiệm phân loại chim CNN")
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn file cấu hình YAML")
    parser.add_argument("--exp", type=str, default="all", help="ID thí nghiệm cụ thể hoặc 'all'")
    parser.add_argument("--download-data", action="store_true", help="Tự động tải dataset nếu chưa có")
    args = parser.parse_args()

    config = load_config(args.config)
    logger = setup_logger("train_all", Path(config["paths"]["logs_dir"]) / "train_all.log")

    logger.info("=" * 60)
    logger.info(f"BẮT ĐẦU CHƯƠNG TRÌNH HUẤN LUYỆN: {config['project']['title']}")
    logger.info("=" * 60)

    # Đảm bảo dữ liệu tồn tại
    if args.download_data or not Path(config["data"]["images_dir"]).exists():
        logger.info("Kiểm tra và chuẩn bị dữ liệu CUB-200-2011...")
        download_and_extract_cub(
            data_dir=config["data"]["data_dir"],
            download_url=config["data"]["download_url"],
            archive_name=config["data"]["archive_filename"],
        )

    device = get_device()

    if args.exp == "all":
        logger.info("Khởi chạy toàn bộ 3 thí nghiệm có kiểm soát...")
        results = run_all_experiments(global_config=config, device=device)
        logger.info(f"Hoàn thành toàn bộ thí nghiệm! Bảng kết quả tại: {results['summary_csv_path']}")
    else:
        # Chạy một thí nghiệm cụ thể
        exp_cfg = None
        for k, v in config["experiments"].items():
            if v["id"] == args.exp:
                exp_cfg = v
                break
        if exp_cfg is None:
            raise ValueError(f"Không tìm thấy cấu hình cho thí nghiệm: {args.exp}")

        logger.info(f"Khởi chạy thí nghiệm đơn lẻ: {exp_cfg['name']}")
        res = run_single_experiment(exp_config=exp_cfg, global_config=config, device=device)
        logger.info(f"Hoàn thành thí nghiệm {args.exp}! Test Accuracy: {res['test_accuracy']*100:.2f}%")


if __name__ == "__main__":
    main()
