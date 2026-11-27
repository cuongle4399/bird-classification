"""
Script đánh giá toàn bộ các checkpoint trên tập kiểm thử (Test Set).
Xuất kết quả ra các file CSV, ma trận nhầm lẫn và biểu đồ so sánh.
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
from bird_cnn.dataset import get_data_loaders
from bird_cnn.evaluate import evaluate_model, update_results_summary_table
from bird_cnn.utils import get_device, setup_logger
from bird_cnn.visualization import plot_confusion_matrix, plot_metrics_comparison, plot_misclassified_samples


def main():
    parser = argparse.ArgumentParser(description="Đánh giá các mô hình CNN trên tập Test")
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn file cấu hình YAML")
    args = parser.parse_args()

    config = load_config(args.config)
    logger = setup_logger("evaluate_all", Path(config["paths"]["logs_dir"]) / "evaluate_all.log")

    logger.info("=" * 60)
    logger.info("BẮT ĐẦU ĐÁNH GIÁ CÁC MÔ HÌNH TRÊN TẬP TEST")
    logger.info("=" * 60)

    # Chuẩn bị Test Loader
    _, _, test_loader, class_info = get_data_loaders(config=config, use_augmentation=False)
    device = get_device()

    checkpoints_dir = Path(config["paths"]["checkpoints_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])
    tables_dir = Path(config["paths"]["tables_dir"])

    best_ckpts = sorted(list(checkpoints_dir.glob("*_best.pt")))
    if not best_ckpts:
        logger.warning(f"Không tìm thấy checkpoint *_best.pt nào trong: {checkpoints_dir}")
        return

    all_summaries = []
    for ckpt_path in best_ckpts:
        exp_id = ckpt_path.stem.replace("_best", "")
        logger.info(f"Đang đánh giá checkpoint: {ckpt_path.name} (Exp: {exp_id})...")

        res = evaluate_model(
            model_or_checkpoint=ckpt_path,
            test_loader=test_loader,
            config=config,
            experiment_id=exp_id,
            class_info=class_info,
            device=device,
        )
        all_summaries.append(res)

        # Vẽ ma trận nhầm lẫn
        num_classes = class_info["num_classes"]
        class_names = [class_info["idx_to_display_name"][str(i)] if str(i) in class_info["idx_to_display_name"]
                       else class_info["idx_to_display_name"][i] for i in range(num_classes)]
        plot_confusion_matrix(
            cm=res["confusion_matrix"],
            class_names=class_names,
            experiment_id=exp_id,
            output_dir=figures_dir,
            normalize=True,
        )

        # Phân tích ảnh dự đoán sai
        plot_misclassified_samples(
            predictions_df=res["predictions_df"],
            experiment_id=exp_id,
            output_dir=figures_dir,
        )

    # Cập nhật bảng tổng kết
    summary_csv = tables_dir / "results_summary.csv"
    summary_df = update_results_summary_table(all_summaries, summary_csv)
    plot_metrics_comparison(summary_df, figures_dir)

    logger.info("Hoàn tất đánh giá toàn bộ checkpoint!")


if __name__ == "__main__":
    main()
