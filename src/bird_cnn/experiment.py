"""
Quản trị và điều phối các thí nghiệm có kiểm soát (Controlled Experiments):
- Thí nghiệm A: So sánh hai kiến trúc CNN (Baseline CNN A vs Deeper CNN B).
- Thí nghiệm B: Khảo sát ảnh hưởng của Data Augmentation (Có Augmentation vs Không Augmentation).
- Tự động lưu trữ lịch sử, đánh giá tập test, vẽ đồ thị so sánh và xuất cấu hình chi tiết.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import torch

from .dataset import get_data_loaders
from .evaluate import evaluate_model, update_results_summary_table
from .models import build_model
from .train import train_model
from .utils import ensure_dir, get_device, get_env_info, save_json, set_seed
from .visualization import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_metrics_comparison,
    plot_misclassified_samples,
    plot_training_history,
)


def run_single_experiment(
    exp_config: Dict[str, Any],
    global_config: Dict[str, Any],
    class_info: Optional[Dict[str, Any]] = None,
    train_loader: Optional[Any] = None,
    val_loader: Optional[Any] = None,
    test_loader: Optional[Any] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Thực hiện một lượt chạy thí nghiệm hoàn chỉnh:
    1. Cố định random seed.
    2. Khởi tạo mô hình CNN tương ứng từ đầu.
    3. Huấn luyện và lưu trữ checkpoint.
    4. Đánh giá trên tập test.
    5. Vẽ các biểu đồ kết quả (Loss, Acc, Confusion Matrix, Error cases).
    """
    exp_id = exp_config["id"]
    model_type = exp_config.get("model_type", "baseline")
    use_aug = exp_config.get("use_augmentation", True)
    seed = exp_config.get("seed", 42)

    set_seed(seed)
    if device is None:
        device = get_device()

    figures_dir = Path(global_config["paths"]["figures_dir"])
    tables_dir = Path(global_config["paths"]["tables_dir"])
    ensure_dir(figures_dir)
    ensure_dir(tables_dir)

    # Nếu chưa truyền loader, tự tạo loader theo cấu hình augmentation của thí nghiệm
    if train_loader is None or val_loader is None or test_loader is None:
        train_loader, val_loader, test_loader, class_info = get_data_loaders(
            config=global_config,
            use_augmentation=use_aug,
        )

    num_classes = class_info["num_classes"]
    model = build_model(model_type, num_classes=num_classes)

    # 1. Huấn luyện mô hình
    train_result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=global_config,
        experiment_id=exp_id,
        class_info=class_info,
        device=device,
    )

    # 2. Vẽ biểu đồ lịch sử huấn luyện
    history_df = train_result["history_df"]
    loss_path, acc_path = plot_training_history(
        history_df=history_df,
        experiment_id=exp_id,
        output_dir=figures_dir,
    )

    # 3. Đánh giá trên tập test bằng best checkpoint
    eval_result = evaluate_model(
        model_or_checkpoint=train_result["best_checkpoint_path"],
        test_loader=test_loader,
        config=global_config,
        experiment_id=exp_id,
        class_info=class_info,
        device=device,
    )

    # 4. Vẽ ma trận nhầm lẫn
    class_names = [class_info["idx_to_display_name"][str(i)] if str(i) in class_info["idx_to_display_name"]
                   else class_info["idx_to_display_name"][i] for i in range(num_classes)]
    cm_path = plot_confusion_matrix(
        cm=eval_result["confusion_matrix"],
        class_names=class_names,
        experiment_id=exp_id,
        output_dir=figures_dir,
        normalize=True,
    )

    # 5. Trích xuất và vẽ các mẫu phân loại sai
    error_path = plot_misclassified_samples(
        predictions_df=eval_result["predictions_df"],
        experiment_id=exp_id,
        output_dir=figures_dir,
        max_samples=6,
    )

    combined_summary = {
        **eval_result,
        "best_val_loss": train_result["best_val_loss"],
        "best_val_acc": train_result["best_val_acc"],
        "total_training_time": train_result["total_training_time"],
        "best_checkpoint_path": train_result["best_checkpoint_path"],
        "loss_curve_path": str(loss_path),
        "acc_curve_path": str(acc_path),
        "confusion_matrix_path": str(cm_path),
        "error_analysis_path": str(error_path) if error_path else None,
    }

    return combined_summary


def run_all_experiments(
    global_config: Dict[str, Any],
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Thực thi chuỗi các thí nghiệm có kiểm soát:
    - Thí nghiệm 1: CNN A (Baseline) với Data Augmentation
    - Thí nghiệm 2: CNN B (Deeper) với Data Augmentation
    - Thí nghiệm 3: CNN A (Baseline) KHÔNG dùng Data Augmentation
    Tổng hợp kết quả, cập nhật results_summary.csv và vẽ đồ thị so sánh tổng thể.
    """
    if device is None:
        device = get_device()

    figures_dir = Path(global_config["paths"]["figures_dir"])
    tables_dir = Path(global_config["paths"]["tables_dir"])
    ensure_dir(figures_dir)
    ensure_dir(tables_dir)

    # Chuẩn bị dữ liệu và loader cơ bản
    train_loader_aug, val_loader, test_loader, class_info = get_data_loaders(
        config=global_config,
        use_augmentation=True,
    )
    # Loader không dùng augmentation cho tập train
    train_loader_no_aug, _, _, _ = get_data_loaders(
        config=global_config,
        use_augmentation=False,
    )

    # Vẽ biểu đồ phân bố mẫu của các lớp
    plot_class_distribution(class_info=class_info, output_dir=figures_dir)

    all_summaries = []

    # Định nghĩa danh sách các thí nghiệm
    exp_definitions = [
        {
            "id": "exp1_cnn_a_aug",
            "name": "CNN A (Baseline) + Data Augmentation",
            "model_type": "baseline",
            "use_augmentation": True,
            "seed": global_config["preprocessing"].get("random_seed", 42),
            "loader": train_loader_aug,
        },
        {
            "id": "exp2_cnn_b_aug",
            "name": "CNN B (Deeper) + Data Augmentation",
            "model_type": "deeper",
            "use_augmentation": True,
            "seed": global_config["preprocessing"].get("random_seed", 42),
            "loader": train_loader_aug,
        },
        {
            "id": "exp3_cnn_a_no_aug",
            "name": "CNN A (Baseline) - Không Augmentation",
            "model_type": "baseline",
            "use_augmentation": false if False else False,
            "seed": global_config["preprocessing"].get("random_seed", 42),
            "loader": train_loader_no_aug,
        },
    ]

    for exp_def in exp_definitions:
        print("\n" + "#" * 70)
        print(f"KHỞI ĐỘNG THÍ NGHIỆM: {exp_def['name']} ({exp_def['id']})")
        print("#" * 70)

        res = run_single_experiment(
            exp_config=exp_def,
            global_config=global_config,
            class_info=class_info,
            train_loader=exp_def["loader"],
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
        )
        all_summaries.append(res)

    # Cập nhật và lưu bảng kết quả tổng hợp
    summary_csv_path = tables_dir / "results_summary.csv"
    summary_df = update_results_summary_table(all_summaries, summary_csv_path)

    # Vẽ biểu đồ so sánh trực quan các chỉ số
    plot_metrics_comparison(summary_df, figures_dir)

    # Lưu thông số cấu hình và môi trường thực nghiệm vào JSON
    exp_metadata = {
        "experiments": [
            {
                "id": s["experiment_id"],
                "arch": s["arch_name"],
                "parameters": s["parameters"],
                "test_accuracy": s["test_accuracy"],
                "macro_f1": s["macro_f1"],
                "misclassified": s["misclassified_samples"],
                "avg_latency_ms": s["avg_latency_ms"],
                "throughput_fps": s["throughput_fps"],
            }
            for s in all_summaries
        ],
        "class_info": class_info,
        "environment": get_env_info(),
        "config": global_config,
    }
    save_json(exp_metadata, tables_dir / "experiment_config.json")

    return {
        "summaries": all_summaries,
        "summary_df": summary_df,
        "class_info": class_info,
        "summary_csv_path": str(summary_csv_path),
    }

