"""
Đánh giá mô hình trên tập kiểm thử (Test Set):
Tính toán các chỉ số phân loại, lập ma trận nhầm lẫn, đo thời gian suy luận,
xuất bảng dự đoán chi tiết và tổng hợp kết quả thí nghiệm.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .metrics import compute_classification_metrics, measure_inference_speed
from .models import build_model, count_parameters
from .utils import ensure_dir, save_csv


def evaluate_model(
    model_or_checkpoint: Union[nn.Module, str, Path],
    test_loader: DataLoader,
    config: Dict[str, Any],
    experiment_id: str,
    class_info: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Đánh giá toàn diện mô hình trên tập Test:
    - Nạp checkpoint tốt nhất nếu truyền vào đường dẫn file.
    - Dự đoán toàn bộ mẫu trong test_loader.
    - Lưu tệp predictions_<experiment_id>.csv chi tiết từng mẫu.
    - Lưu classification_report_<experiment_id>.csv.
    - Đo độ trễ suy luận (Inference Latency) và thông lượng.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Nếu truyền vào đường dẫn checkpoint
    if isinstance(model_or_checkpoint, (str, Path)):
        ckpt_path = Path(model_or_checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"[Evaluate] Không tìm thấy checkpoint: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location=device)
        arch_name = checkpoint.get("arch_name", "CNN_A_Baseline")
        num_classes = checkpoint.get("num_classes", 6)
        if class_info is None:
            class_info = checkpoint.get("class_info")

        model = build_model(arch_name, num_classes=num_classes)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model = model_or_checkpoint
        arch_name = getattr(model, "arch_name", model.__class__.__name__)

    model = model.to(device)
    model.eval()

    all_preds: List[int] = []
    all_targets: List[int] = []
    all_confs: List[float] = []
    all_paths: List[str] = []

    print(f"\n[Evaluate] Đang đánh giá {experiment_id} trên tập Test ({len(test_loader.dataset)} ảnh)...")

    with torch.inference_mode():
        for batch in test_loader:
            if len(batch) == 3:
                images, labels, paths = batch
            else:
                images, labels = batch
                paths = [""] * len(labels)

            images = images.to(device, non_blocking=True)
            outputs = model(images)
            probabilities = F.softmax(outputs, dim=1)
            confidences, preds = torch.max(probabilities, dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())
            all_confs.extend(confidences.cpu().tolist())
            all_paths.extend(paths)

    # Lấy danh sách tên hiển thị của các lớp
    idx_to_display = {}
    if class_info and "idx_to_display_name" in class_info:
        idx_to_display = {int(k): v for k, v in class_info["idx_to_display_name"].items()}
    elif class_info and "idx_to_class" in class_info:
        idx_to_display = {int(k): str(v) for k, v in class_info["idx_to_class"].items()}

    class_names = [idx_to_display.get(i, f"Class_{i}") for i in range(model.num_classes)]

    # Tính toán bộ chỉ số phân loại
    metrics_result = compute_classification_metrics(
        y_true=all_targets,
        y_pred=all_preds,
        class_names=class_names,
    )

    # Đo tốc độ suy luận
    speed_result = measure_inference_speed(
        model=model,
        input_size=(3, config["preprocessing"]["image_size"][0], config["preprocessing"]["image_size"][1]),
        batch_size=1,
        device=device,
    )

    # Tạo DataFrame dự đoán chi tiết từng mẫu ảnh
    predictions_df = pd.DataFrame({
        "image_path": all_paths,
        "true_label": all_targets,
        "true_class": [idx_to_display.get(t, str(t)) for t in all_targets],
        "pred_label": all_preds,
        "pred_class": [idx_to_display.get(p, str(p)) for p in all_preds],
        "confidence": all_confs,
        "is_correct": [t == p for t, p in zip(all_targets, all_preds)],
    })

    # Lưu tệp predictions và classification report
    tables_dir = Path(config["paths"]["tables_dir"])
    predictions_dir = Path(config["paths"]["predictions_dir"])
    ensure_dir(tables_dir)
    ensure_dir(predictions_dir)

    pred_csv_path = predictions_dir / f"predictions_{experiment_id}.csv"
    save_csv(predictions_df, pred_csv_path)

    report_csv_path = tables_dir / f"classification_report_{experiment_id}.csv"
    save_csv(metrics_result["classification_report_df"], report_csv_path)

    # Thống kê phân tích lỗi (error cases)
    error_df = predictions_df[~predictions_df["is_correct"]].copy()
    num_errors = len(error_df)
    error_rate = num_errors / max(len(predictions_df), 1)

    print("-" * 60)
    print(f"KẾT QUẢ ĐÁNH GIÁ: {experiment_id}")
    print(f"Kiến trúc: {arch_name}")
    print(f"Tổng số tham số: {count_parameters(model):,}")
    print(f"Test Accuracy:       {metrics_result['accuracy']*100:.2f}%")
    print(f"Macro Precision:     {metrics_result['macro_precision']*100:.2f}%")
    print(f"Macro Recall:        {metrics_result['macro_recall']*100:.2f}%")
    print(f"Macro F1-score:      {metrics_result['macro_f1']*100:.2f}%")
    print(f"Số mẫu đoán sai:     {num_errors}/{len(predictions_df)} ({error_rate*100:.2f}%)")
    print(f"Độ trễ suy luận (ms): {speed_result['avg_latency_ms']:.2f} ms/ảnh ({speed_result['device']})")
    print(f"Thông lượng (FPS):    {speed_result['throughput_fps']:.1f} FPS")
    print("-" * 60)

    eval_summary = {
        "experiment_id": experiment_id,
        "arch_name": arch_name,
        "parameters": count_parameters(model),
        "test_accuracy": metrics_result["accuracy"],
        "macro_precision": metrics_result["macro_precision"],
        "macro_recall": metrics_result["macro_recall"],
        "macro_f1": metrics_result["macro_f1"],
        "weighted_f1": metrics_result["weighted_f1"],
        "avg_latency_ms": speed_result["avg_latency_ms"],
        "throughput_fps": speed_result["throughput_fps"],
        "total_test_samples": len(predictions_df),
        "misclassified_samples": num_errors,
        "predictions_csv": str(pred_csv_path),
        "report_csv": str(report_csv_path),
        "confusion_matrix": metrics_result["confusion_matrix"],
        "predictions_df": predictions_df,
        "error_df": error_df,
    }

    return eval_summary


def update_results_summary_table(
    all_eval_summaries: List[Dict[str, Any]],
    output_csv_path: Union[str, Path],
) -> pd.DataFrame:
    """
    Cập nhật và lưu bảng tổng hợp kết quả của toàn bộ các thí nghiệm vào results_summary.csv.
    """
    rows = []
    for s in all_eval_summaries:
        rows.append({
            "Experiment ID": s["experiment_id"],
            "Kiến trúc (Model)": s["arch_name"],
            "Tham số (Parameters)": f"{s['parameters']:,}",
            "Test Accuracy (%)": round(s["test_accuracy"] * 100, 2),
            "Macro Precision (%)": round(s["macro_precision"] * 100, 2),
            "Macro Recall (%)": round(s["macro_recall"] * 100, 2),
            "Macro F1-Score (%)": round(s["macro_f1"] * 100, 2),
            "Độ trễ suy luận (ms)": round(s["avg_latency_ms"], 2),
            "Thông lượng (FPS)": round(s["throughput_fps"], 1),
            "Số mẫu sai (Lỗi/Tổng)": f"{s['misclassified_samples']}/{s['total_test_samples']}",
        })
    df_summary = pd.DataFrame(rows)
    save_csv(df_summary, output_csv_path)
    print(f"[Evaluate] Đã lưu bảng tổng hợp kết quả thí nghiệm vào: {output_csv_path}")
    return df_summary

