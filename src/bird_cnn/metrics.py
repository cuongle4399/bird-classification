"""
Tính toán các chỉ số đánh giá mô hình học máy:
Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Confusion Matrix,
Độ trễ suy luận (Latency) và Thông lượng (Throughput).
"""

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn


def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Tính toán bộ chỉ số phân loại tiêu chuẩn:
    - Accuracy
    - Macro Precision, Recall, F1
    - Weighted Precision, Recall, F1
    - Classification report chi tiết theo từng lớp
    """
    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)

    acc = float(accuracy_score(y_true_np, y_pred_np))
    prec_macro = float(precision_score(y_true_np, y_pred_np, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true_np, y_pred_np, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true_np, y_pred_np, average="macro", zero_division=0))

    prec_weighted = float(precision_score(y_true_np, y_pred_np, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_true_np, y_pred_np, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true_np, y_pred_np, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true_np, y_pred_np)

    # Classification report dạng dict
    target_names = class_names if class_names is not None else [str(i) for i in sorted(list(set(y_true)))]
    clf_dict = classification_report(
        y_true_np, y_pred_np, target_names=target_names, output_dict=True, zero_division=0
    )

    # Chuyển classification report thành DataFrame dễ lưu CSV
    df_report = pd.DataFrame(clf_dict).transpose().reset_index()
    df_report.rename(columns={"index": "class_or_metric"}, inplace=True)

    return {
        "accuracy": acc,
        "macro_precision": prec_macro,
        "macro_recall": rec_macro,
        "macro_f1": f1_macro,
        "weighted_precision": prec_weighted,
        "weighted_recall": rec_weighted,
        "weighted_f1": f1_weighted,
        "confusion_matrix": cm,
        "classification_report_df": df_report,
        "classification_report_dict": clf_dict,
    }


def measure_inference_speed(
    model: nn.Module,
    input_size: Tuple[int, int, int] = (3, 128, 128),
    batch_size: int = 1,
    num_warmup: int = 20,
    num_runs: int = 100,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """
    Đo thời gian suy luận (latency) và thông lượng (throughput) một cách khoa học:
    - Warm-up mô hình để tránh tính sai thời gian khởi tạo cuDNN.
    - Đồng bộ hóa CUDA (torch.cuda.synchronize) nếu dùng GPU.
    - Đo trung bình trên nhiều lượt lặp.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    dummy_input = torch.randn(batch_size, *input_size, device=device)

    # Khởi động (Warm-up)
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize()

    # Đo thời gian
    timings = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            _ = model(dummy_input)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            timings.append((t1 - t0) * 1000.0)  # milliseconds

    avg_latency_ms = float(np.mean(timings))
    std_latency_ms = float(np.std(timings))
    p95_latency_ms = float(np.percentile(timings, 95))
    throughput_fps = float((batch_size / (avg_latency_ms / 1000.0)))

    return {
        "avg_latency_ms": avg_latency_ms,
        "std_latency_ms": std_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "throughput_fps": throughput_fps,
        "batch_size": batch_size,
        "device": device.type,
    }

