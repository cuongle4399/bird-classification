"""
Trực quan hóa dữ liệu và kết quả thực nghiệm:
Biểu đồ hàm mất mát (Loss) và độ chính xác (Accuracy), ma trận nhầm lẫn (Confusion Matrix),
so sánh các mô hình và hiển thị các trường hợp phân loại sai (Error Analysis).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns

from .utils import ensure_dir

# Thiết lập phong cách đồ họa khoa học
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Calibri"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def plot_training_history(
    history_df: pd.DataFrame,
    experiment_id: str,
    output_dir: Union[str, Path],
) -> Tuple[Path, Path]:
    """
    Vẽ biểu đồ quá trình huấn luyện:
    1. Biểu đồ đường của Loss (Train vs Val)
    2. Biểu đồ đường của Accuracy (Train vs Val)
    """
    output_dir = Path(output_dir).resolve()
    ensure_dir(output_dir)

    epochs = history_df["epoch"]

    # 1. Biểu đồ Loss
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.plot(epochs, history_df["train_loss"], label="Train Loss", color="#1f77b4", linewidth=2, marker="o", markersize=4)
    ax.plot(epochs, history_df["val_loss"], label="Validation Loss", color="#d62728", linewidth=2, linestyle="--", marker="s", markersize=4)
    ax.set_title(f"Hàm mất mát qua các Epoch ({experiment_id})", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    loss_path = output_dir / f"loss_curve_{experiment_id}.png"
    plt.savefig(loss_path, dpi=300)
    plt.close(fig)

    # 2. Biểu đồ Accuracy
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.plot(epochs, history_df["train_acc"] * 100, label="Train Accuracy", color="#2ca02c", linewidth=2, marker="o", markersize=4)
    ax.plot(epochs, history_df["val_acc"] * 100, label="Validation Accuracy", color="#ff7f0e", linewidth=2, linestyle="--", marker="s", markersize=4)
    ax.set_title(f"Độ chính xác qua các Epoch ({experiment_id})", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    acc_path = output_dir / f"accuracy_curve_{experiment_id}.png"
    plt.savefig(acc_path, dpi=300)
    plt.close(fig)

    return loss_path, acc_path


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    experiment_id: str,
    output_dir: Union[str, Path],
    normalize: bool = True,
) -> Path:
    """
    Vẽ ma trận nhầm lẫn (Confusion Matrix) với bảng màu trực quan và tỷ lệ phần trăm.
    """
    output_dir = Path(output_dir).resolve()
    ensure_dir(output_dir)

    num_cls = len(class_names)
    do_annot = num_cls <= 20
    fig_size = (12, 10) if num_cls > 20 else (9, 7.5)
    fig, ax = plt.subplots(figsize=fig_size, dpi=300)

    show_ticks = num_cls <= 30
    x_ticks = class_names if show_ticks else False
    y_ticks = class_names if show_ticks else False

    if normalize:
        cm_norm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)
        sns.heatmap(
            cm_norm,
            annot=do_annot,
            fmt=".1%" if do_annot else None,
            cmap="Blues",
            xticklabels=x_ticks,
            yticklabels=y_ticks,
            cbar=True,
            ax=ax,
            annot_kws={"size": 9, "weight": "bold"} if do_annot else None,
        )
        title_suffix = "(Chuẩn hóa %)"
    else:
        sns.heatmap(
            cm,
            annot=do_annot,
            fmt="d" if do_annot else None,
            cmap="Blues",
            xticklabels=x_ticks,
            yticklabels=y_ticks,
            cbar=True,
            ax=ax,
            annot_kws={"size": 10, "weight": "bold"} if do_annot else None,
        )
        title_suffix = "(Số lượng mẫu)"

    ax.set_title(f"Ma trận nhầm lẫn - {experiment_id} {title_suffix}", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Nhãn dự đoán (Predicted Label)", fontsize=11, labelpad=8)
    ax.set_ylabel("Nhãn thực tế (True Label)", fontsize=11, labelpad=8)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    cm_path = output_dir / f"confusion_matrix_{experiment_id}.png"
    plt.savefig(cm_path, dpi=300)
    plt.close(fig)

    return cm_path


def plot_metrics_comparison(
    summary_df: pd.DataFrame,
    output_dir: Union[str, Path],
) -> Path:
    """
    Vẽ biểu đồ cột so sánh các chỉ số (Accuracy, Macro-F1) giữa các thí nghiệm.
    """
    output_dir = Path(output_dir).resolve()
    ensure_dir(output_dir)

    exp_ids = summary_df["Experiment ID"].tolist()
    accuracies = summary_df["Test Accuracy (%)"].tolist()
    f1_scores = summary_df["Macro F1-Score (%)"].tolist()

    x = np.arange(len(exp_ids))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    rects1 = ax.bar(x - width / 2, accuracies, width, label="Test Accuracy (%)", color="#1f77b4")
    rects2 = ax.bar(x + width / 2, f1_scores, width, label="Macro F1-Score (%)", color="#ff7f0e")

    ax.set_ylabel("Điểm đánh giá (%)", fontsize=11)
    ax.set_title("So sánh hiệu năng giữa các cấu hình thí nghiệm", fontsize=13, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(exp_ids, rotation=15, ha="right", fontsize=10)
    ax.legend(frameon=True, fontsize=10)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.6, axis="y")

    # Ghi chú giá trị trên đầu cột
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    chart_path = output_dir / "metrics_comparison.png"
    plt.savefig(chart_path, dpi=300)
    plt.close(fig)

    return chart_path


def plot_misclassified_samples(
    predictions_df: pd.DataFrame,
    experiment_id: str,
    output_dir: Union[str, Path],
    max_samples: int = 6,
) -> Optional[Path]:
    """
    Trích xuất và trực quan hóa lưới ảnh các trường hợp mô hình phân loại sai thực tế
    để phục vụ phân tích nguyên nhân nhầm lẫn trong báo cáo khoa học.
    """
    output_dir = Path(output_dir).resolve()
    ensure_dir(output_dir)

    errors = predictions_df[~predictions_df["is_correct"]].copy()
    if errors.empty:
        print(f"[Visualization] Mô hình đạt độ chính xác 100%, không có ảnh sai để hiển thị.")
        return None

    # Lấy tối đa max_samples ảnh lỗi
    selected_errors = errors.head(max_samples)
    num_to_plot = len(selected_errors)

    cols = min(3, num_to_plot)
    rows = int(np.ceil(num_to_plot / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), dpi=300)
    if num_to_plot == 1:
        axes = np.array([axes])
    axes = np.ravel(axes)

    for i, (_, row) in enumerate(selected_errors.iterrows()):
        ax = axes[i]
        img_path = Path(row["image_path"])
        if img_path.exists():
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
        else:
            # Tạo ô đen nếu ảnh gốc không tồn tại
            ax.imshow(np.zeros((128, 128, 3), dtype=np.uint8))

        ax.set_title(
            f"Thực tế: {row['true_class']}\nDự đoán: {row['pred_class']}\nĐộ tin cậy: {row['confidence']*100:.1f}%",
            fontsize=9,
            color="#d62728",
            fontweight="bold",
            pad=6,
        )
        ax.axis("off")

    # Ẩn các trục thừa nếu có
    for j in range(num_to_plot, len(axes)):
        axes[j].axis("off")

    plt.suptitle(
        f"Phân tích các mẫu phân loại sai điển hình ({experiment_id})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()

    out_path = output_dir / f"error_analysis_{experiment_id}.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    return out_path


def plot_class_distribution(
    class_info: Dict[str, Any],
    output_dir: Union[str, Path],
) -> Path:
    """
    Vẽ biểu đồ phân bố số lượng ảnh từng loài trong tập Train, Validation và Test.
    """
    output_dir = Path(output_dir).resolve()
    ensure_dir(output_dir)

    classes_list = class_info.get("classes", [])
    names = [c["display_name"] for c in classes_list]
    train_counts = [c["train_count"] for c in classes_list]
    val_counts = [c["val_count"] for c in classes_list]
    test_counts = [c["test_count"] for c in classes_list]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    ax.bar(x - width, train_counts, width, label="Train", color="#1f77b4")
    ax.bar(x, val_counts, width, label="Validation", color="#2ca02c")
    ax.bar(x + width, test_counts, width, label="Test", color="#ff7f0e")

    ax.set_title("Phân bố số lượng mẫu theo từng loài chim trong các tập dữ liệu", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Loài chim", fontsize=11)
    ax.set_ylabel("Số lượng ảnh", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6, axis="y")

    plt.tight_layout()
    dist_path = output_dir / "class_distribution.png"
    plt.savefig(dist_path, dpi=300)
    plt.close(fig)

    return dist_path

