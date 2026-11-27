"""
Huấn luyện mô hình CNN: Vòng lặp huấn luyện, đánh giá validation sau mỗi epoch,
Early Stopping, Learning Rate Scheduler, Mixed Precision và lưu checkpoint chi tiết.
"""

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .models import count_parameters
from .utils import ensure_dir, format_seconds, save_csv, save_json


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> Tuple[float, float]:
    """
    Huấn luyện mô hình qua một epoch đơn lẻ.
    Trả về: (train_loss_trung_binh, train_accuracy).
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Train]", leave=False)
    for batch in pbar:
        if len(batch) == 3:
            images, labels, _ = batch
        else:
            images, labels = batch

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        # Mixed precision training
        if scaler is not None and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        current_loss = running_loss / max(total, 1)
        current_acc = correct / max(total, 1)
        pbar.set_postfix({"loss": f"{current_loss:.4f}", "acc": f"{current_acc:.4f}"})

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Đánh giá mô hình trên tập validation sau mỗi epoch.
    Trả về: (val_loss_trung_binh, val_accuracy).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for batch in loader:
            if len(batch) == 3:
                images, labels, _ = batch
            else:
                images, labels = batch

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict[str, Any],
    experiment_id: str,
    class_info: Dict[str, Any],
    device: Optional[torch.device] = None,
    resume_checkpoint_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Hàm điều phối toàn bộ quá trình huấn luyện:
    - Khởi tạo Optimizer (Adam/AdamW), Loss (CrossEntropyLoss).
    - Quản lý Learning Rate Scheduler và Early Stopping.
    - Ghi nhận lịch sử huấn luyện (Loss, Accuracy, Learning Rate).
    - Lưu Best Checkpoint dựa trên Validation Loss thấp nhất.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)

    train_cfg = config.get("training", {})
    epochs = train_cfg.get("epochs", 25)
    lr = train_cfg.get("learning_rate", 0.001)
    weight_decay = train_cfg.get("weight_decay", 0.0001)
    use_amp = train_cfg.get("mixed_precision", True) and (device.type == "cuda")

    checkpoints_dir = Path(config["paths"]["checkpoints_dir"])
    tables_dir = Path(config["paths"]["tables_dir"])
    ensure_dir(checkpoints_dir)
    ensure_dir(tables_dir)

    best_checkpoint_path = checkpoints_dir / f"{experiment_id}_best.pt"
    last_checkpoint_path = checkpoints_dir / f"{experiment_id}_last.pt"
    history_csv_path = tables_dir / f"training_history_{experiment_id}.csv"

    # Tiêu chí tối ưu và Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Scheduler
    scheduler_cfg = train_cfg.get("lr_scheduler", {})
    scheduler = None
    if scheduler_cfg.get("enabled", True):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=scheduler_cfg.get("mode", "min"),
            factor=scheduler_cfg.get("factor", 0.5),
            patience=scheduler_cfg.get("patience", 3),
            min_lr=scheduler_cfg.get("min_lr", 1e-5),
        )

    # Mixed precision scaler
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # Khởi tạo biến theo dõi
    history: Dict[str, list] = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "epoch_time_seconds": [],
    }

    start_epoch = 1
    best_val_loss = float("inf")
    best_val_acc = 0.0
    patience_counter = 0
    early_stop_cfg = train_cfg.get("early_stopping", {})
    early_stop_patience = early_stop_cfg.get("patience", 7)
    early_stop_enabled = early_stop_cfg.get("enabled", True)

    # Resume nếu có yêu cầu
    if resume_checkpoint_path and Path(resume_checkpoint_path).exists():
        ckpt = torch.load(resume_checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("val_loss", float("inf"))
        best_val_acc = ckpt.get("val_acc", 0.0)
        print(f"[Train] Đã nạp lại checkpoint từ {resume_checkpoint_path}, tiếp tục từ Epoch {start_epoch}")

    print("\n" + "=" * 70)
    print(f"BẮT ĐẦU HUẤN LUYỆN: {experiment_id.upper()}")
    print(f"Kiến trúc: {getattr(model, 'arch_name', model.__class__.__name__)}")
    print(f"Tổng số tham số: {count_parameters(model):,}")
    print(f"Thiết bị: {device.type.upper()} | Mixed Precision: {use_amp}")
    print(f"Số epochs: {epochs} | Batch size: {train_loader.batch_size} | Learning rate: {lr}")
    print(f"Số lượng mẫu: Train={len(train_loader.dataset)}, Val={len(val_loader.dataset)}")
    print("=" * 70)

    total_training_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        # Huấn luyện 1 epoch
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            total_epochs=epochs,
        )

        # Đánh giá trên validation
        val_loss, val_acc = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        epoch_duration = time.perf_counter() - epoch_start

        # Cập nhật Scheduler
        if scheduler is not None:
            scheduler.step(val_loss)

        # Lưu lịch sử
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)
        history["epoch_time_seconds"].append(epoch_duration)

        # Tiêu chí chọn checkpoint tốt nhất: Ưu tiên val_acc cao nhất, nếu bằng nhau thì chọn val_loss thấp hơn
        is_best = (val_acc > best_val_acc) or (abs(val_acc - best_val_acc) < 1e-5 and val_loss < best_val_loss)
        best_marker = " [★ BEST ACCURACY]" if is_best else ""
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {train_loss:.4f} - Acc: {train_acc*100:5.2f}% | "
            f"Val Loss: {val_loss:.4f} - Acc: {val_acc*100:5.2f}% | "
            f"LR: {current_lr:.6f} ({format_seconds(epoch_duration)}){best_marker}"
        )

        # Đóng gói thông tin checkpoint đầy đủ
        checkpoint_data = {
            "experiment_id": experiment_id,
            "epoch": epoch,
            "arch_name": getattr(model, 'arch_name', model.__class__.__name__),
            "num_classes": model.num_classes,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "class_info": class_info,
            "preprocessing": config.get("preprocessing", {}),
            "training_config": train_cfg,
        }

        # Lưu checkpoint cuối cùng (last)
        torch.save(checkpoint_data, last_checkpoint_path)

        # Lưu best checkpoint nếu đạt độ chính xác cao nhất
        if is_best:
            best_val_loss = min(best_val_loss, val_loss)
            best_val_acc = val_acc
            torch.save(checkpoint_data, best_checkpoint_path)
            patience_counter = 0
        else:
            patience_counter += 1

        # Lưu lại bảng lịch sử sau mỗi epoch để chống mất mát dữ liệu
        df_history = pd.DataFrame(history)
        save_csv(df_history, history_csv_path)

        # Kiểm tra Early Stopping
        if early_stop_enabled and patience_counter >= early_stop_patience:
            print(
                f"\n[Early Stopping] Validation loss không giảm trong {early_stop_patience} epoch liên tiếp. "
                f"Dừng huấn luyện sớm tại epoch {epoch}."
            )
            break

    total_training_time = time.perf_counter() - total_training_start
    print("=" * 70)
    print(f"HOÀN THÀNH HUẤN LUYỆN: {experiment_id}")
    print(f"Tổng thời gian: {format_seconds(total_training_time)}")
    print(f"Best Val Loss: {best_val_loss:.4f} | Best Val Acc: {best_val_acc*100:.2f}%")
    print(f"Best checkpoint đã lưu tại: {best_checkpoint_path}")
    print("=" * 70 + "\n")

    return {
        "experiment_id": experiment_id,
        "best_checkpoint_path": str(best_checkpoint_path),
        "last_checkpoint_path": str(last_checkpoint_path),
        "history_df": pd.DataFrame(history),
        "history_csv_path": str(history_csv_path),
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "total_training_time": total_training_time,
    }

