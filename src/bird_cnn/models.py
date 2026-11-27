"""
Kiến trúc mạng nơ-ron tích chập (CNN) xây dựng từ đầu (From Scratch).
Bao gồm hai kiến trúc thực nghiệm:
1. CNN A (Baseline): 4 khối Conv-BN-ReLU-MaxPool với Global Average Pooling và Dropout.
2. CNN B (Deeper): 4 khối tích chập sâu (mỗi khối gồm 2 lớp Conv liên tiếp), Global Average Pooling và 2 lớp Dense.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


def init_weights(m: nn.Module) -> None:
    """
    Khởi tạo trọng số từ đầu theo phương pháp Kaiming He (thích hợp với hàm kích hoạt ReLU).
    - Lớp Conv2d: Khởi tạo He Normal.
    - Lớp BatchNorm2d: Trọng số bằng 1, độ lệch (bias) bằng 0.
    - Lớp Linear: Khởi tạo Xavier Uniform, bias bằng 0.
    """
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1.0)
        nn.init.constant_(m.bias, 0.0)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


class ConvBlock(nn.Module):
    """
    Khối tích chập đơn lẻ: Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        pool: bool = True,
    ) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConvBlock(nn.Module):
    """
    Khối tích chập sâu (Dual Conv):
    [Conv2d -> BatchNorm2d -> ReLU] x 2 -> MaxPool2d.
    Giúp tăng trường thụ cảm (receptive field) và khả năng biểu diễn phi tuyến tính sâu hơn.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNBaseline(nn.Module):
    """
    CNN A — Baseline Architecture:
    Kiến trúc cơ bản gồm 4 khối tích chập tiêu chuẩn, Global Average Pooling (GAP),
    Dropout chống Overfitting và tầng phân loại tuyến tính.
    Kích thước đầu vào mặc định: [Batch, 3, 128, 128]
    - Stage 1: 3  -> 32  (sau MaxPool: 64x64)
    - Stage 2: 32 -> 64  (sau MaxPool: 32x32)
    - Stage 3: 64 -> 128 (sau MaxPool: 16x16)
    - Stage 4: 128 -> 256 (sau MaxPool: 8x8)
    - GAP: 256 x 1 x 1
    - Dropout + Linear(256, num_classes)
    """
    def __init__(self, num_classes: int = 6, dropout_rate: float = 0.4) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.arch_name = "CNN_A_Baseline"

        self.features = nn.Sequential(
            ConvBlock(3, 32, kernel_size=3, padding=1),     # -> [B, 32, 64, 64]
            ConvBlock(32, 64, kernel_size=3, padding=1),    # -> [B, 64, 32, 32]
            ConvBlock(64, 128, kernel_size=3, padding=1),   # -> [B, 128, 16, 16]
            ConvBlock(128, 256, kernel_size=3, padding=1),  # -> [B, 256, 8, 8]
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(256, num_classes)

        # Khởi tạo trọng số từ đầu
        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits


class CNNDeeper(nn.Module):
    """
    CNN B — Deeper Architecture:
    Kiến trúc nâng cấp với độ sâu gấp đôi ở mỗi khối (8 lớp Conv gom thành 4 stage),
    Global Average Pooling, tầng Dense ẩn trung gian và 2 mức Dropout.
    Kích thước đầu vào mặc định: [Batch, 3, 128, 128]
    - Stage 1: [3 -> 32 -> 32] -> MaxPool: 64x64
    - Stage 2: [32 -> 64 -> 64] -> MaxPool: 32x32
    - Stage 3: [64 -> 128 -> 128] -> MaxPool: 16x16
    - Stage 4: [128 -> 256 -> 256] -> MaxPool: 8x8
    - GAP: 256 x 1 x 1
    - Head: Dropout(0.5) -> Linear(256, 128) -> ReLU -> Dropout(0.3) -> Linear(128, num_classes)
    """
    def __init__(self, num_classes: int = 6, dropout_rate: float = 0.5) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.arch_name = "CNN_B_Deeper"

        self.features = nn.Sequential(
            DoubleConvBlock(3, 32),    # -> [B, 32, 64, 64]
            DoubleConvBlock(32, 64),   # -> [B, 64, 32, 32]
            DoubleConvBlock(64, 128),  # -> [B, 128, 16, 16]
            DoubleConvBlock(128, 256), # -> [B, 256, 8, 8]
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

        # Khởi tạo trọng số từ đầu
        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)
        return logits


def count_parameters(model: nn.Module) -> int:
    """
    Đếm tổng số tham số có thể huấn luyện (trainable parameters) của mô hình.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_summary(model: nn.Module, input_size: Tuple[int, int, int] = (3, 128, 128)) -> str:
    """
    Tạo chuỗi thông tin tóm tắt cấu trúc và kích thước tensor của mô hình.
    """
    device = next(model.parameters()).device
    dummy_input = torch.zeros(1, *input_size, device=device)
    lines = []
    lines.append("=" * 70)
    lines.append(f"KIẾN TRÚC MÔ HÌNH: {getattr(model, 'arch_name', model.__class__.__name__)}")
    lines.append("=" * 70)
    lines.append(f"Kích thước tensor đầu vào: [1, {input_size[0]}, {input_size[1]}, {input_size[2]}]")

    model.eval()
    with torch.no_grad():
        output = model(dummy_input)

    lines.append(f"Kích thước tensor đầu ra:  {list(output.shape)}")
    lines.append(f"Tổng số tham số học được:  {count_parameters(model):,}")
    lines.append("-" * 70)
    lines.append(str(model))
    lines.append("=" * 70)
    return "\n".join(lines)


def build_model(
    model_name_or_type: str,
    num_classes: int = 6,
    dropout_rate: Optional[float] = None,
) -> nn.Module:
    """
    Factory function khởi tạo mô hình tương ứng theo tên hoặc loại:
    - 'baseline' hoặc 'CNN_A_Baseline' -> CNNBaseline
    - 'deeper' hoặc 'CNN_B_Deeper' -> CNNDeeper
    """
    name_clean = model_name_or_type.strip().lower()

    if "base" in name_clean or "cnn_a" in name_clean:
        dr = dropout_rate if dropout_rate is not None else 0.4
        return CNNBaseline(num_classes=num_classes, dropout_rate=dr)
    elif "deep" in name_clean or "cnn_b" in name_clean:
        dr = dropout_rate if dropout_rate is not None else 0.5
        return CNNDeeper(num_classes=num_classes, dropout_rate=dr)
    else:
        raise ValueError(
            f"Không nhận diện được loại mô hình: '{model_name_or_type}'.\n"
            f"Vui lòng chọn 'baseline' (CNN A) hoặc 'deeper' (CNN B)."
        )

