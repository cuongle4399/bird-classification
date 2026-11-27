"""
Unit test cho các kiến trúc mạng CNN (CNN A Baseline và CNN B Deeper).
Kiểm tra forward pass, backward pass, kích thước tensor và đếm số tham số.
"""

import sys
from pathlib import Path
import pytest
import torch
import torch.nn as nn

# Thêm src vào sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from bird_cnn.models import CNNBaseline, CNNDeeper, build_model, count_parameters, get_model_summary


def test_cnn_baseline_forward_backward():
    """Kiểm tra mô hình CNN A: kích thước đầu ra và khả năng lan truyền ngược."""
    num_classes = 6
    batch_size = 4
    model = CNNBaseline(num_classes=num_classes)

    dummy_input = torch.randn(batch_size, 3, 128, 128)
    outputs = model(dummy_input)

    # 1. Kiểm tra kích thước đầu ra
    assert outputs.shape == (batch_size, num_classes), f"Kỳ vọng shape {(batch_size, num_classes)}, nhận {outputs.shape}"

    # 2. Kiểm tra tính toán loss và gradient
    criterion = nn.CrossEntropyLoss()
    dummy_labels = torch.randint(0, num_classes, (batch_size,))
    loss = criterion(outputs, dummy_labels)
    assert not torch.isnan(loss), "Loss bị NaN!"

    loss.backward()
    # Kiểm tra xem trọng số tầng phân loại có gradient hay không
    assert model.classifier.weight.grad is not None, "Gradient không được tính toán!"


def test_cnn_deeper_forward_backward():
    """Kiểm tra mô hình CNN B (Deeper): kích thước đầu ra và khả năng lan truyền ngược."""
    num_classes = 6
    batch_size = 4
    model = CNNDeeper(num_classes=num_classes)

    dummy_input = torch.randn(batch_size, 3, 128, 128)
    outputs = model(dummy_input)

    assert outputs.shape == (batch_size, num_classes)

    criterion = nn.CrossEntropyLoss()
    dummy_labels = torch.randint(0, num_classes, (batch_size,))
    loss = criterion(outputs, dummy_labels)
    assert not torch.isnan(loss)

    loss.backward()
    for param in model.parameters():
        if param.requires_grad:
            assert param.grad is not None, "Thiếu gradient trong các tham số học được!"
            break


def test_parameter_counts_and_summary():
    """Kiểm tra đếm tham số và sinh chuỗi summary."""
    model_a = CNNBaseline(num_classes=6)
    model_b = CNNDeeper(num_classes=6)

    params_a = count_parameters(model_a)
    params_b = count_parameters(model_b)

    assert params_a > 0, "Số tham số mô hình A phải lớn hơn 0"
    assert params_b > params_a, "Mô hình CNN B sâu hơn phải có nhiều tham số hơn mô hình A"

    summary_a = get_model_summary(model_a)
    assert "CNN_A_Baseline" in summary_a
    assert "Tổng số tham số học được:" in summary_a


def test_build_model_factory():
    """Kiểm tra factory function build_model."""
    m1 = build_model("baseline", num_classes=5)
    assert isinstance(m1, CNNBaseline)
    assert m1.num_classes == 5

    m2 = build_model("deeper", num_classes=10)
    assert isinstance(m2, CNNDeeper)
    assert m2.num_classes == 10

    with pytest.raises(ValueError):
        build_model("unknown_model_type")

