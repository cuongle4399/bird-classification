"""
Unit test cho BirdPredictor: Nạp checkpoint, tiền xử lý và suy luận Top-K.
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from bird_cnn.models import CNNBaseline
from bird_cnn.predictor import BirdPredictor


def test_predictor_with_mock_checkpoint(tmp_path):
    """Kiểm tra khởi tạo BirdPredictor và suy luận từ một checkpoint hợp lệ."""
    ckpt_path = tmp_path / "mock_model.pt"
    model = CNNBaseline(num_classes=4)

    mock_checkpoint = {
        "arch_name": "CNN_A_Baseline",
        "num_classes": 4,
        "model_state_dict": model.state_dict(),
        "class_info": {
            "idx_to_display_name": {
                "0": "Blue-winged Warbler",
                "1": "Chestnut-sided Warbler",
                "2": "Magnolia Warbler",
                "3": "Wilson Warbler",
            }
        },
        "preprocessing": {
            "image_size": [128, 128],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "val_acc": 0.85,
        "val_loss": 0.35,
    }
    torch.save(mock_checkpoint, ckpt_path)

    # Khởi tạo predictor
    predictor = BirdPredictor(checkpoint_path=ckpt_path, device=torch.device("cpu"))
    assert predictor.num_classes == 4
    assert predictor.arch_name == "CNN_A_Baseline"

    # Thử dự đoán với ảnh PIL
    dummy_img = Image.new("RGB", (200, 200), color=(120, 200, 50))
    res = predictor.predict(dummy_img, top_k=3)

    assert "predicted_class" in res
    assert "confidence" in res
    assert "top_k" in res
    assert len(res["top_k"]) == 3
    assert res["predicted_class"] in ["Blue-winged Warbler", "Chestnut-sided Warbler", "Magnolia Warbler", "Wilson Warbler"]
    assert "disclaimer" in res

