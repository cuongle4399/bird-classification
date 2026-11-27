"""
Unit test cho module xử lý dữ liệu và Data Transforms.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from bird_cnn.dataset import CUBBirdDataset, clean_bird_name, get_transforms


def test_clean_bird_name():
    """Kiểm tra làm sạch tên loài chim."""
    assert clean_bird_name("161.Blue_winged_Warbler") == "Blue winged Warbler"
    assert clean_bird_name("029.American_Crow") == "American Crow"


def test_transforms_shapes():
    """Kiểm tra kích thước đầu ra của transforms."""
    train_tf, val_tf = get_transforms(image_size=(128, 128), use_augmentation=True)

    dummy_img = Image.new("RGB", (200, 300), color=(100, 150, 200))
    t1 = train_tf(dummy_img)
    t2 = val_tf(dummy_img)

    assert isinstance(t1, torch.Tensor)
    assert t1.shape == (3, 128, 128)
    assert t2.shape == (3, 128, 128)


def test_cub_dataset_loading(tmp_path):
    """Kiểm tra CUBBirdDataset đọc ảnh từ file tạm."""
    # Tạo 2 ảnh giả lập
    img1_path = tmp_path / "bird1.jpg"
    img2_path = tmp_path / "bird2.jpg"
    Image.new("RGB", (100, 100), color=(255, 0, 0)).save(img1_path)
    Image.new("RGB", (100, 100), color=(0, 255, 0)).save(img2_path)

    df = pd.DataFrame({
        "full_path": [str(img1_path), str(img2_path)],
        "label": [0, 1],
    })

    _, val_tf = get_transforms(image_size=(64, 64), use_augmentation=False)
    dataset = CUBBirdDataset(df, transform=val_tf, return_path=True)

    assert len(dataset) == 2
    img_tensor, label, p = dataset[0]
    assert img_tensor.shape == (3, 64, 64)
    assert label == 0
    assert p == str(img1_path)

