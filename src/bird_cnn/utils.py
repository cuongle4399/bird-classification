"""
Tiện ích hệ thống, hạt giống ngẫu nhiên, logging và quản lý thiết bị tính toán.
"""

import os
import sys
import json
import random
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
import torch


def set_seed(seed: int = 42) -> None:
    """
    Cố định hạt giống ngẫu nhiên (random seed) trên toàn bộ hệ thống để đảm bảo
    khả năng tái lập (reproducibility) của các thí nghiệm khoa học.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Thiết lập tính tất định cho cuDNN
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """
    Xác định và trả về thiết bị tính toán tối ưu (CUDA nếu có GPU, ngược lại dùng CPU).
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        logging.info(f"Sử dụng thiết bị tăng tốc phần cứng GPU: {gpu_name} ({gpu_memory:.2f} GB VRAM)")
    else:
        device = torch.device("cpu")
        logging.info("Không phát hiện GPU. Sử dụng CPU cho tính toán.")
    return device


def get_env_info() -> Dict[str, Any]:
    """
    Thu thập thông tin chi tiết về môi trường thực thi (Python, PyTorch, CUDA, OS).
    """
    info = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "platform": sys.platform,
    }
    return info


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Đảm bảo thư mục tồn tại, tự động tạo nếu chưa có.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, file_path: Union[str, Path], indent: int = 2) -> None:
    """
    Lưu dữ liệu cấu trúc vào tệp JSON với UTF-8.
    """
    p = Path(file_path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_json(file_path: Union[str, Path]) -> Any:
    """
    Nạp dữ liệu từ tệp JSON.
    """
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp JSON: {file_path}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(df: pd.DataFrame, file_path: Union[str, Path]) -> None:
    """
    Lưu DataFrame thành tệp CSV.
    """
    p = Path(file_path)
    ensure_dir(p.parent)
    df.to_csv(p, index=False, encoding="utf-8-sig")


def load_csv(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Nạp dữ liệu DataFrame từ tệp CSV.
    """
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp CSV: {file_path}")
    return pd.read_csv(p, encoding="utf-8-sig")



def format_seconds(seconds: float) -> str:
    """
    Định dạng số giây thành chuỗi thời gian dễ đọc.
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes = int(seconds // 60)
    rem_seconds = seconds % 60
    return f"{minutes}m {rem_seconds:.1f}s"


def setup_logger(name: str = "bird_cnn", log_file: Optional[Union[str, Path]] = None) -> logging.Logger:
    """
    Khởi tạo và cấu hình logging để xuất ra cả màn hình console lẫn tệp log.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File Handler nếu có đường dẫn
    if log_file:
        p = Path(log_file)
        ensure_dir(p.parent)
        file_handler = logging.FileHandler(p, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
