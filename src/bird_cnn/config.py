"""
Quản lý cấu hình tập trung từ file config/config.yaml.
Hỗ trợ tự động định vị PROJECT_ROOT đa nền tảng (Colab Linux và Windows).
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


def get_project_root() -> Path:
    """
    Xác định thư mục gốc của dự án (PROJECT_ROOT).
    Tìm kiếm dựa trên vị trí của file này hoặc biến môi trường BIRD_CNN_ROOT.
    """
    if "BIRD_CNN_ROOT" in os.environ:
        root = Path(os.environ["BIRD_CNN_ROOT"]).resolve()
        if root.exists():
            return root

    # Nếu đang chạy từ file .exe đóng gói (PyInstaller)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "config" / "config.yaml").exists():
            return exe_dir
        if hasattr(sys, "_MEIPASS"):
            mei_dir = Path(sys._MEIPASS)
            if (mei_dir / "config" / "config.yaml").exists():
                return mei_dir
        return exe_dir

    # Vị trí file này: src/bird_cnn/config.py -> đi ngược lên 2 cấp là thư mục gốc
    current_file = Path(__file__).resolve()
    candidate_root = current_file.parent.parent.parent

    # Kiểm tra xem có thư mục config và file config.yaml không
    if (candidate_root / "config" / "config.yaml").exists():
        return candidate_root

    # Kiểm tra thư mục làm việc hiện tại
    cwd = Path.cwd().resolve()
    if (cwd / "config" / "config.yaml").exists():
        return cwd
    if (cwd / "bird-cnn-project" / "config" / "config.yaml").exists():
        return cwd / "bird-cnn-project"

    return candidate_root


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Nạp cấu hình từ file YAML và giải quyết các đường dẫn tương đối thành tuyệt đối.
    """
    project_root = get_project_root()

    if config_path is None:
        cfg_file = project_root / "config" / "config.yaml"
    else:
        cfg_file = Path(config_path).resolve()

    if not cfg_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file cấu hình tại: {cfg_file}\n"
            f"Hãy đảm bảo file config/config.yaml tồn tại tại thư mục gốc: {project_root}"
        )

    with open(cfg_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Đính kèm project_root vào cấu hình
    config["project_root"] = str(project_root)

    # Chuẩn hóa các đường dẫn quan trọng thành đường dẫn tuyệt đối
    resolve_config_paths(config, project_root)

    return config


def resolve_config_paths(config: Dict[str, Any], root: Path) -> None:
    """
    Chuyển đổi toàn bộ các đường dẫn tương đối trong cấu hình thành đường dẫn tuyệt đối
    dựa trên project_root để tránh lỗi khi chạy từ các thư mục làm việc khác nhau.
    """
    # Đường dẫn trong data
    if "data" in config:
        for k in ["data_dir", "raw_extract_dir", "images_dir", "metadata_dir", "selected_classes_path"]:
            if k in config["data"] and not Path(config["data"][k]).is_absolute():
                config["data"][k] = str((root / config["data"][k]).resolve())

    # Đường dẫn trong paths
    if "paths" in config:
        for k in config["paths"]:
            val = config["paths"][k]
            if isinstance(val, str) and not Path(val).is_absolute():
                config["paths"][k] = str((root / val).resolve())

