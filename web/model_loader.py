"""
Quản lý nạp và chuyển đổi các mô hình đã huấn luyện (Model Loader) cho Website Gradio.
Tái sử dụng trực tiếp BirdPredictor và các module từ src/bird_cnn/.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Thêm src/ vào sys.path để nạp trực tiếp package bird_cnn
if getattr(sys, "frozen", False):
    PROJECT_ROOT = Path(sys.executable).resolve().parent
    if not (PROJECT_ROOT / "config" / "config.yaml").exists() and hasattr(sys, "_MEIPASS"):
        PROJECT_ROOT = Path(sys._MEIPASS)
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

try:
    from bird_cnn.config import load_config
    from bird_cnn.predictor import BirdPredictor
except ImportError:
    from src.bird_cnn.config import load_config
    from src.bird_cnn.predictor import BirdPredictor


class ModelManager:
    """
    Quản lý danh sách các checkpoint có sẵn trong outputs/checkpoints/
    và duy trì bộ nhớ cache của các đối tượng BirdPredictor.
    """
    def __init__(self, checkpoints_dir: Optional[Path] = None) -> None:
        if checkpoints_dir is None:
            try:
                config = load_config()
                self.checkpoints_dir = Path(config["paths"]["checkpoints_dir"])
            except Exception:
                self.checkpoints_dir = PROJECT_ROOT / "outputs" / "checkpoints"
        else:
            self.checkpoints_dir = Path(checkpoints_dir)

        self._predictors_cache: Dict[str, BirdPredictor] = {}

    def get_available_checkpoints(self) -> List[Path]:
        """Quét và trả về danh sách các tệp checkpoint (.pt) khả dụng từ outputs/ và thư mục 'output train xong'."""
        checkpoints: List[Path] = []
        seen_names = set()

        # 1. Quét thư mục chuẩn outputs/checkpoints/
        if self.checkpoints_dir.exists():
            for pt in sorted(self.checkpoints_dir.glob("*.pt")):
                if pt.name not in seen_names:
                    checkpoints.append(pt)
                    seen_names.add(pt.name)

        # 2. Quét thêm thư mục người dùng lưu: 'output train xong'
        extra_dirs = [
            PROJECT_ROOT.parent / "output train xong",
            PROJECT_ROOT / "output train xong",
        ]
        for extra in extra_dirs:
            if extra.exists():
                for pt in sorted(extra.glob("*.pt")):
                    if pt.name not in seen_names:
                        checkpoints.append(pt)
                        seen_names.add(pt.name)

        return sorted(checkpoints, key=lambda p: p.name)

    def get_checkpoint_names(self) -> List[str]:
        """Trả về danh sách tên file checkpoint để hiển thị trên Dropdown."""
        ckpts = self.get_available_checkpoints()
        if not ckpts:
            return ["(Chưa có checkpoint nào trong outputs/checkpoints/)"]
        return [c.name for c in ckpts]

    def get_predictor(self, checkpoint_name: str) -> Optional[BirdPredictor]:
        """
        Nạp hoặc lấy từ cache mô hình tương ứng với tên checkpoint.
        """
        if not checkpoint_name or "(Chưa có" in checkpoint_name:
            return None

        if checkpoint_name in self._predictors_cache:
            return self._predictors_cache[checkpoint_name]

        ckpt_path = None
        for ckpt in self.get_available_checkpoints():
            if ckpt.name == checkpoint_name:
                ckpt_path = ckpt
                break

        if ckpt_path is None or not ckpt_path.exists():
            return None

        try:
            predictor = BirdPredictor(checkpoint_path=ckpt_path)
            self._predictors_cache[checkpoint_name] = predictor
            return predictor
        except Exception as e:
            print(f"[ModelManager Lỗi] Không thể nạp checkpoint {checkpoint_name}: {e}")
            return None


# Singleton instance dùng chung
manager = ModelManager()

