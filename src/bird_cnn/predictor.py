"""
Bộ suy luận phân loại ảnh chim (BirdPredictor) phục vụ Website Gradio và các ứng dụng thực tế.
Nạp checkpoint đã lưu, tiền xử lý ảnh chuẩn xác, trả về Top-K xác suất và cảnh báo khoa học.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

from .models import build_model, count_parameters


class BirdPredictor:
    """
    Module suy luận chuyên dụng cho mô hình phân loại chim:
    - Nạp kiến trúc tương ứng và trọng số đã huấn luyện từ checkpoint.
    - Tiền xử lý ảnh đồng nhất với quá trình huấn luyện.
    - Dự đoán với torch.inference_mode() tối ưu tốc độ và bộ nhớ.
    - Tính toán xác suất Softmax và trích xuất Top-K kết quả.
    """
    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: Optional[torch.device] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"[Predictor] Không tìm thấy file checkpoint tại: {self.checkpoint_path}")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self._load_checkpoint()
        self._build_transform()

    def _load_checkpoint(self) -> None:
        """Nạp trọng số và metadata từ checkpoint."""
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        self.arch_name = checkpoint.get("arch_name", "CNN_A_Baseline")
        self.num_classes = checkpoint.get("num_classes", 6)
        self.class_info = checkpoint.get("class_info", {})
        self.preprocessing_cfg = checkpoint.get("preprocessing", {})
        self.best_val_acc = checkpoint.get("val_acc", 0.0)
        self.best_val_loss = checkpoint.get("val_loss", 0.0)

        # Xây dựng mô hình đúng kiến trúc
        self.model = build_model(self.arch_name, num_classes=self.num_classes)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.num_parameters = count_parameters(self.model)

        # Thiết lập bảng ánh xạ nhãn
        if "idx_to_display_name" in self.class_info:
            self.idx_to_display = {int(k): v for k, v in self.class_info["idx_to_display_name"].items()}
        elif "idx_to_class" in self.class_info:
            self.idx_to_display = {int(k): str(v) for k, v in self.class_info["idx_to_class"].items()}
        else:
            self.idx_to_display = {i: f"Species_{i}" for i in range(self.num_classes)}

    def _build_transform(self) -> None:
        """Xây dựng transform tiền xử lý chuẩn."""
        img_size = tuple(self.preprocessing_cfg.get("image_size", [128, 128]))
        mean = tuple(self.preprocessing_cfg.get("mean", [0.485, 0.456, 0.406]))
        std = tuple(self.preprocessing_cfg.get("std", [0.229, 0.224, 0.225]))

        self.image_size = img_size
        self.transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    def predict(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Thực hiện phân loại ảnh chim và trả về Top-K loài có xác suất cao nhất.
        """
        # Đọc và chuẩn hóa ảnh sang RGB PIL Image
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                raise FileNotFoundError(f"[Predictor] Không tìm thấy ảnh: {img_path}")
            image = Image.open(img_path).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            image = Image.fromarray(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            image = image_input.convert("RGB")
        else:
            raise TypeError(f"Kiểu dữ liệu ảnh đầu vào không hỗ trợ: {type(image_input)}")

        # Biến đổi thành tensor
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Suy luận không tính đạo hàm
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = F.softmax(logits, dim=1).squeeze(0)

        top_k = min(top_k, self.num_classes)
        top_probs, top_indices = torch.topk(probabilities, k=top_k)

        top_probs = top_probs.cpu().tolist()
        top_indices = top_indices.cpu().tolist()

        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            name = self.idx_to_display.get(idx, f"Class {idx}")
            predictions.append({
                "class_index": idx,
                "class_name": name,
                "probability": float(prob),
                "confidence_percent": f"{prob * 100:.2f}%",
            })

        best_prediction = predictions[0]

        return {
            "predicted_class": best_prediction["class_name"],
            "confidence": best_prediction["probability"],
            "confidence_percent": best_prediction["confidence_percent"],
            "top_k": predictions,
            "all_probabilities": {self.idx_to_display.get(i, f"Class {i}"): float(probabilities[i]) for i in range(self.num_classes)},
            "model_info": {
                "architecture": self.arch_name,
                "parameters": self.num_parameters,
                "checkpoint": self.checkpoint_path.name,
                "device": self.device.type,
                "image_size": self.image_size,
            },
            "disclaimer": (
                "LƯU Ý KHOA HỌC: Độ tin cậy Softmax là thước đo tương đối giữa các loài chim trong tập huấn luyện "
                "và không phản ánh xác suất đúng tuyệt đối nếu ảnh là loài nằm ngoài tập khảo sát hoặc ảnh không phải chim."
            ),
        }

