"""
Adapter suy luận cho Web: Định dạng kết quả đầu ra phù hợp với các component của Gradio.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
from PIL import Image

from web.model_loader import ModelManager

# Khởi tạo singleton ModelManager
manager = ModelManager()


def predict_single_image(
    image: Optional[Image.Image],
    checkpoint_name: str,
) -> Tuple[Dict[str, float], str, str]:
    """
    Xử lý dự đoán một ảnh đơn lẻ cho Tab 1:
    Trả về:
    1. Dict xác suất các lớp (cho Gradio Label component).
    2. Chuỗi kết quả định dạng Markdown (Loài chim, độ tin cậy, thông tin mô hình).
    3. Cảnh báo khoa học.
    """
    if image is None:
        return {}, "Vui lòng tải lên một hình ảnh trước khi bấm phân loại.", ""

    predictor = manager.get_predictor(checkpoint_name)
    if predictor is None:
        return {}, (
            "**CHƯA TÌM THẤY CHECKPOINT PHÙ HỢP!**\n\n"
            f"Tệp checkpoint `{checkpoint_name}` không khả dụng trong thư mục `outputs/checkpoints/`.\n"
            "Vui lòng kiểm tra lại file checkpoint."
        ), ""

    try:
        res = predictor.predict(image, top_k=5)
    except Exception as e:
        return {}, f"Lỗi trong quá trình xử lý ảnh: {str(e)}", ""

    # Chuẩn bị dữ liệu hiển thị thanh xác suất Top-5
    probs_dict = {item["class_name"]: item["probability"] for item in res["top_k"]}

    # Chuỗi Markdown kết quả
    best_class = res["predicted_class"]
    conf = res["confidence_percent"]
    model_arch = res["model_info"]["architecture"]
    params = f"{res['model_info']['parameters']:,}"
    device_used = res["model_info"]["device"].upper()

    summary_md = f"""
### KẾT QUẢ PHÂN LOẠI
- **Loài chim dự đoán:** <span style="font-size:18px; font-weight:bold;">{best_class}</span>
- **Độ tin cậy (Confidence):** <span style="font-size:16px; font-weight:bold;">{conf}</span>
- **Kiến trúc mô hình:** `{model_arch}`
- **Số tham số:** `{params}` tham số
- **Thiết bị tính toán:** `{device_used}`
"""

    disclaimer = f"*{res['disclaimer']}*"

    return probs_dict, summary_md, disclaimer


def compare_two_models(
    image: Optional[Image.Image],
    ckpt_a: str,
    ckpt_b: str,
) -> Tuple[Dict[str, float], str, Dict[str, float], str]:
    """
    So sánh song song hai mô hình trên cùng một bức ảnh (Tab 3).
    """
    if image is None:
        return {}, "Vui lòng tải ảnh.", {}, "Vui lòng tải ảnh."

    p_a = manager.get_predictor(ckpt_a)
    p_b = manager.get_predictor(ckpt_b)

    if p_a is None or p_b is None:
        msg = "Chưa đủ 2 checkpoint để so sánh song song. Vui lòng kiểm tra thư mục outputs/checkpoints/."
        return {}, msg, {}, msg

    res_a = p_a.predict(image, top_k=5)
    res_b = p_b.predict(image, top_k=5)

    probs_a = {item["class_name"]: item["probability"] for item in res_a["top_k"]}
    probs_b = {item["class_name"]: item["probability"] for item in res_b["top_k"]}

    md_a = f"""
**{p_a.arch_name}**
- Dự đoán: **{res_a['predicted_class']}**
- Độ tin cậy: **{res_a['confidence_percent']}**
- Tham số: `{p_a.num_parameters:,}`
"""
    md_b = f"""
**{p_b.arch_name}**
- Dự đoán: **{res_b['predicted_class']}**
- Độ tin cậy: **{res_b['confidence_percent']}**
- Tham số: `{p_b.num_parameters:,}`
"""
    return probs_a, md_a, probs_b, md_b

