"""
Giao diện ứng dụng Website phân loại chim bằng Gradio.
Hỗ trợ 3 tab chức năng:
1. Phân loại ảnh đơn lẻ với Top-5 xác suất và độ tin cậy.
2. Trực quan hóa kết quả thực nghiệm và bảng số liệu khoa học.
3. So sánh đối chứng hai mô hình CNN trên cùng một bức ảnh.
"""

import sys
from pathlib import Path
from typing import List, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import gradio as gr
import pandas as pd
from PIL import Image

# Định vị project root
if getattr(sys, "frozen", False):
    PROJECT_ROOT = Path(sys.executable).resolve().parent
    if not (PROJECT_ROOT / "config" / "config.yaml").exists() and hasattr(sys, "_MEIPASS"):
        PROJECT_ROOT = Path(sys._MEIPASS)
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from bird_cnn.config import load_config
except ImportError:
    from src.bird_cnn.config import load_config

from web.model_loader import manager
from web.predictor import compare_two_models, predict_single_image


def get_checkpoint_choices() -> List[str]:
    """Lấy danh sách checkpoint hiện có trên đĩa."""
    return manager.get_checkpoint_names()


def load_experiment_summary_table() -> pd.DataFrame:
    """Nạp bảng tổng hợp kết quả thí nghiệm từ file CSV thực tế."""
    try:
        config = load_config()
        tables_dir = Path(config["paths"]["tables_dir"])
        csv_path = tables_dir / "results_summary.csv"
        if csv_path.exists():
            return pd.read_csv(csv_path)
    except Exception:
        pass
    return pd.DataFrame({
        "Thông báo": ["Chưa có kết quả thực nghiệm. Vui lòng chạy huấn luyện mô hình để tạo số liệu."]
    })


def get_available_figures() -> List[str]:
    """Quét các biểu đồ đã được sinh ra trong thư mục outputs/figures/."""
    try:
        config = load_config()
        figures_dir = Path(config["paths"]["figures_dir"])
        if figures_dir.exists():
            figs = sorted([f.name for f in figures_dir.glob("*.png")])
            if figs:
                return figs
    except Exception:
        pass
    return ["(Chưa có biểu đồ nào)"]


def load_figure(figure_name: str) -> Optional[Image.Image]:
    """Nạp ảnh biểu đồ theo tên file."""
    if not figure_name or "(Chưa có" in figure_name:
        return None
    try:
        config = load_config()
        fig_path = Path(config["paths"]["figures_dir"]) / figure_name
        if fig_path.exists():
            return Image.open(fig_path)
    except Exception:
        pass
    return None


def get_sample_images() -> List[str]:
    """Tìm kiếm tất cả các ảnh test/mẫu khả dụng từ web/sample_images, outputs/test_images, hoặc output train xong."""
    candidates = [
        PROJECT_ROOT / "outputs" / "test_images",
        PROJECT_ROOT / "web" / "sample_images",
        PROJECT_ROOT.parent / "output train xong" / "test_images",
        PROJECT_ROOT.parent / "output train xong" / "sample_images",
    ]
    images = []
    seen = set()
    for folder in candidates:
        if folder.exists():
            for p in sorted(folder.glob("*.jpg")):
                if p.name not in seen:
                    images.append(str(p))
                    seen.add(p.name)
    return images


def create_ui() -> gr.Blocks:
    """Xây dựng giao diện ứng dụng Gradio hoàn chỉnh."""
    ckpt_choices = get_checkpoint_choices()
    default_ckpt = ckpt_choices[0] if ckpt_choices else ""

    sample_images = get_sample_images()

    with gr.Blocks(
        title="Nghiên cứu CNN Phân loại các loài chim tương tự",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
            neutral_hue="slate",
        ),
    ) as demo:
        gr.Markdown(
            """
            # NGHIÊN CỨU CNN TRONG PHÂN LOẠI CÁC LOÀI CHIM TƯƠNG TỰ
            **Hệ thống thử nghiệm và suy luận trên bộ dữ liệu CUB-200-2011**
            *Mạng nơ-ron tích chập tự thiết kế và huấn luyện từ đầu (From Scratch)*  
            [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1PHYD1HU0nq5P4hw4lFKnr5Zpsgb0N7GS?usp=sharing)
            """
        )

        with gr.Tabs():
            # ==================================================================
            # TAB 1: PHÂN LOẠI ẢNH ĐƠN LẺ
            # ==================================================================
            with gr.TabItem("Phân loại ảnh chim"):
                with gr.Row():
                    with gr.Column(scale=1):
                        ckpt_dropdown = gr.Dropdown(
                            choices=get_checkpoint_choices(),
                            value=default_ckpt,
                            label="Chọn Checkpoint mô hình",
                            interactive=True,
                        )
                        image_input = gr.Image(
                            type="pil",
                            label="Tải lên hình ảnh chim (JPG, PNG, WEBP)",
                        )
                        with gr.Row():
                            btn_classify = gr.Button("Phân loại", variant="primary", scale=2)
                            btn_clear = gr.Button("Xóa", scale=1)

                        if sample_images:
                            gr.Examples(
                                examples=sample_images,
                                inputs=image_input,
                                label="Ảnh chim mẫu để thử nghiệm nhanh (bấm vào ảnh để nạp)",
                            )

                    with gr.Column(scale=1):
                        label_output = gr.Label(num_top_classes=5, label="Top-5 Xác suất dự đoán")
                        md_summary = gr.Markdown(label="Chi tiết dự đoán")
                        md_disclaimer = gr.Markdown()

                # Sự kiện nút bấm
                btn_classify.click(
                    fn=predict_single_image,
                    inputs=[image_input, ckpt_dropdown],
                    outputs=[label_output, md_summary, md_disclaimer],
                )
                btn_clear.click(
                    fn=lambda: (None, {}, "", ""),
                    inputs=None,
                    outputs=[image_input, label_output, md_summary, md_disclaimer],
                )

            # ==================================================================
            # TAB 2: KẾT QUẢ THỰC NGHIỆM VÀ BIỂU ĐỒ (SỐ LIỆU THỰC TẾ TỪ COLAB)
            # ==================================================================
            with gr.TabItem("Kết quả thực nghiệm & Biểu đồ"):
                gr.Markdown(
                    "### BẢNG TỔNG HỢP HIỆU NĂNG THỰC NGHIỆM (Số liệu thực tế từ Google Colab)\n\n"
                    "🔗 **Notebook huấn luyện:** [Mở trực tiếp trên Google Colab](https://colab.research.google.com/drive/1PHYD1HU0nq5P4hw4lFKnr5Zpsgb0N7GS?usp=sharing)"
                )
                df_summary = load_experiment_summary_table()
                gr.Dataframe(value=df_summary, interactive=False)

                gr.Markdown("### BIỂU ĐỒ THỰC NGHIỆM (Loss, Accuracy, Confusion Matrix, Error Analysis)")
                figs = get_available_figures()
                default_fig = figs[0] if figs and "(Chưa có" not in figs[0] else None
                with gr.Row():
                    with gr.Column(scale=1):
                        fig_dropdown = gr.Dropdown(
                            choices=figs,
                            value=default_fig,
                            label="Chọn biểu đồ để hiển thị",
                        )
                        btn_load_fig = gr.Button("Hiển thị biểu đồ")
                    with gr.Column(scale=2):
                        fig_image_display = gr.Image(
                            value=load_figure(default_fig) if default_fig else None,
                            label="Biểu đồ trực quan",
                            type="pil",
                        )

                fig_dropdown.change(
                    fn=load_figure,
                    inputs=[fig_dropdown],
                    outputs=[fig_image_display],
                )
                btn_load_fig.click(
                    fn=load_figure,
                    inputs=[fig_dropdown],
                    outputs=[fig_image_display],
                )

            # ==================================================================
            # TAB 3: SO SÁNH HAI MÔ HÌNH TRÊN CÙNG MỘT ẢNH
            # ==================================================================
            with gr.TabItem("So sánh hai mô hình"):
                gr.Markdown(
                    """
                    ### SO SÁNH ĐỐI CHỨNG TRỰC TIẾP GIỮA HAI KIẾN TRÚC MÔ HÌNH
                    *Kiểm thử cùng một bức ảnh trên hai checkpoint khác nhau (ví dụ: CNN A Baseline vs CNN B Deeper) để quan sát sự khác biệt về độ tin cậy và suy luận.*
                    """
                )
                with gr.Row():
                    cmp_img_input = gr.Image(type="pil", label="Tải ảnh để kiểm thử đối chứng")

                if sample_images:
                    gr.Examples(
                        examples=sample_images,
                        inputs=cmp_img_input,
                        label="Ảnh chim mẫu để kiểm thử đối chứng (bấm vào ảnh để nạp)",
                    )

                with gr.Row():
                    with gr.Column():
                        ckpt_a_select = gr.Dropdown(
                            choices=get_checkpoint_choices(),
                            value=ckpt_choices[0] if len(ckpt_choices) > 0 else "",
                            label="Mô hình 1 (Ví dụ: CNN A Baseline)",
                        )
                    with gr.Column():
                        ckpt_b_select = gr.Dropdown(
                            choices=get_checkpoint_choices(),
                            value=ckpt_choices[1] if len(ckpt_choices) > 1 else (ckpt_choices[0] if ckpt_choices else ""),
                            label="Mô hình 2 (Ví dụ: CNN B Deeper)",
                        )

                btn_compare = gr.Button("So sánh", variant="primary")

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Kết quả từ Mô hình 1")
                        cmp_label_a = gr.Label(num_top_classes=5, label="Xác suất mô hình 1")
                        cmp_md_a = gr.Markdown()
                    with gr.Column():
                        gr.Markdown("#### Kết quả từ Mô hình 2")
                        cmp_label_b = gr.Label(num_top_classes=5, label="Xác suất mô hình 2")
                        cmp_md_b = gr.Markdown()

                btn_compare.click(
                    fn=compare_two_models,
                    inputs=[cmp_img_input, ckpt_a_select, ckpt_b_select],
                    outputs=[cmp_label_a, cmp_md_a, cmp_label_b, cmp_md_b],
                )

        gr.Markdown(
            """
            ---
            <div style="text-align: center; color: #666; font-size: 13px;">
            Dự án nghiên cứu môn Học máy | Triển khai trên PyTorch & Gradio | CUB-200-2011 Dataset
            </div>
            """
        )

    return demo


def find_available_port(start_port: int = 7860, max_attempts: int = 50, host: str = "0.0.0.0") -> int:
    """Tự động dò tìm port trống nếu port cấu hình ban đầu đang bị chiếm dụng."""
    import socket

    check_hosts = [host]
    if "0.0.0.0" not in check_hosts:
        check_hosts.append("0.0.0.0")
    if "127.0.0.1" not in check_hosts:
        check_hosts.append("127.0.0.1")

    for p in range(start_port, start_port + max_attempts):
        is_free = True
        for h in check_hosts:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind((h, p))
                except OSError:
                    is_free = False
                    break
        if is_free:
            return p
    return start_port


def main():
    """Hàm khởi chạy ứng dụng web trực tiếp từ dòng lệnh."""
    config = load_config()
    web_cfg = config.get("web", {})
    host = web_cfg.get("host", "127.0.0.1")
    configured_port = int(web_cfg.get("port", 7860))
    share = web_cfg.get("share", False)
    inbrowser = web_cfg.get("inbrowser", True)

    # Tự động phát hiện xung đột port (ví dụ phiên bản cũ chưa đóng) và chọn port khả dụng
    active_port = find_available_port(start_port=configured_port, host=host)

    print("=" * 60)
    print("KHỞI CHẠY WEBSITE PHÂN LOẠI CHIM BẰNG CNN (GRADIO)")
    if active_port != configured_port:
        print(f"[CẢNH BÁO] Cổng {configured_port} đang bận (tiến trình web cũ hoặc ứng dụng khác đang chiếm).")
        print(f"[THÔNG BÁO] Đã tự động chuyển sang cổng mới khả dụng: http://127.0.0.1:{active_port}")
    else:
        print(f"Địa chỉ Local: http://127.0.0.1:{active_port}")
    print(f"Tự động chia sẻ link (share): {share}")
    print("=" * 60)

    demo = create_ui()
    try:
        demo.launch(
            server_name=host,
            server_port=active_port,
            share=share,
            inbrowser=inbrowser,
        )
    except OSError as e:
        print(f"[CẢNH BÁO] Lỗi khi bind cổng {active_port}: {e}")
        print("[THÔNG BÁO] Thử để Gradio tự động cấp phát cổng khả dụng...")
        demo.launch(
            server_name=host,
            share=share,
            inbrowser=inbrowser,
        )


if __name__ == "__main__":
    main()
