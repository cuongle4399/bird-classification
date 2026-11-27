"""
Script tự động sinh báo cáo khoa học hoàn chỉnh định dạng Word (.docx) và PDF (.pdf).
Tự động nạp số liệu thực nghiệm từ tables/ và figures/ nếu có.
"""

import argparse
import sys
from pathlib import Path

# Đảm bảo in tiếng Việt chuẩn trên Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


# Thêm src/ vào sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from bird_cnn.config import load_config
from bird_cnn.report import ReportGenerator, convert_docx_to_pdf
from bird_cnn.utils import ensure_dir


def main():
    parser = argparse.ArgumentParser(description="Sinh báo cáo khoa học Word và PDF")
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn file cấu hình YAML")
    parser.add_argument("--no-pdf", action="store_true", help="Không xuất file PDF")
    args = parser.parse_args()

    config = load_config(args.config)
    reports_dir = Path(config["paths"]["reports_dir"])
    ensure_dir(reports_dir)

    docx_path = reports_dir / "BaoCao_HocMay_CNN_Chim.docx"
    pdf_path = reports_dir / "BaoCao_HocMay_CNN_Chim.pdf"

    print("=" * 60)
    print("BẮT ĐẦU QUY TRÌNH TỰ ĐỘNG SINH BÁO CÁO KHOA HỌC")
    print(f"Đề tài: {config['project']['title']}")
    print(f"File đích: {docx_path}")
    print("=" * 60)

    # 1. Sinh file Word (.docx)
    gen = ReportGenerator(config=config)
    gen.generate(docx_path)

    # 2. Xuất sang PDF nếu không tắt
    if not args.no_pdf:
        convert_docx_to_pdf(docx_path=docx_path, pdf_path=pdf_path)

    print("\n" + "=" * 60)
    print("HOÀN TẤT SINH BÁO CÁO!")
    print(f"Word (.docx): {docx_path}")
    if pdf_path.exists():
        print(f"PDF (.pdf):   {pdf_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
