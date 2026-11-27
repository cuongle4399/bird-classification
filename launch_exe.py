"""
Entry point thực thi cho tệp .exe đóng gói bởi PyInstaller.
Bao gồm freeze_support cho Windows multiprocessing và cấu hình đường dẫn chuẩn.
"""
import multiprocessing
import os
import sys
from pathlib import Path

# Bắt buộc cho multiprocessing trên Windows khi đóng gói exe
multiprocessing.freeze_support()

if getattr(sys, "frozen", False):
    EXE_DIR = Path(sys.executable).resolve().parent
    BUNDLE_DIR = Path(sys._MEIPASS) if hasattr(sys, "_MEIPASS") else EXE_DIR
    os.environ["BIRD_CNN_ROOT"] = str(EXE_DIR)
    sys.path.insert(0, str(BUNDLE_DIR))
    sys.path.insert(0, str(BUNDLE_DIR / "src"))
    sys.path.insert(0, str(EXE_DIR))
    sys.path.insert(0, str(EXE_DIR / "src"))
else:
    PROJECT_ROOT = Path(__file__).resolve().parent
    os.environ["BIRD_CNN_ROOT"] = str(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from web.app import main

if __name__ == "__main__":
    main()

