@echo off
chcp 65001 >nul
title He Thong Nhan Dang 200 Loai Chim - CNN Web App
echo ========================================================
echo KHOI DONG HE THONG NHAN DANG 200 LOAI CHIM (CNN PYTORCH)
echo ========================================================
cd /d "%~dp0"

echo [1/2] Kiem tra thu vien phu thuoc...
python -m pip install -q gradio torch torchvision pandas Pillow matplotlib

echo [2/2] Dang khoi dong Web Server...
python web/app.py
pause

