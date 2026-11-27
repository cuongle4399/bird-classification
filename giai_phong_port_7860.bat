@echo off
chcp 65001 >nul
title Giai phong cong 7860
echo ========================================================
echo GIAI PHONG CONG MANG 7860 (DANG BI TIEN TRINH KHAC CHIEM)
echo ========================================================
echo.

set FOUND=0
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :7860 ^| findstr LISTENING') do (
    set FOUND=1
    echo [PHAT HIEN] Tien trinh PID %%a dang chiem cong 7860. Tien hanh tat...
    taskkill /F /PID %%a >nul 2>&1
)

if "%FOUND%"=="0" (
    echo [THONG BAO] Cong 7860 dang hoan toan trong sach, khong co tien trinh nao chiem.
) else (
    echo [THANH CONG] Da tat tien trinh chiem cong va giai phong cong 7860 thanh cong!
)

echo.
pause

