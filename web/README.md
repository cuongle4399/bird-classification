# Hướng dẫn Chạy Website Thử nghiệm (Gradio)

Thư mục này chứa toàn bộ mã nguồn của Website thử nghiệm phân loại ảnh các loài chim tương tự bằng Gradio.
Hệ thống sử dụng các mô hình checkpoint thực tế đã được huấn luyện, hỗ trợ chạy mượt mà trên **cả CPU lẫn GPU**.

---

## 1. Yêu cầu hệ thống
- Python 3.9 - 3.12.
- Không bắt buộc GPU (CPU hoàn toàn đủ khả năng suy luận thời gian thực với độ trễ < 25ms/ảnh).
- Không yêu cầu tải toàn bộ bộ dữ liệu CUB-200-2011 để chạy website; chỉ cần tệp checkpoint (`.pt`).

---

## 2. Cài đặt môi trường

Mở Terminal / PowerShell tại thư mục gốc của dự án (`bird-cnn-project`):

### Bước 1: Tạo và kích hoạt môi trường ảo (Khuyến nghị)
- **Trên Windows:**
  ```powershell
  python -m venv venv
  .\venv\Scripts\activate
  ```
- **Trên Linux / macOS:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### Bước 2: Cài đặt các thư viện phụ thuộc
```bash
pip install -r web/requirements-web.txt
```

---

## 3. Chuẩn bị Checkpoint mô hình

Website tự động quét các file checkpoint có đuôi `.pt` trong thư mục:
```
outputs/checkpoints/
```

- Nếu bạn đã huấn luyện trên Google Colab, hãy tải các file `exp1_cnn_a_aug_best.pt`, `exp2_cnn_b_aug_best.pt` về máy tính và đặt vào thư mục `outputs/checkpoints/`.
- Nếu chưa có checkpoint, website vẫn khởi chạy bình thường và hiển thị hướng dẫn người dùng huấn luyện hoặc nạp checkpoint vào thư mục.

---

## 4. Khởi chạy Website

- **Cách 1 (Chạy ngay bằng EXE - KHÔNG CẦN CÀI PYTHON HAY THƯ VIỆN):** 
  Nhấp đúp chuột vào tệp `Chay_App_Web_EXE.bat` hoặc vào thư mục `App_Exe_Standalone` nhấp đúp file **`App_Phan_Loai_Chim.exe`**. 
  Hệ thống đã được đóng gói toàn diện: tự động kích hoạt engine PyTorch, mở server và tự bật trình duyệt web.
- **Cách 2 (Chạy qua file Batch):** Nhấp đúp chuột vào tệp `run_web.bat`. Ứng dụng sẽ tự động kiểm tra thư viện và bật trình duyệt.
- **Cách 3 (Dòng lệnh):** Từ thư mục `bird-cnn-project`, chạy lệnh:
```bash
python web/app.py
```

Sau khi chạy, giao diện dòng lệnh sẽ xuất hiện thông báo:
```
Running on local URL:  http://127.0.0.1:7860
```
Mở trình duyệt web và truy cập vào địa chỉ: **`http://127.0.0.1:7860`**

> **Cơ chế tự động khắc phục xung đột cổng mạng (WinError 10048):**
> - Website được tích hợp tính năng **tự động phát hiện cổng bận**. Nếu cổng `7860` đang được dùng bởi một phiên làm việc cũ hoặc ứng dụng khác, hệ thống sẽ tự động chuyển mượt mà sang cổng trống tiếp theo (`7861`, `7862`,...) mà không gây văng ứng dụng.
> - Ngoài ra, nếu bạn muốn đóng triệt để các tiến trình cũ đang chiếm cổng `7860`, chỉ cần nhấp đúp vào tệp `giai_phong_port_7860.bat`.

---

## 5. Hướng dẫn sử dụng các tính năng

### Tab 1: 🔍 Phân loại ảnh chim
1. Chọn checkpoint mô hình cần dùng từ danh sách dropdown.
2. Nhấn vào khung ảnh hoặc kéo thả ảnh chim (định dạng JPG, JPEG, PNG, WEBP).
3. Nhấn **"🚀 Phân loại ngay"**.
4. Xem kết quả loài chim được dự đoán, tỷ lệ % tin cậy, và biểu đồ thanh xác suất Top-5 loài có khả năng cao nhất.

### Tab 2: 📊 Kết quả thực nghiệm
- Xem bảng tổng hợp các chỉ số định lượng: Test Accuracy, Macro Precision, Recall, F1-score, thời gian suy luận và số lượng tham số.
- Chọn và xem trực tiếp các biểu đồ huấn luyện (Loss, Accuracy qua các Epochs), ma trận nhầm lẫn (Confusion Matrix) và phân tích các mẫu dự đoán sai thực tế.

### Tab 3: ⚖️ So sánh đối chứng mô hình
- Chọn 2 checkpoint khác nhau (ví dụ: CNN A Baseline và CNN B Deeper).
- Tải lên một hình ảnh kiểm thử.
- Nhấn **"⚡ So sánh ngay"** để xem song song kết quả dự đoán, độ tin cậy và sự khác biệt về số lượng tham số giữa hai kiến trúc.

