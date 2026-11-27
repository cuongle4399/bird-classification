# 🦅 BÀI TẬP LỚN MÔN HỌC MÁY - BIRD CLASSIFICATION (CNN PYTORCH)
## Đề tài: “Nghiên cứu CNN trong phân loại các loài chim tương tự”

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1PHYD1HU0nq5P4hw4lFKnr5Zpsgb0N7GS?usp=sharing)
[![Dataset](https://img.shields.io/badge/Dataset-CUB--200--2011-blue.svg)](https://data.caltech.edu/records/65de6-vp158)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-Web%20UI-orange.svg)](https://gradio.app/)

> 🔗 **LIÊN KẾT QUAN TRỌNG:**
> - 🚀 **Google Colab Notebook (Train trực tiếp trên GPU T4):** [Mở trên Google Colab](https://colab.research.google.com/drive/1PHYD1HU0nq5P4hw4lFKnr5Zpsgb0N7GS?usp=sharing)
> - 📦 **Bộ dữ liệu CUB-200-2011 (Caltech):** [Tải trực tiếp CUB_200_2011.tgz (1.15 GB)](https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1)
> - 🌐 **Trang chủ bộ dữ liệu:** [Caltech-UCSD Birds-200-2011 Official Record](https://data.caltech.edu/records/65de6-vp158)
> - 💻 **GitHub Repository:** [https://github.com/cuongle4399/bird-classification](https://github.com/cuongle4399/bird-classification)

---

## 📖 MỤC LỤC
1. [Giới thiệu dự án](#1-giới-thiệu-dự-án)
2. [Cấu trúc thư mục dự án](#2-cấu-trúc-thư-mục-dự-án)
3. [Hướng dẫn chuẩn bị và cài đặt](#3-hướng-dẫn-chuẩn-bị-và-cài-đặt)
4. [Hướng dẫn huấn luyện trên Google Colab](#4-hướng-dẫn-huấn-luyện-trên-google-colab)
5. [Hướng dẫn chạy Website thử nghiệm (Gradio)](#5-hướng-dẫn-chạy-website-thử-nghiệm-gradio)
6. [Hướng dẫn tự động sinh Báo cáo khoa học Word & PDF](#6-hướng-dẫn-tự-động-sinh-báo-cáo-khoa-học-word--pdf)
7. [Các thí nghiệm có kiểm soát](#7-các-thí-nghiệm-có-kiểm-soát)
8. [Hướng dẫn xử lý các lỗi thường gặp (Troubleshooting)](#8-hướng-dẫn-xử-lý-các-lỗi-thường-gặp-troubleshooting)

---

## 1. GIỚI THIỆU DỰ ÁN

Bài toán **Phân loại ảnh phân giải mịn (Fine-Grained Visual Categorization - FGVC)** đối với các loài chim có ngoại hình tương đồng là một trong những thử thách kinh điển của ngành Thị giác máy tính.

Khác với phân loại thô (ví dụ: Chó vs Mèo), các loài chim trong cùng một họ sinh học (như họ Chích - Wood-Warblers) sở hữu cấu trúc giải phẫu, dáng đứng và màu sắc chủ đạo gần như trùng khớp, chỉ khác nhau ở các chi tiết cục bộ rất nhỏ (vạch sọc vùng mắt, vệt lông hông, đốm họng).

### Điểm nổi bật của dự án:
- **Tự xây dựng CNN từ đầu (From Scratch):** Hoàn toàn không sử dụng mô hình có sẵn trọng số nạp trước (Pretrained weights) làm mô hình chính, phản ánh trung thực năng lực học đặc trưng thị giác từ dữ liệu.
- **Thí nghiệm đối chứng khoa học:**
  - So sánh trực diện giữa hai kiến trúc: **CNN A (Baseline 4 khối)** và **CNN B (Deeper đa tầng tích chập)**.
  - Phân tích cắt bỏ (Ablation study) tác động của kỹ thuật **Data Augmentation** trong việc khắc phục hiện tượng quá khớp (Overfitting).
- **Sản phẩm hoàn chỉnh:**
  - File Notebook `.ipynb` thực thi mượt mà trên Google Colab có GPU tăng tốc.
  - Ứng dụng Web tương tác bằng **Gradio** chạy được trên cả CPU (máy cá nhân) lẫn GPU.
  - Module tự động sinh **Báo cáo khoa học Word (.docx) và PDF (.pdf)** chuẩn 15–25 trang với số liệu và biểu đồ thực nghiệm.

---

## 2. CẤU TRÚC THƯ MỤC DỰ ÁN

```
bird-cnn-project/
│
├── README.md                          # Tài liệu hướng dẫn sử dụng chi tiết (tiếng Việt)
├── requirements.txt                   # Danh sách thư viện phụ thuộc toàn dự án
├── .gitignore                         # Cấu hình bỏ qua dữ liệu lớn và file tạm
│
├── config/
│   └── config.yaml                    # Cấu hình tập trung (paths, hyperparameters, experiments)
│
├── src/
│   └── bird_cnn/                      # Package mã nguồn cốt lõi
│       ├── __init__.py                # Khai báo package và export API
│       ├── config.py                  # Trình nạp và giải quyết đường dẫn tự động
│       ├── dataset.py                 # Tải CUB-200-2011, tiền xử lý, phân tầng và DataLoader
│       ├── models.py                  # Kiến trúc CNN A (Baseline) và CNN B (Deeper)
│       ├── train.py                   # Vòng lặp huấn luyện, Early Stopping, Checkpoints
│       ├── evaluate.py                # Đánh giá tập test, lập bảng chỉ số, phân tích lỗi
│       ├── metrics.py                 # Tính Accuracy, Macro-F1, độ trễ và thông lượng
│       ├── experiment.py              # Điều phối chuỗi thí nghiệm có kiểm soát
│       ├── visualization.py           # Vẽ biểu đồ Loss, Accuracy, Confusion Matrix, Error cases
│       ├── predictor.py               # Module suy luận phân loại ảnh chim cho Web/App
│       ├── report.py                  # Tự động xuất báo cáo khoa học Word (.docx) và PDF (.pdf)
│       └── utils.py                   # Quản lý seed, logging, lưu/đọc JSON/CSV, định dạng
│
├── notebooks/
│   └── Bird_CNN_Colab.ipynb           # Notebook Colab điều phối 15 bước từ A-Z
│
├── scripts/
│   ├── train_all.py                   # Script chạy toàn bộ chuỗi thí nghiệm từ Terminal
│   ├── evaluate_all.py                # Script đánh giá toàn bộ checkpoint trên tập Test
│   ├── generate_report.py             # Script sinh báo cáo khoa học Word và PDF
│   └── export_model.py                # Script đóng gói mô hình tốt nhất để triển khai
│
├── web/
│   ├── app.py                         # Giao diện Website Gradio (3 tab chức năng)
│   ├── model_loader.py                # Nạp và quản lý bộ nhớ đệm checkpoint
│   ├── predictor.py                   # Adapter xử lý suy luận cho Web
│   ├── requirements-web.txt           # Thư viện tối giản cho Website
│   └── README.md                      # Hướng dẫn chạy Web chi tiết
│
├── artifacts/                         # Thư mục lưu checkpoint đóng gói và metadata
├── data/                              # Thư mục lưu trữ bộ dữ liệu CUB-200-2011
│
├── outputs/                           # Toàn bộ kết quả thực nghiệm tự động lưu tại đây
│   ├── checkpoints/                   # Lưu trữ các file trọng số (*_best.pt, *_last.pt)
│   ├── logs/                          # Nhật ký huấn luyện và đánh giá
│   ├── tables/                        # Bảng số liệu CSV (results_summary.csv, classification_report)
│   ├── predictions/                   # Bảng chi tiết dự đoán từng ảnh (predictions.csv)
│   ├── figures/                       # Biểu đồ PNG (Loss, Accuracy, Confusion Matrix, Error cases)
│   └── reports/                       # Báo cáo đầu ra: BaoCao_HocMay_CNN_Chim.docx và .pdf
│
└── tests/                             # Bộ kiểm thử Unit Test & Smoke Test
    ├── test_dataset.py                # Test nạp dữ liệu, kiểm tra nhãn và transforms
    ├── test_models.py                 # Test forward/backward pass, kích thước tensor, đếm tham số
    └── test_predictor.py              # Test suy luận Top-K với checkpoint
```

---

## 3. HƯỚNG DẪN CHUẨN BỊ VÀ CÀI ĐẶT

### A. Chuẩn bị môi trường máy cá nhân (Windows / Linux / macOS)
1. **Cài đặt Python:** Cài đặt Python 3.10, 3.11 hoặc 3.12 từ trang chủ [python.org](https://www.python.org/).
2. **Giải nén dự án:** Giải nén file `bird-cnn-project.zip` vào một thư mục làm việc, ví dụ: `D:/bird-cnn-project`.
3. **Mở cửa sổ dòng lệnh (Terminal / PowerShell):** Chuyển đến thư mục dự án:
   ```bash
   cd bird-cnn-project
   ```
4. **Tạo môi trường ảo (Khuyến khích):**
   - Trên Windows:
     ```powershell
     python -m venv venv
     .\venv\Scripts\activate
     ```
   - Trên Linux/macOS:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```
5. **Cài đặt các thư viện phụ thuộc:**
   ```bash
   pip install -r requirements.txt
   ```
6. **Chạy kiểm thử nhanh (Smoke Test):**
   ```bash
   python -m pytest tests -v
   ```
   *Kết quả kỳ vọng: 8 tests passed trong vòng vài giây.*

---

## 4. HƯỚNG DẪN HUẤN LUYỆN TRÊN GOOGLE COLAB

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1PHYD1HU0nq5P4hw4lFKnr5Zpsgb0N7GS?usp=sharing)

> 🔗 **Đường dẫn trực tiếp:** [Mở Notebook trên Google Colab](https://colab.research.google.com/drive/1PHYD1HU0nq5P4hw4lFKnr5Zpsgb0N7GS?usp=sharing)  
> Google Colab cung cấp GPU miễn phí (Tesla T4), là môi trường lý tưởng nhất để huấn luyện các mô hình CNN trong đồ án này.

### Các bước thực hiện:
1. **Truy cập nhanh:** Nhấp vào đường dẫn [Google Colab](https://colab.research.google.com/drive/1PHYD1HU0nq5P4hw4lFKnr5Zpsgb0N7GS?usp=sharing) ở trên để mở ngay notebook đã được cấu hình sẵn.
2. **Nạp thủ công (tùy chọn):** Mở [colab.research.google.com](https://colab.research.google.com/), chọn tab **Upload** và tải lên tệp `Bird_CNN_Colab.ipynb`.
3. **Bật GPU tăng tốc:**
   - Trên thanh menu của Colab, chọn **Runtime** -> **Change runtime type**.
   - Tại mục **Hardware accelerator**, chọn **T4 GPU** (hoặc GPU bất kỳ có sẵn) và bấm **Save**.
4. **Upload mã nguồn dự án:**
   - Bấm vào biểu tượng **Thư mục (Files)** ở thanh công cụ bên trái giao diện Colab.
   - Nhấn nút Upload và chọn tệp **`bird-cnn-project.zip`** từ máy tính của bạn.
   - Quá trình upload sẽ hoàn tất sau khoảng 10-20 giây.
5. **Chạy tuần tự các Cell trong Notebook:**
   - **Cell 1 & 2:** Kiểm tra môi trường GPU và tự động giải nén `bird-cnn-project.zip` vào `/content/`.
   - **Cell 3 & 4:** Thiết lập `PROJECT_ROOT`, cài đặt thư viện và kiểm tra import các module từ `src/bird_cnn`.
   - **Cell 5 & 6:** Tải tự động bộ dữ liệu CUB-200-2011 chính thức (1.15 GB) từ Caltech và giải nén vào `data/`.
   - **Cell 7:** Khảo sát tập dữ liệu và lọc 6 loài chim họ Chích (Wood-Warblers) có ngoại hình tương đồng cao.
   - **Cell 8:** Chạy Smoke Test kiểm tra forward/backward pass trên 2 mô hình CNN A và CNN B.
   - **Cell 9, 10, 11:** Chạy huấn luyện 3 thí nghiệm có kiểm soát:
     - *Thí nghiệm 1:* CNN A (Baseline) với Data Augmentation (~5-7 phút trên GPU T4).
     - *Thí nghiệm 2:* CNN B (Deeper) với Data Augmentation (~7-9 phút trên GPU T4).
     - *Thí nghiệm 3:* CNN A (Baseline) không dùng Data Augmentation (~5 phút).
   - **Cell 12 & 13:** Tổng hợp kết quả, cập nhật `results_summary.csv` và trực quan hóa ma trận nhầm lẫn cùng các mẫu đoán sai.
   - **Cell 14:** Tự động xuất **Báo cáo khoa học Word (.docx) và PDF (.pdf)** có gắn kèm các biểu đồ và bảng số liệu thực tế vừa chạy.
   - **Cell 15:** Khởi chạy Website Gradio trực tiếp ngay trong giao diện Colab (hoặc qua link public tạm thời).
   - **Cell 16:** Tự động nén toàn bộ thư mục `outputs/` (chứa các checkpoint `.pt`, bảng CSV, đồ thị PNG và báo cáo) thành file `bird_cnn_outputs.zip` và tự động tải về máy tính của bạn!

---

## 5. HƯỚNG DẪN CHẠY WEBSITE THỬ NGHIỆM (GRADIO)

Website được thiết kế để sử dụng **trọng số thực tế (checkpoint)** đã huấn luyện, cho phép người dùng thử nghiệm ảnh tùy ý, xem Top-5 độ tin cậy và đối chứng hai mô hình song song.

### Cách chạy trên máy tính cá nhân (Windows / Linux):
1. Đảm bảo bạn đã có ít nhất một file checkpoint (ví dụ: `exp1_cnn_a_aug_best.pt`) trong thư mục:
   ```
   bird-cnn-project/outputs/checkpoints/
   ```
   *(Nếu bạn vừa huấn luyện trên Colab, giải nén file `bird_cnn_outputs.zip` tải về và đặt thư mục `checkpoints/` vào `outputs/`)*.
2. Mở Terminal / PowerShell tại thư mục `bird-cnn-project` và gõ:
   ```bash
   python web/app.py
   ```
3. Mở trình duyệt web và truy cập địa chỉ:
   ```
   http://127.0.0.1:7860
   ```
4. **Trải nghiệm 3 tính năng chính:**
   - **Tab 1 - Phân loại ảnh:** Tải ảnh một chú chim lên, nhấn "🚀 Phân loại ngay", xem kết quả tên loài, độ tin cậy % và thanh xác suất Top-5.
   - **Tab 2 - Kết quả thực nghiệm:** Xem bảng số liệu độ chính xác, Macro-F1 và duyệt xem các biểu đồ huấn luyện, ma trận nhầm lẫn.
   - **Tab 3 - So sánh đối chứng mô hình:** Chọn hai mô hình (CNN A vs CNN B), tải 1 ảnh và bấm so sánh song song trên cùng một màn hình!

> **Lưu ý:** Website hoàn toàn chạy được trên **CPU** máy tính thông thường, không đòi hỏi card đồ họa rời và không cần tải lại bộ dataset CUB-200-2011.

---

## 6. HƯỚNG DẪN TỰ ĐỘNG SINH BÁO CÁO KHOA HỌC WORD & PDF

Hệ thống tích hợp sẵn module sinh báo cáo chuẩn học thuật:
- **Tên file:** `BaoCao_HocMay_CNN_Chim.docx` và `BaoCao_HocMay_CNN_Chim.pdf`
- **Vị trí lưu:** `outputs/reports/`
- **Định dạng:** Khổ giấy A4 chuẩn, font Times New Roman, cỡ chữ 13pt, dãn dòng 1.3, lề trái 3cm, căn đều (Justified), đầy đủ trang bìa, mục lục, bảng biểu có viền màu sang trọng, chú thích hình ảnh và công thức toán học.

### Cách tạo lại báo cáo từ Terminal:
```bash
python scripts/generate_report.py
```
- Nếu máy tính đã cài Microsoft Word, script sẽ tự động tạo cả file `.docx` và chuyển đổi trực tiếp sang `.pdf`.
- Khi đã có kết quả huấn luyện trong `outputs/tables/` và `outputs/figures/`, báo cáo sẽ tự động nạp bảng số liệu thực nghiệm, đường cong Loss/Acc, ma trận nhầm lẫn và biểu đồ các ca phân loại sai vào các chương tương ứng!

---

## 7. CÁC THÍ NGHIỆM CÓ KIỂM SOÁT

Đề tài thiết kế 3 thí nghiệm đối chứng chặt chẽ theo phương pháp luận khoa học:

| Tên Thí nghiệm | ID Thí nghiệm | Kiến trúc | Data Augmentation | Mục đích nghiên cứu |
| :--- | :--- | :--- | :---: | :--- |
| **Thí nghiệm 1** | `exp1_cnn_a_aug` | **CNN A (Baseline)** | **CÓ** | Thiết lập mô hình cơ sở với 4 khối tích chập Conv-BN-ReLU-MaxPool, Global Avg Pooling và Dropout. |
| **Thí nghiệm 2** | `exp2_cnn_b_aug` | **CNN B (Deeper)** | **CÓ** | Khảo sát ảnh hưởng của việc tăng độ sâu (8 lớp Conv gom thành 4 stage kép, thêm tầng Dense trung gian). |
| **Thí nghiệm 3** | `exp3_cnn_a_no_aug` | **CNN A (Baseline)** | **KHÔNG** | Thí nghiệm cắt bỏ (Ablation study): Đánh giá định lượng vai trò của Data Augmentation trong việc ngăn chặn hiện tượng quá khớp (Overfitting). |

Mọi điều kiện ngoại cảnh (hạt giống ngẫu nhiên `seed = 42`, kích thước ảnh `128x128`, bộ tối ưu `Adam lr = 0.001`, hàm mất mát `CrossEntropyLoss`, batch size `32`) đều được giữ nguyên 100% giữa các thí nghiệm.

---

## 8. HƯỚNG DẪN XỬ LÝ CÁC LỖI THƯỜNG GẶP (TROUBLESHOOTING)

Trong quá trình thực hiện, sinh viên có thể gặp một số tình huống kỹ thuật. Dưới đây là nguyên nhân và giải pháp khắc phục cụ thể:

### 1. Lỗi `ModuleNotFoundError: No module named 'bird_cnn'`
- **Nguyên nhân:** Python chưa nhận diện được thư mục `src/` trong đường dẫn tìm kiếm `sys.path`.
- **Cách khắc phục:** 
  - Trong script hoặc notebook, thêm đoạn mã định vị đường dẫn gốc:
    ```python
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path("src").resolve()))
    ```
  - Hoặc thiết lập biến môi trường trước khi chạy: `$env:PYTHONPATH="src"` (Windows) hoặc `export PYTHONPATH=src` (Linux).

### 2. Lỗi `UnicodeEncodeError: 'charmap' codec can't encode character...` trên Windows
- **Nguyên nhân:** Console dòng lệnh mặc định của Windows (Command Prompt / PowerShell) sử dụng bảng mã `cp1252` thay vì `UTF-8` khi in các ký tự tiếng Việt có dấu.
- **Cách khắc phục:** Chạy lệnh sau trong PowerShell trước khi thực thi script:
  ```powershell
  $env:PYTHONUTF8 = "1"
  chcp 65001
  ```

### 3. Tải bộ dữ liệu CUB-200-2011 tự động thất bại (Network Timeout / Connection Dropped)
- **Nguyên nhân:** Máy chủ trường Đại học Caltech đôi khi bị nghẽn mạng đối với các kết nối quốc tế từ Việt Nam.
- **Cách khắc phục:** 
  1. Dùng trình duyệt truy cập liên kết dự phòng: `https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1`.
  2. Tải tệp `CUB_200_2011.tgz` về máy.
  3. Đặt tệp trực tiếp vào thư mục `bird-cnn-project/data/`.
  4. Chạy lại script hoặc notebook, chương trình sẽ tự động phát hiện file đã có và chỉ thực hiện giải nén mà không tải lại.

### 4. Lỗi `CUDA Out of Memory` (Hết bộ nhớ VRAM GPU)
- **Nguyên nhân:** Bộ nhớ GPU bị chiếm dụng bởi các tiến trình khác hoặc do `batch_size` quá lớn.
- **Cách khắc phục:**
  - Mở file `config/config.yaml`, tìm mục `training.batch_size` và giảm từ `32` xuống `16` hoặc `8`.
  - Trên Colab, chọn menu **Runtime** -> **Restart session** để giải phóng hoàn toàn bộ nhớ cache của GPU.

### 5. Website Gradio báo "Chưa tìm thấy checkpoint phù hợp"
- **Nguyên nhân:** Thư mục `outputs/checkpoints/` chưa có file trọng số `.pt` nào hoặc tên file không đúng định dạng.
- **Cách khắc phục:** Chạy script huấn luyện `python scripts/train_all.py` (hoặc tải các file checkpoint từ Colab về và dán vào đúng thư mục `outputs/checkpoints/`).

### 6. Không xuất được file PDF từ file Word (`convert_docx_to_pdf`)
- **Nguyên nhân:** Máy tính chưa cài đặt phần mềm Microsoft Word (yêu cầu để thư viện `docx2pdf` tương tác qua COM Automation trên Windows), hoặc môi trường Linux trên Colab chưa có LibreOffice.
- **Cách khắc phục:** 
  - File Word `BaoCao_HocMay_CNN_Chim.docx` luôn được tạo ra nguyên vẹn và hoàn chỉnh.
  - Bạn chỉ cần mở file `.docx` trong Microsoft Word hoặc Google Docs, chọn **File -> Save As -> Chọn định dạng PDF** là xong.

---
**Chúc các bạn thực hiện thành công bài tập lớn và đạt kết quả nghiên cứu xuất sắc!** 🎓

