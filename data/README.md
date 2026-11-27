# Dữ liệu CUB-200-2011

Thư mục này chứa bộ dữ liệu Caltech-UCSD Birds-200-2011 (CUB-200-2011).

## 1. Tải dữ liệu tự động
Dự án cung cấp sẵn pipeline tự động tải dữ liệu từ trang chính thức của Caltech.
Chạy qua notebook Colab hoặc qua lệnh script:
```bash
python -c "from bird_cnn.dataset import download_and_extract_cub; download_and_extract_cub()"
```

## 2. Hướng dẫn tải thủ công (Khi mạng bị ngắt)
Nếu kết nối trực tiếp đến Caltech bị chậm hoặc lỗi timeout:
1. Truy cập trực tiếp liên kết chính thức:
   `https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1`
2. Hoặc trang chủ dataset:
   `https://www.vision.caltech.edu/datasets/cub_200_2011/`
3. Tải file `CUB_200_2011.tgz` (khoảng 1.15 GB) và đặt vào thư mục `data/`.
4. Giải nén vào thư mục `data/` để thu được thư mục con `data/CUB_200_2011/`.

## 3. Cấu trúc thư mục dữ liệu sau khi giải nén
```
data/
└── CUB_200_2011/
    ├── images/                      # Chứa 200 thư mục con tương ứng 200 loài chim
    ├── classes.txt                  # Ánh xạ class_id <-> class_name
    ├── images.txt                   # Danh sách image_id <-> file_path
    ├── image_class_labels.txt       # Nhãn class_id của từng image_id
    └── train_test_split.txt         # Phân chia train (1) và test (0) chính thức
```

