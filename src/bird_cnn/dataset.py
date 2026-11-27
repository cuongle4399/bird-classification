"""
Xử lý dữ liệu CUB-200-2011: Tải tự động, giải nén, kiểm tra metadata,
khảo sát các loài chim tương tự, phân chia tập dữ liệu và xây dựng DataLoader.
"""

import os
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from tqdm import tqdm

from .utils import ensure_dir, load_json, save_csv, save_json


class DownloadProgressBar(tqdm):
    """Thanh tiến trình tải file qua urllib."""
    def update_to(self, b: int = 1, bsize: int = 1, tsize: Optional[int] = None) -> None:
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_and_extract_cub(
    data_dir: Union[str, Path] = "data",
    download_url: str = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
    archive_name: str = "CUB_200_2011.tgz",
) -> Path:
    """
    Tải hoặc nạp tự động bộ dữ liệu CUB-200-2011 và giải nén.
    Hỗ trợ đa nguồn:
    1. Kiểm tra nếu thư mục CUB_200_2011 đã tồn tại và hợp lệ.
    2. Tự động quét file CUB_200_2011.tgz tải sẵn từ Colab / Google Drive / máy cục bộ.
    3. Tải tự động từ máy chủ Caltech nếu chưa có.
    """
    data_dir = Path(data_dir).resolve()
    ensure_dir(data_dir)

    target_extracted_dir = data_dir / "CUB_200_2011"
    images_dir = target_extracted_dir / "images"
    classes_file = target_extracted_dir / "classes.txt"

    # 1. Kiểm tra xem dữ liệu đã được giải nén đầy đủ tại data_dir chưa
    if images_dir.exists() and classes_file.exists():
        print(f"[Dataset] Dữ liệu CUB-200-2011 đã tồn tại và hợp lệ tại: {target_extracted_dir}")
        return target_extracted_dir

    # 2. Quét các thư mục dữ liệu lân cận nếu người dùng đã giải nén trước đó
    candidate_folders = [
        data_dir.parent / "Data" / "CUB_200_2011",
        data_dir.parent.parent / "Data" / "CUB_200_2011",
        Path("/content/CUB_200_2011"),
        Path("/content/drive/MyDrive/CUB_200_2011"),
        Path.cwd() / "Data" / "CUB_200_2011",
    ]
    for cand in candidate_folders:
        if (cand / "images").exists() and (cand / "classes.txt").exists():
            print(f"[Dataset] Phát hiện dữ liệu CUB_200_2011 có sẵn tại: {cand}")
            try:
                if not target_extracted_dir.exists():
                    target_extracted_dir.symlink_to(cand, target_is_directory=True)
                    print(f"[Dataset] Đã tạo liên kết nhanh: {target_extracted_dir} -> {cand}")
                    return target_extracted_dir
            except Exception:
                pass
            return cand

    archive_path = data_dir / archive_name

    # 3. Quét tệp nén CUB_200_2011.tgz nếu người dùng đã tải lên Colab hoặc máy tính
    candidate_archives = [
        archive_path,
        data_dir.parent / archive_name,
        data_dir.parent.parent / archive_name,
        Path("/content") / archive_name,
        Path("/content/drive/MyDrive") / archive_name,
        Path.cwd() / "Data" / archive_name,
        data_dir.parent / "Data" / archive_name,
        data_dir.parent.parent / "Data" / archive_name,
    ]
    found_archive = None
    for cand in candidate_archives:
        if cand.exists() and cand.is_file() and cand.stat().st_size > 100 * 1024 * 1024:
            found_archive = cand
            break

    if found_archive is not None:
        print(f"[Dataset] Tìm thấy tệp nén CUB_200_2011.tgz có sẵn tại: {found_archive} ({found_archive.stat().st_size / (1024*1024):.2f} MB)")
        archive_path = found_archive
    else:
        # 4. Tải file nếu chưa có
        print(f"[Dataset] Đang tải CUB-200-2011 từ nguồn: {download_url}")
        print("Kích thước tệp khoảng 1.15 GB, quá trình có thể mất vài phút tùy tốc độ mạng...")
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "*/*",
            }
            req = urllib.request.Request(download_url, headers=headers)
            with urllib.request.urlopen(req) as response:
                total_size = int(response.headers.get("Content-Length", 0))
                with open(archive_path, "wb") as f, tqdm(
                    total=total_size,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=archive_name,
                    miniters=1,
                ) as pbar:
                    while True:
                        chunk = response.read(1024 * 1024)  # 1MB mỗi chunk
                        if not chunk:
                            break
                        f.write(chunk)
                        pbar.update(len(chunk))
            print(f"[Dataset] Tải thành công tệp nén tại: {archive_path}")
        except Exception as e:
            if archive_path.exists():
                archive_path.unlink()  # Xóa tệp lỗi dở dang
            raise RuntimeError(
                f"[Dataset] Tải dữ liệu tự động thất bại: {e}\n"
                f"HƯỚNG DẪN TẢI THỦ CÔNG:\n"
                f"1. Tải trực tiếp file CUB_200_2011.tgz từ: {download_url}\n"
                f"2. Đặt file vào thư mục: {data_dir} (hoặc kéo thả vào Google Colab /content/)\n"
                f"3. Sau đó chạy lại chương trình để tự động giải nén."
            )

    # Giải nén
    print(f"[Dataset] Đang giải nén {archive_path.name} vào {data_dir}...")
    try:
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=str(data_dir))
        print(f"[Dataset] Giải nén thành công vào: {target_extracted_dir}")
    except Exception as e:
        raise RuntimeError(f"[Dataset] Lỗi khi giải nén tệp {archive_path}: {e}")

    # Xác thực cấu trúc sau giải nén
    if not classes_file.exists() or not images_dir.exists():
        raise FileNotFoundError(
            f"[Dataset] Cấu trúc dữ liệu sau giải nén không đúng hoặc thiếu file metadata.\n"
            f"Kỳ vọng tìm thấy {classes_file} và {images_dir}."
        )

    return target_extracted_dir


def load_cub_metadata(metadata_dir: Union[str, Path]) -> Dict[str, pd.DataFrame]:
    """
    Nạp và kiểm tra tính toàn vẹn của các tệp metadata chính thức:
    - classes.txt: <class_id> <class_name>
    - images.txt: <image_id> <filepath>
    - image_class_labels.txt: <image_id> <class_id>
    - train_test_split.txt: <image_id> <is_training_image>
    """
    metadata_dir = Path(metadata_dir).resolve()

    required_files = {
        "classes": metadata_dir / "classes.txt",
        "images": metadata_dir / "images.txt",
        "labels": metadata_dir / "image_class_labels.txt",
        "split": metadata_dir / "train_test_split.txt",
    }

    for name, filepath in required_files.items():
        if not filepath.exists():
            raise FileNotFoundError(
                f"[Dataset] Thiếu tệp metadata bắt buộc: {filepath.name} tại {metadata_dir}"
            )

    df_classes = pd.read_csv(
        required_files["classes"], sep=r"\s+", header=None, names=["class_id", "class_name"]
    )
    df_images = pd.read_csv(
        required_files["images"], sep=r"\s+", header=None, names=["image_id", "filepath"]
    )
    df_labels = pd.read_csv(
        required_files["labels"], sep=r"\s+", header=None, names=["image_id", "class_id"]
    )
    df_split = pd.read_csv(
        required_files["split"], sep=r"\s+", header=None, names=["image_id", "is_train"]
    )

    # Ghép bảng tổng hợp
    df_full = df_images.merge(df_labels, on="image_id").merge(df_split, on="image_id")
    df_full = df_full.merge(df_classes, on="class_id")

    return {
        "classes": df_classes,
        "images": df_images,
        "labels": df_labels,
        "split": df_split,
        "full": df_full,
    }


def survey_dataset(metadata_dir: Union[str, Path]) -> pd.DataFrame:
    """
    Khảo sát toàn bộ 200 loài chim trong CUB-200-2011:
    Thống kê tổng số ảnh, số ảnh train, số ảnh test của từng loài.
    """
    meta = load_cub_metadata(metadata_dir)
    df_full = meta["full"]

    summary = (
        df_full.groupby(["class_id", "class_name"])
        .agg(
            total_images=("image_id", "count"),
            train_images=("is_train", lambda x: (x == 1).sum()),
            test_images=("is_train", lambda x: (x == 0).sum()),
        )
        .reset_index()
    )
    return summary


def clean_bird_name(raw_name: str) -> str:
    """
    Làm sạch tên loài chim để hiển thị đẹp:
    Ví dụ: '161.Blue_winged_Warbler' -> 'Blue-winged Warbler'
    """
    name = raw_name
    if "." in name:
        name = name.split(".", 1)[1]
    name = name.replace("_", " ")
    return name


def select_similar_classes(
    selected_class_names: List[str],
    metadata_dir: Union[str, Path],
    images_dir: Union[str, Path],
    output_json_path: Optional[Union[str, Path]] = None,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Lựa chọn danh sách 5-10 lớp chim tương tự để tiến hành nghiên cứu.
    Ánh xạ nhãn liên tục từ 0 đến K-1.
    Tách tập train/val/test có kiểm soát và lưu lại cấu hình chi tiết vào file JSON.
    """
    meta = load_cub_metadata(metadata_dir)
    df_full = meta["full"]
    images_dir = Path(images_dir).resolve()

    # Hỗ trợ lựa chọn linh hoạt:
    # 1. "all" hoặc "all_200": Toàn bộ 200 loài trong CUB-200-2011 (11.788 ảnh)
    # 2. "all_warblers": Toàn bộ 25 loài chim họ Chích Wood-Warblers tương tự (1.490 ảnh)
    # 3. Danh sách các lớp cụ thể (ví dụ 6 loài tương tự)
    if isinstance(selected_class_names, str):
        if selected_class_names.lower() in ("all", "all_200", "full"):
            df_selected = df_full.copy()
        elif selected_class_names.lower() in ("all_warblers", "warblers"):
            df_selected = df_full[df_full["class_name"].str.contains("warbler", case=False, na=False)].copy()
        else:
            df_selected = df_full[df_full["class_name"] == selected_class_names].copy()
    elif isinstance(selected_class_names, (list, tuple, set)):
        first_item = str(list(selected_class_names)[0]).lower() if selected_class_names else ""
        if len(selected_class_names) == 1 and first_item in ("all", "all_200", "full"):
            df_selected = df_full.copy()
        elif len(selected_class_names) == 1 and first_item in ("all_warblers", "warblers"):
            df_selected = df_full[df_full["class_name"].str.contains("warbler", case=False, na=False)].copy()
        else:
            df_selected = df_full[df_full["class_name"].isin(selected_class_names)].copy()
    else:
        df_selected = df_full.copy()

    if df_selected.empty:
        raise ValueError(
            f"[Dataset] Không tìm thấy lớp nào trong danh sách cung cấp: {selected_class_names}."
        )

    found_classes = sorted(df_selected["class_name"].unique())
    if isinstance(selected_class_names, (list, tuple, set)) and not (len(selected_class_names) == 1 and str(list(selected_class_names)[0]).lower() in ("all", "all_200", "all_warblers", "warblers")):
        missing_classes = set(selected_class_names) - set(found_classes)
        if missing_classes:
            print(f"[Dataset Cảnh báo] Không tìm thấy một số lớp: {missing_classes}")

    # Tạo ánh xạ nhãn liên tục từ 0 -> K-1
    class_to_idx = {name: idx for idx, name in enumerate(found_classes)}
    idx_to_class = {idx: name for idx, name in enumerate(found_classes)}
    idx_to_display_name = {idx: clean_bird_name(name) for idx, name in enumerate(found_classes)}

    df_selected["label"] = df_selected["class_name"].map(class_to_idx)
    df_selected["full_path"] = df_selected["filepath"].apply(lambda p: str(images_dir / p))

    # Kiểm tra sự tồn tại của file ảnh
    missing_images = []
    for p in df_selected["full_path"]:
        if not Path(p).exists():
            missing_images.append(p)
    if missing_images:
        print(f"[Dataset Cảnh báo] Có {len(missing_images)} ảnh không tìm thấy trên đĩa!")

    # Tách train/test theo phân chia chính thức (train: is_train == 1, test: is_train == 0)
    df_official_train = df_selected[df_selected["is_train"] == 1].copy()
    df_official_test = df_selected[df_selected["is_train"] == 0].copy()

    # Từ tập train chính thức, chia tiếp thành Train và Validation có phân tầng (stratified)
    df_train, df_val = train_test_split(
        df_official_train,
        test_size=val_ratio,
        stratify=df_official_train["label"],
        random_state=seed,
    )

    # Thống kê số lượng từng lớp
    classes_info = []
    for idx, raw_name in idx_to_class.items():
        disp_name = idx_to_display_name[idx]
        train_count = int((df_train["label"] == idx).sum())
        val_count = int((df_val["label"] == idx).sum())
        test_count = int((df_official_test["label"] == idx).sum())
        classes_info.append({
            "internal_label": idx,
            "original_name": raw_name,
            "display_name": disp_name,
            "train_count": train_count,
            "val_count": val_count,
            "test_count": test_count,
            "total_count": train_count + val_count + test_count,
        })

    class_data = {
        "num_classes": len(found_classes),
        "classes": classes_info,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "idx_to_display_name": idx_to_display_name,
        "split_counts": {
            "train": len(df_train),
            "val": len(df_val),
            "test": len(df_official_test),
            "total": len(df_selected),
        },
        "val_ratio": val_ratio,
        "seed": seed,
    }

    if output_json_path:
        save_json(class_data, output_json_path)
        print(f"[Dataset] Đã lưu thông tin các lớp đã chọn vào: {output_json_path}")

    return {
        "class_info": class_data,
        "train_df": df_train.reset_index(drop=True),
        "val_df": df_val.reset_index(drop=True),
        "test_df": df_official_test.reset_index(drop=True),
    }


class CUBBirdDataset(Dataset):
    """
    PyTorch Dataset nạp ảnh các loài chim từ đường dẫn thực tế,
    chuyển đổi định dạng RGB và áp dụng transforms.
    """
    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[transforms.Compose] = None,
        return_path: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.return_path = return_path

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, str]]:
        row = self.df.iloc[idx]
        img_path = row["full_path"]
        label = int(row["label"])

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            # Nếu có ảnh bị lỗi, tạo ảnh đen giả lập để không làm gián đoạn batch
            print(f"[Dataset Lỗi] Không thể đọc ảnh {img_path}: {e}")
            image = Image.new("RGB", (128, 128), color=(0, 0, 0))

        if self.transform is not None:
            image = self.transform(image)

        if self.return_path:
            return image, label, img_path
        return image, label


def get_transforms(
    image_size: Tuple[int, int] = (128, 128),
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    use_augmentation: bool = True,
    rotation_degrees: int = 15,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Xây dựng transforms cho tập huấn luyện và tập kiểm thử/kiểm định.
    Chỉ tập huấn luyện mới được áp dụng Data Augmentation ngẫu nhiên khi use_augmentation=True.
    Tập validation và test tuyệt đối không áp dụng biến đổi ngẫu nhiên.
    """
    val_test_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=rotation_degrees),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    return train_transform, val_test_transform


def get_data_loaders(
    config: Dict[str, Any],
    selected_classes: Optional[List[str]] = None,
    use_augmentation: bool = True,
    batch_size: Optional[int] = None,
    save_manifests: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Tạo DataLoaders hoàn chỉnh cho Train, Validation và Test.
    """
    img_size = tuple(config["preprocessing"]["image_size"])
    mean = tuple(config["preprocessing"]["mean"])
    std = tuple(config["preprocessing"]["std"])
    val_ratio = config["preprocessing"].get("val_split_ratio", 0.20)
    seed = config["preprocessing"].get("random_seed", 42)

    if batch_size is None:
        batch_size = config["training"]["batch_size"]
    num_workers = config["training"].get("num_workers", 0)

    if selected_classes is None:
        selected_classes = config["data"]["default_classes"]

    metadata_dir = config["data"]["metadata_dir"]
    images_dir = config["data"]["images_dir"]
    selected_classes_path = config["data"].get("selected_classes_path")

    data_split = select_similar_classes(
        selected_class_names=selected_classes,
        metadata_dir=metadata_dir,
        images_dir=images_dir,
        output_json_path=selected_classes_path,
        val_ratio=val_ratio,
        seed=seed,
    )

    class_info = data_split["class_info"]
    train_df = data_split["train_df"]
    val_df = data_split["val_df"]
    test_df = data_split["test_df"]

    # Lưu lại danh sách mẫu để tái lập nếu cần
    if save_manifests and "paths" in config:
        tables_dir = Path(config["paths"]["tables_dir"])
        save_csv(train_df, tables_dir / "train_manifest.csv")
        save_csv(val_df, tables_dir / "val_manifest.csv")
        save_csv(test_df, tables_dir / "test_manifest.csv")

    train_tf, val_test_tf = get_transforms(
        image_size=img_size,
        mean=mean,
        std=std,
        use_augmentation=use_augmentation,
        rotation_degrees=config["augmentation"].get("rotation_degrees", 15),
    )

    train_dataset = CUBBirdDataset(train_df, transform=train_tf, return_path=True)
    val_dataset = CUBBirdDataset(val_df, transform=val_test_tf, return_path=True)
    test_dataset = CUBBirdDataset(test_df, transform=val_test_tf, return_path=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader, class_info

