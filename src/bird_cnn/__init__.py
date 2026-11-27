"""
Package bird_cnn: Nghiên cứu CNN trong phân loại các loài chim tương tự
Học máy - Trường Đại học
"""

__version__ = "1.0.0"
__author__ = "Hoc May Research Team"

from .config import load_config, get_project_root
from .dataset import (
    download_and_extract_cub,
    load_cub_metadata,
    select_similar_classes,
    get_data_loaders,
    CUBBirdDataset,
)
from .models import build_model, CNNBaseline, CNNDeeper, count_parameters
from .train import train_model
from .evaluate import evaluate_model
from .predictor import BirdPredictor

__all__ = [
    "load_config",
    "get_project_root",
    "download_and_extract_cub",
    "load_cub_metadata",
    "select_similar_classes",
    "get_data_loaders",
    "CUBBirdDataset",
    "build_model",
    "CNNBaseline",
    "CNNDeeper",
    "count_parameters",
    "train_model",
    "evaluate_model",
    "BirdPredictor",
]

