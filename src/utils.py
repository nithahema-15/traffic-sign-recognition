import os
import shutil
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLIT_DIR = DATA_DIR / "split"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".webp"}


def ensure_dirs():
    for path in [DATA_DIR, RAW_DIR, SPLIT_DIR, MODELS_DIR, REPORTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def split_dataset():
    ensure_dirs()

    train_dir = SPLIT_DIR / "train"
    val_dir = SPLIT_DIR / "validation"
    test_dir = SPLIT_DIR / "test"

    if train_dir.exists() and any(train_dir.rglob("*")):
        print("Dataset already split")
        return

    if SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    class_dirs = [p for p in RAW_DIR.iterdir() if p.is_dir()]

    for class_dir in class_dirs:
        images = [p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]

        random.shuffle(images)

        total = len(images)
        train_split = int(total * 0.8)
        val_split = int(total * 0.9)

        train_images = images[:train_split]
        val_images = images[train_split:val_split]
        test_images = images[val_split:]

        (train_dir / class_dir.name).mkdir(parents=True, exist_ok=True)
        (val_dir / class_dir.name).mkdir(parents=True, exist_ok=True)
        (test_dir / class_dir.name).mkdir(parents=True, exist_ok=True)

        for img in train_images:
            shutil.copy(img, train_dir / class_dir.name / img.name)

        for img in val_images:
            shutil.copy(img, val_dir / class_dir.name / img.name)

        for img in test_images:
            shutil.copy(img, test_dir / class_dir.name / img.name)

    print("Dataset split complete")


def get_paths():
    ensure_dirs()
    return {
        "train": SPLIT_DIR / "train",
        "validation": SPLIT_DIR / "validation",
        "test": SPLIT_DIR / "test",
        "models": MODELS_DIR,
        "reports": REPORTS_DIR
    }