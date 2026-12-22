"""Konstanta dan utilitas bersama untuk percobaan revisi DSI.

Semua jalur relatif terhadap akar repositori. Data hasil konversi notebook ada di dataset/raw (tidak diunggah),
daftar pembagian data di splits/, dan hasil di results/. Saat modul ini diimpor, direktori kerja dipindah ke akar
repositori, karena berkas daftar_*.txt memuat jalur gambar yang relatif terhadap akar repositori.
"""
from __future__ import annotations

import os
import random
import re
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]          # akar repositori
PROYEK = WORKSPACE
RAW_DIR = PROYEK / "dataset" / "raw"                      # hasil konversi notebook (dibaca saja)
EXT_DIR = PROYEK / "dataset" / "external"
CFG_LATIH = WORKSPACE / "configs" / "train_similar.yaml"     # hyperparameter yang sama dengan artikel
DATA_REVISI = WORKSPACE / "splits"
HASIL = WORKSPACE / "results"
os.chdir(WORKSPACE)

KELAS = ["gelas_plastik", "gelas_kaca"]
SUMBER = ["lvis", "rf_cups", "rf_plastic_cups_test", "rf_plastic_waste", "taco"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GROUP_RX = re.compile(r"^(.+?)_\d+$")                     # sama dengan GROUP_REGEX di notebook
BATAS_UKURAN = (32 ** 2, 96 ** 2)


def sumber_dari(nama: str) -> str:
    return Path(nama).stem.split("-", 1)[0]


def kelompok_roboflow(nama: str) -> str:
    stem = Path(nama).stem
    m = GROUP_RX.match(stem)
    return m.group(1) if m else stem


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def augmentasi():
    """Augmentasi Albumentations yang sama persis dengan notebook tahap 0 (hanya untuk data latih)."""
    import albumentations as A

    return [
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        A.RandomGamma(gamma_limit=(80, 120), p=0.2),
        A.CLAHE(clip_limit=(1, 3), p=0.1),
        A.PlanckianJitter(mode="blackbody", temperature_limit=(5000, 15000), p=0.2),
        A.RandomShadow(p=0.1),
        A.ToGray(p=0.05),
        A.GaussNoise(std_range=(0.02, 0.06), p=0.1),
        A.OneOf([A.MotionBlur(blur_limit=(3, 7)), A.Blur(blur_limit=(3, 5)), A.MedianBlur(blur_limit=(3, 5))], p=0.1),
        A.ImageCompression(quality_range=(50, 95), p=0.2),
    ]


def label_dari_gambar(img) -> Path:
    """dataset/raw/<sumber>/images/x.jpg -> dataset/raw/<sumber>/labels/x.txt (aman di Windows dan Linux)."""
    p = Path(img).as_posix()
    return Path("/labels/".join(p.rsplit("/images/", 1))).with_suffix(".txt")


def relatif(p) -> str:
    """Jalur relatif terhadap akar repositori, dengan garis miring maju."""
    return Path(os.path.relpath(Path(p).resolve(), WORKSPACE)).as_posix()


def workers_aman() -> int:
    return 2 if os.name == "nt" else 8
