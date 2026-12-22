"""Aplikasi demo: Deteksi Objek Sampah Serupa antara Gelas Plastik dan Gelas Kaca Menggunakan YOLO26.

Alur aplikasi mengikuti cara kerja yang dijelaskan di artikel:
  1. Masukan   : gambar unggahan atau tangkapan webcam.
  2. YOLO26s   : gambar diubah ke 960 piksel, lalu backbone, neck, dan head bekerja dalam satu kali proses.
  3. Keluaran  : kotak, label bahan (gelas plastik / gelas kaca), dan tingkat keyakinan (confidence).

Batasan (sama dengan Pembatasan Masalah):
  - hanya dua kelas: gelas plastik dan gelas kaca;
  - masukan hanya gambar unggahan atau webcam;
  - keluaran hanya kotak, label, dan confidence; tidak ada pemilahan fisik;
  - hanya untuk demonstrasi di komputer lokal.

Jalankan dari folder proyek:
    streamlit run app.py
"""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "results/runs/y26s_b0/weights/best.pt"   # YOLO26s benih 0 (model utama artikel)
UKURAN_MASUKAN = 960          # sama dengan ukuran gambar saat pelatihan
CONF_BAWAAN = 0.25            # sama dengan ambang evaluasi di laporan
MAKS_KOTAK = 300              # batas keluaran head YOLO26
# Urutan wajib sama dengan ID kelas model: 0 = gelas_plastik, 1 = gelas_kaca
KELAS = ["Gelas plastik", "Gelas kaca"]
WARNA_BGR = [(0, 140, 255), (255, 90, 0)]     # oranye = plastik, biru = kaca
WARNA_HEX = ["#FF8C00", "#005AFF"]
TIPE_GAMBAR = ["jpg", "jpeg", "png", "bmp", "webp"]


# ------------------------------------------------------------------ model dan deteksi
@st.cache_resource(show_spinner="Memuat model YOLO26s...")
def muat_model() -> YOLO:
    return YOLO(str(MODEL_PATH))


def deteksi(img_bgr: np.ndarray, conf: float) -> tuple[list, float]:
    """Satu kali proses YOLO26s. Mengembalikan daftar (kelas, [x1, y1, x2, y2], confidence) dan waktu (ms)."""
    hasil = muat_model().predict(img_bgr, imgsz=UKURAN_MASUKAN, conf=conf, max_det=MAKS_KOTAK, verbose=False)[0]
    kotak = [(int(c), b.tolist(), float(f)) for c, b, f in
             zip(hasil.boxes.cls.cpu().numpy(), hasil.boxes.xyxy.cpu().numpy(), hasil.boxes.conf.cpu().numpy())]
    kotak.sort(key=lambda k: -k[2])
    return kotak, sum(hasil.speed.values())


def gambar_kotak(img_bgr: np.ndarray, kotak: list) -> np.ndarray:
    out = img_bgr.copy()
    tebal = max(2, round(sum(out.shape[:2]) / 600))
    skala = max(0.5, tebal / 3)
    for i, (c, (x1, y1, x2, y2), f) in enumerate(kotak, 1):
        warna = WARNA_BGR[c]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, warna, tebal)
        teks = f"{i}. {KELAS[c].split()[1]} {f:.2f}"
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, max(1, tebal // 2))
        ty = p1[1] - 4 if p1[1] - th - 6 > 0 else p1[1] + th + 6
        tx = max(0, min(p1[0], out.shape[1] - tw - 4))   # label tidak keluar dari tepi kanan gambar
        cv2.rectangle(out, (tx, ty - th - 4), (tx + tw + 4, ty + 4), warna, -1)
        cv2.putText(out, teks, (tx + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, skala, (255, 255, 255),
                    max(1, tebal // 2), cv2.LINE_AA)
    return out


def baca_gambar(data: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def ke_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ tampilan hasil
def tampilkan_hasil(nama: str, img_bgr: np.ndarray, conf: float) -> None:
    kotak, ms = deteksi(img_bgr, conf)
    h, w = img_bgr.shape[:2]
    st.subheader(nama)
    kiri, kanan = st.columns([3, 2])
    kiri.image(ke_rgb(gambar_kotak(img_bgr, kotak)), width="stretch",
               caption=f"Hasil YOLO26s · {w}×{h} piksel diubah ke {UKURAN_MASUKAN} piksel · {ms:.0f} ms")

    jumlah = Counter(c for c, _, _ in kotak)
    m1, m2, m3 = kanan.columns(3)
    m1.metric("Gelas plastik", jumlah.get(0, 0))
    m2.metric("Gelas kaca", jumlah.get(1, 0))
    m3.metric("Waktu", f"{ms:.0f} ms")

    if not kotak:
        kanan.warning(f"Tidak ada gelas dengan tingkat keyakinan ≥ {conf:.2f}. "
                      "Coba turunkan ambang di bagian Pengaturan.")
        return
    tabel = pd.DataFrame([{
        "No": i,
        "Bahan": KELAS[c],
        "Keyakinan": f"{f:.2f}",
        "Kotak (x1, y1, x2, y2)": f"{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}",
    } for i, (c, (x1, y1, x2, y2), f) in enumerate(kotak, 1)])
    kanan.dataframe(tabel, hide_index=True, width="stretch")
    kanan.caption("Bahan = kelas dengan skor terbesar di antara skor plastik dan skor kaca. "
                  "Keyakinan = skor kelas tersebut (0 sampai 1).")


# ------------------------------------------------------------------ halaman
st.set_page_config(page_title="Demo Deteksi Gelas Plastik dan Gelas Kaca", page_icon="🥤", layout="wide")
st.title("Deteksi Gelas Plastik dan Gelas Kaca dengan YOLO26s")
st.caption("Demo skripsi: *Deteksi Objek Sampah Serupa antara Gelas Plastik dan Gelas Kaca Menggunakan YOLO26* · "
           "Xander Yohanes Dharma (36230022)")

if not MODEL_PATH.exists():
    st.error(f"Bobot model tidak ditemukan: {MODEL_PATH.relative_to(ROOT)}. "
             "Letakkan app.py di folder proyek yang berisi folder runs/.")
    st.stop()

with st.expander("Cara kerja sistem", expanded=False):
    langkah = [
        ("1. Masukan", f"Gambar unggahan atau foto webcam diubah menjadi {UKURAN_MASUKAN}×{UKURAN_MASUKAN} piksel."),
        ("2. Backbone", "Mengambil ciri gelas: tepi, bibir, dinding, dan pantulan. Gambar diperkecil sampai 30×30."),
        ("3. Neck", "Menggabungkan detail halus dan konteks pada 3 ukuran: 120×120, 60×60, dan 30×30."),
        ("4. Head", "Menebak di 18.900 titik. Tiap titik berisi kotak, skor gelas plastik, dan skor gelas kaca."),
        ("5. Keluaran", f"Kotak dengan keyakinan ≥ ambang langsung menjadi hasil, maksimal {MAKS_KOTAK} kotak."),
    ]
    for kolom, (judul, isi) in zip(st.columns(len(langkah)), langkah):
        kolom.markdown(f"**{judul}**")
        kolom.caption(isi)
    st.caption("Model tidak diberi aturan manual. Perbedaan bahan dipelajari dari 1.779 foto berlabel saat pelatihan.")

with st.expander("Pengaturan", expanded=False):
    conf = st.slider("Ambang keyakinan (confidence) minimum", 0.05, 0.95, CONF_BAWAAN, 0.05,
                     help="Kotak dengan keyakinan di bawah ambang ini tidak ditampilkan. "
                          "0,25 adalah ambang yang dipakai pada evaluasi di laporan.")

legenda = " ".join(f"<span style='display:inline-block;width:12px;height:12px;background:{h};border-radius:3px;"
                   f"margin:0 4px 0 12px;vertical-align:-1px'></span>{k}" for k, h in zip(KELAS, WARNA_HEX))
st.markdown(f"<div style='font-size:0.9rem;color:#666'>Ambang keyakinan {conf:.2f} &nbsp;|&nbsp; Warna kotak:"
            f"{legenda}</div>", unsafe_allow_html=True)
st.divider()

MODE = ["📁 Unggah gambar", "📷 Foto webcam"]
mode = st.radio("Sumber gambar", MODE, horizontal=True, label_visibility="collapsed")

if mode == MODE[0]:
    berkas = st.file_uploader("Pilih satu atau beberapa gambar gelas", type=TIPE_GAMBAR, accept_multiple_files=True)
    if not berkas:
        st.info("Unggah foto gelas plastik atau gelas kaca untuk mulai mendeteksi.")
    for b in berkas or []:
        img = baca_gambar(b.getvalue())
        if img is None:
            st.warning(f"{b.name}: file tidak bisa dibaca sebagai gambar.")
            continue
        tampilkan_hasil(b.name, img, conf)
        st.divider()
else:
    foto = st.camera_input("Arahkan webcam ke gelas, lalu ambil foto")
    if foto is not None:
        img = baca_gambar(foto.getvalue())
        if img is None:
            st.warning("Foto tidak bisa dibaca.")
        else:
            tampilkan_hasil("Foto webcam", img, conf)

st.divider()
st.caption("Batasan demo: hanya mendeteksi dua jenis sampah (gelas plastik dan gelas kaca); masukan hanya gambar "
           "unggahan atau webcam; keluaran hanya kotak, label bahan, dan keyakinan, tanpa pemilahan fisik; "
           "dijalankan di komputer lokal untuk demonstrasi.")
