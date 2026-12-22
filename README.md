# Evaluasi YOLO26 untuk Membedakan Gelas Plastik dan Gelas Kaca pada Data Multisumber

Repositori ini berisi kode, konfigurasi, daftar pembagian data, hasil audit, tabel hasil, dan bobot model
untuk artikel *Evaluasi YOLO26 untuk Membedakan Gelas Plastik dan Gelas Kaca pada Data Multisumber*
(Xander Yohanes Dharma dan Felliks F. Tampinongkol, Program Studi Sains Data, Universitas Bunda Mulia).

Model mendeteksi dua kelas: `gelas_plastik` (ID 0) dan `gelas_kaca` (ID 1). Datanya berasal dari lima himpunan
data publik. Semua percobaan memakai Ultralytics 8.4.70, masukan 960 piksel, dan benih acak 0, 1, dan 2.

## Isi repositori

```
.
├── app.py                     prototipe Streamlit (ilustrasi, bukan bukti kinerja)
├── requirements.txt
├── configs/
│   ├── train_similar.yaml     hyperparameter pelatihan (sama untuk semua percobaan)
│   ├── taco_mapping.yaml      pemetaan kategori TACO ke dua kelas
│   └── eksperimen.yaml        daftar percobaan: varian model, ablasi, LOSO, latih hanya Cups
├── notebooks/
│   └── persiapan_data.ipynb   unduh dan konversi data sumber ke dua kelas (tahap 0–7)
├── scripts/                   audit data, pembagian, pelatihan, evaluasi, dan analisis
├── splits/                    daftar gambar per pembagian dan per skenario
│   ├── utama/                 pembagian 70/10/20 per kelompok kemiripan
│   ├── loso_1 … loso_5/       leave-one-source-out (urutan sumber: LVIS, Cups, Plastic cups,
│   │                          Plastic Waste Management, TACO)
│   ├── cups_saja/             latih hanya dengan gambar Cups
│   ├── uji_negatif/           11 gambar tanpa gelas dari anotasi LVIS validasi
│   └── uji_negatif_latih/     43 gambar tanpa gelas dari anotasi LVIS latih
└── results/
    ├── audit/                 daftar berkas dan pasangan hampir sama (pHash, Hamming ≤ 6)
    ├── audit_label/           penilaian label manual dan hasil analisisnya
    ├── analisis_ulang/        analisis ulang model awal (pembagian lama)
    ├── tabel/                 ringkasan semua run, LOSO, per sumber, latensi, dan pemeriksaan kebocoran
    ├── artikel/               angka tabel dan gambar artikel, termasuk uji negatif 54 gambar
    └── runs/<run>/            evaluasi.json, results.csv, setelan.json per run;
                               bobot best.pt hanya untuk YOLO26s benih 0, 1, dan 2
```

Setiap `splits/<skenario>/` berisi `daftar_train.txt`, `daftar_val.txt`, `daftar_test.txt`, `data.yaml`,
dan `pembagian.csv` (berkas, sumber, kelompok kemiripan, jumlah objek per kelas). Jalur gambar di berkas daftar
relatif terhadap akar repositori.

## Data

Gambar dan anotasi sumber **tidak didistribusikan ulang** dan harus diunduh dari sumber aslinya:

| Sumber | Kelas yang dipakai | Lisensi |
|---|---|---|
| [LVIS v1](https://www.lvisdataset.org/) dengan gambar [COCO 2017](https://cocodataset.org/) | gelas kaca | anotasi CC BY 4.0; gambar mengikuti lisensi Flickr masing-masing |
| [TACO](http://tacodataset.org/) | gelas plastik dan gelas kaca | mengikuti lisensi masing-masing gambar |
| [Cups](https://universe.roboflow.com/project-frqca/cups-tmcwm) (Roboflow Universe) | gelas plastik dan gelas kaca | CC BY 4.0 |
| [Plastic cups v1](https://universe.roboflow.com/test-qod9h/plastic-cups-cohg8/dataset/1) (Roboflow Universe) | gelas plastik | CC BY 4.0 |
| [Plastic Waste Management v15](https://universe.roboflow.com/yolov5-6agzx/plastic-waste-management-6p8kw/dataset/15) (Roboflow Universe) | gelas plastik | CC BY 4.0 |

Ketiga himpunan data Roboflow diunduh dalam format YOLO ke `dataset/external/roboflow/cups`,
`dataset/external/roboflow/plastic_cups_test`, dan `dataset/external/roboflow/plastic_waste`.

## Cara mengulang percobaan

Semua perintah dijalankan dari akar repositori.

1. **Pasang pustaka.** Pasang PyTorch yang sesuai dengan GPU, lalu `pip install -r requirements.txt`.
2. **Siapkan data.** Jalankan `notebooks/persiapan_data.ipynb` tahap 0–7 dengan `PAKAI_DATA_LAPTOP = False`.
   Notebook mengunduh TACO dan LVIS, mengonversi kelima sumber ke dua kelas, dan menulis hasilnya ke
   `dataset/raw/<sumber>/`. Tahap 8–12 notebook adalah model awal skripsi pada pembagian lama dan tidak dipakai
   untuk angka artikel.
3. **Audit dan pembagian data.**
   ```
   python scripts/audit_data.py          # results/audit/: pHash dan kelompok kemiripan
   python scripts/buat_split_revisi.py   # splits/: pembagian utama, LOSO, dan latih hanya Cups
   python scripts/buat_uji_negatif.py
   python scripts/buat_uji_negatif_latih.py
   ```
   Daftar pembagian yang dipakai artikel sudah tersedia di `splits/`. Langkah ini hanya perlu dijalankan untuk
   memeriksa bahwa pembagian yang sama terbentuk ulang.
4. **Latih dan evaluasi** (GPU):
   ```
   python scripts/jalankan_eksperimen.py --prioritas 1
   python scripts/ringkas_eksperimen.py
   ```
   Setiap run disimpan di `results/runs/<nama>_b<benih>/`. Evaluasi memakai confidence 0,25 dan IoU 0,5 untuk
   TP/FP/FN, recall, dan akurasi bahan, sedangkan AP dihitung dari seluruh prediksi dengan confidence ≥ 0,001.
   Untuk mengevaluasi ulang bobot yang ada tanpa melatih: `python scripts/jalankan_eksperimen.py --hanya y26s --hanya-evaluasi` (menimpa `evaluasi.json`).
5. **Analisis tambahan.**
   ```
   python scripts/analisis_artikel.py      # angka tabel artikel
   python scripts/cek_bocor_loso.py        # kembaran lintas sumber pada LOSO
   python scripts/uji_negatif_gabungan.py  # uji negatif 54 gambar
   python scripts/latensi.py
   python scripts/peta_aktivasi.py --bobot results/runs/y26s_b0/weights/best.pt --data utama
   python scripts/analisis_audit_label.py  # setelah results/audit_label/penilaian.csv terisi
   ```
6. **Prototipe:** `streamlit run app.py`.

## Catatan

- Bobot model lain (YOLO26n, YOLO26m, ablasi, LOSO, dan latih hanya Cups) tidak diunggah karena ukurannya.
  Hasil evaluasinya tetap tersedia di `results/runs/`.
- Penilaian label manual dilakukan oleh satu penilai. Lembar penilaian berisi potongan foto dan tidak diunggah;
  dapat dibuat ulang dengan `python scripts/audit_label.py buat`.
- Waktu inferensi di `results/tabel/latensi.csv` bergantung pada perangkat keras.

## Lisensi

Kode dalam repositori ini berlisensi MIT (lihat `LICENSE`). Data sumber mengikuti lisensi masing-masing.
