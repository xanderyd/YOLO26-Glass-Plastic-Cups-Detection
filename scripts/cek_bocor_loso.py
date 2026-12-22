"""Cek kelompok kemiripan yang melintasi latih/validasi dan uji pada setiap varian, lalu evaluasi ulang LOSO tanpa gambar uji yang bocor.
Keluaran: results/tabel/bocor_loso.csv"""
import pandas as pd
from evaluasi import recs_dari_daftar, ringkas
from umum import DATA_REVISI, HASIL

rows = []
for v in ["utama", "cups_saja", "loso_1", "loso_2", "loso_3", "loso_4", "loso_5"]:
    p = pd.read_csv(DATA_REVISI / v / "pembagian.csv")
    te, tr = p[p.split == "test"], p[p.split != "test"]
    bocor = set(te[te.kelompok_mirip.isin(set(tr.kelompok_mirip))].file)
    r = dict(varian=v, gambar_uji=len(te), gambar_uji_bocor=len(bocor))
    if v.startswith("loso"):
        run = HASIL / "runs" / f"{v}_b0"
        kel = p.set_index("file").kelompok_mirip.to_dict()
        recs = recs_dari_daftar(DATA_REVISI / v / "daftar_test.txt", run / "uji" / "predictions.json", 960, kel)
        for nama, rr in (("semua", recs), ("tanpa_bocor", [x for x in recs if x["file"] not in bocor])):
            s = ringkas(rr)
            m, t = s["metrik"], s["titik_conf025_iou050"]
            r.update({f"{nama}_AP50_tanpa_kelas": m["mAP50_tanpa_kelas"], f"{nama}_recall_plastik": m["recall_plastik"],
                      f"{nama}_recall_kaca": m["recall_kaca"], f"{nama}_akurasi_bahan": m["akurasi_bahan_bersyarat"]})
    rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(HASIL / "tabel" / "bocor_loso.csv", index=False)
print(d.T.to_string())
