"""Kotak palsu YOLO26s (tiga benih) pada data uji negatif awal (LVIS val, 11 gambar) dan perluasan (LVIS latih).
Keluaran: results/artikel/uji_negatif_gabungan.csv (per gambar per benih) dan uji_negatif_gabungan_ringkas.csv"""
from pathlib import Path
import pandas as pd
from ultralytics import YOLO
from analisis_ulang_prediksi import cp
from umum import DATA_REVISI, HASIL

rows = []
for bag in ("uji_negatif", "uji_negatif_latih"):
    d = DATA_REVISI / bag
    kat = pd.read_csv(d / "kategori.csv").set_index("file").kategori_mirip.to_dict()
    files = [l for l in (d / "daftar_test.txt").read_text().splitlines() if l.strip()]
    for b in range(3):
        m = YOLO(HASIL / "runs" / f"y26s_b{b}" / "weights" / "best.pt")
        for f in files:
            r = m.predict(f, imgsz=960, conf=0.25, device=0, verbose=False)[0]
            c = r.boxes.cls.int().tolist()
            rows.append(dict(bagian=bag, benih=b, file=Path(f).name, kategori=kat[Path(f).name],
                             kotak_plastik=c.count(0), kotak_kaca=c.count(1)))
dn = pd.DataFrame(rows)
dn["kotak"] = dn.kotak_plastik + dn.kotak_kaca
dn.to_csv(HASIL / "artikel" / "uji_negatif_gabungan.csv", index=False)
out = []
for nama, sub in (("awal_val", dn[dn.bagian == "uji_negatif"]), ("perluasan_latih", dn[dn.bagian == "uji_negatif_latih"]),
                  ("gabungan", dn)):
    for b, s in sub.groupby("benih"):
        k = int((s.kotak > 0).sum())
        out.append(dict(bagian=nama, benih=b, gambar=len(s), kotak_per_gambar=s.kotak.mean(),
                        kotak_plastik=int(s.kotak_plastik.sum()), kotak_kaca=int(s.kotak_kaca.sum()),
                        gambar_dengan_kotak=k, proporsi=k / len(s), CI=cp(k, len(s))))
o = pd.DataFrame(out)
o.to_csv(HASIL / "artikel" / "uji_negatif_gabungan_ringkas.csv", index=False)
print(o.to_string())
g = dn[dn.kotak > 0].groupby(["bagian", "file", "kategori"]).agg(benih=("benih", list), plastik=("kotak_plastik", "sum"), kaca=("kotak_kaca", "sum"))
print(g.to_string())
# per kategori, gabungan, rata-rata tiga benih
kr = []
for k in sorted({x for s in dn.kategori for x in s.split(";")}):
    s = dn[dn.kategori.str.split(";").apply(lambda v: k in v)]
    kr.append(dict(kategori=k, gambar=s.file.nunique(), fp_plastik=s.kotak_plastik.mean(), fp_kaca=s.kotak_kaca.mean()))
kr.append(dict(kategori="semua", gambar=dn.file.nunique(), fp_plastik=dn.kotak_plastik.mean(), fp_kaca=dn.kotak_kaca.mean()))
pd.DataFrame(kr).to_csv(HASIL / "artikel" / "uji_negatif_gabungan_per_kategori.csv", index=False)
print(pd.DataFrame(kr).to_string())
