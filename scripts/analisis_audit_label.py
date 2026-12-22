"""Gabungkan penilaian label manual dengan prediksi YOLO26s (tiga benih) pada gambar uji yang diperiksa.

Keluaran di results/audit_label/:
  audit_vs_model.csv        per objek: label asli, penilaian manusia, hasil model per benih
  evaluasi_terverifikasi.csv akurasi bahan dan recall pada 132 gambar diperiksa lawan 119 gambar terverifikasi
Pemakaian:  python scripts/analisis_audit_label.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import analisis_ulang_prediksi as A
from analisis_artikel import recs_run
from evaluasi import IOU_UTAMA
from umum import HASIL, KELAS

AUD = HASIL / "audit_label"


def main():
    pot = pd.read_csv(AUD / "daftar_potongan.csv").merge(pd.read_csv(AUD / "penilaian.csv"), on="id")
    ver = pd.read_csv(AUD / "label_terverifikasi.csv").set_index("file").status
    diperiksa = set(pot.file)
    rows, ev = [], []
    for run in sorted((HASIL / "runs").glob("y26s_b*")):
        recs = [r for r in recs_run(run) if r["file"] in diperiksa]
        n = A.nasib(recs, 0.25, IOU_UTAMA)
        per = {}
        for r, x in zip(recs, n):
            for oi, (g, h) in enumerate(zip(r["gcls"], x["hasil"])):
                pred = "terlewat" if h == 2 else KELAS[g if h == 0 else 1 - g]
                per[(r["file"], oi)] = pred
        pot[run.name] = [per.get((f, o), "?") for f, o in zip(pot.file, pot.objek)]
        jumlah_obj = sum(len(r["gcls"]) for r in recs)
        for nama, pilih in (("diperiksa", recs), ("terverifikasi", [r for r in recs if ver.get(r["file"]) == "benar"])):
            t = A.ringkas_titik(pilih, 0.25, IOU_UTAMA)
            n_all = sum(t[k]["n"] for k in KELAS)
            dit = sum(t[k]["ditemukan"] for k in KELAS)
            ben = sum(t[k]["tp"] for k in KELAS)
            ev.append(dict(run=run.name, subset=nama, gambar=len(pilih), objek=n_all, ditemukan=dit, benar=ben,
                           akurasi_bahan=ben / dit, akurasi_CI=A.cp(ben, dit),
                           recall_plastik=t[KELAS[0]]["tp"] / t[KELAS[0]]["n"],
                           recall_kaca=t[KELAS[1]]["tp"] / t[KELAS[1]]["n"], objek_total_di_gambar=jumlah_obj))
    pot.to_csv(AUD / "audit_vs_model.csv", index=False)
    e = pd.DataFrame(ev)
    e.to_csv(AUD / "evaluasi_terverifikasi.csv", index=False)
    print(e.to_string())
    pot["bahan_label"] = pot.kelas_label.map({"gelas_kaca": "kaca", "gelas_plastik": "plastik"})
    beda = pot[(pot.penilaian != pot.bahan_label)]
    print(beda[["id", "sumber", "kelas_label", "penilaian"] + [c for c in pot if c.startswith("y26s")]].to_string())
    # model lawan manusia pada objek yang ditemukan dan dinilai kaca/plastik
    for run in [c for c in pot if c.startswith("y26s")]:
        m = pot[pot[run].isin(KELAS) & pot.penilaian.isin(["kaca", "plastik"])]
        pm = m[run].map({"gelas_kaca": "kaca", "gelas_plastik": "plastik"})
        print(run, "setuju dengan label", (pm == m.bahan_label).sum(), "/", len(m),
              "| setuju dengan manusia", (pm == m.penilaian).sum(), "/", len(m))


if __name__ == "__main__":
    main()
