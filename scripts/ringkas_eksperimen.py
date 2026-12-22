"""Menggabungkan evaluasi.json semua run menjadi tabel untuk artikel revisi.

Keluaran di results/tabel/:
  tabel_model.csv        rata-rata ± simpangan baku antarbenih untuk setiap percobaan (Tabel 4 dan 5 revisi)
  tabel_per_sumber.csv   metrik per sumber, rata-rata antarbenih (Tabel 6 revisi)
  tabel_loso.csv         leave-one-source-out dan latih-hanya-Cups (Tabel 7 revisi)
  tabel_negatif.csv      kotak palsu pada data uji negatif per kategori objek mirip (Tabel 8 revisi)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import argparse

from umum import HASIL as _HASIL

KOLOM = ["mAP50", "mAP50_95", "AP50_plastik", "AP50_kaca", "mAP50_tanpa_kelas", "mAP50_95_tanpa_kelas",
         "recall_plastik", "recall_kaca", "precision_plastik", "precision_kaca", "tertukar_plastik_per_gt",
         "tertukar_kaca_per_gt", "akurasi_bahan_bersyarat", "fp_latar_per_gambar"]


def ms(x: pd.Series) -> str:
    x = x.dropna()
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else (f"{x.iloc[0]:.3f}" if len(x) else "-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uji-asap", action="store_true", help="ringkas hasil uji asap (results/_uji_asap)")
    HASIL = _HASIL / "_uji_asap" if ap.parse_args().uji_asap else _HASIL
    out = HASIL / "tabel"
    out.mkdir(parents=True, exist_ok=True)
    ev = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((HASIL / "runs").glob("*/evaluasi.json"))]
    if not ev:
        raise SystemExit("Belum ada evaluasi.json di results/runs/")
    rows, src_rows, neg_rows = [], [], []
    for e in ev:
        m = e["semua"]["metrik"]
        t = e["semua"]["titik_conf025_iou050"]
        rows.append({"percobaan": e["percobaan"], "run": e["run"], **m,
                     "tertukar_plastik_per_ditemukan": t["gelas_plastik"].get("tertukar_per_ditemukan"),
                     "tertukar_kaca_per_ditemukan": t["gelas_kaca"].get("tertukar_per_ditemukan"),
                     "ms_inferensi": e["resmi_ultralytics"]["ms_inferensi"],
                     "neg_kotak_per_gambar": e.get("uji_negatif", {}).get("kotak_per_gambar", np.nan)})
        for s, v in e["per_sumber"].items():
            src_rows.append({"percobaan": e["percobaan"], "run": e["run"], "sumber": s, **v["metrik"],
                             **{f"n_{k}": v["titik_conf025_iou050"][k]["n"] for k in ("gelas_plastik", "gelas_kaca")}})
        for k, v in e.get("uji_negatif", {}).get("per_kategori", {}).items():
            neg_rows.append({"percobaan": e["percobaan"], "run": e["run"], "kategori": k, **v})
    df = pd.DataFrame(rows)
    df.to_csv(out / "semua_run.csv", index=False)
    kol = KOLOM + ["tertukar_plastik_per_ditemukan", "tertukar_kaca_per_ditemukan", "ms_inferensi",
                   "neg_kotak_per_gambar"]
    tab = df.groupby("percobaan")[kol].agg(ms)
    tab.insert(0, "jumlah_benih", df.groupby("percobaan").size())
    tab.to_csv(out / "tabel_model.csv")
    ds = pd.DataFrame(src_rows)
    ds.groupby(["percobaan", "sumber"])[["mAP50", "mAP50_95", "mAP50_tanpa_kelas", "recall_plastik", "recall_kaca",
                                         "akurasi_bahan_bersyarat", "n_gelas_plastik", "n_gelas_kaca"]] \
        .agg(ms).to_csv(out / "tabel_per_sumber.csv")
    ds[ds.percobaan.str.startswith(("loso", "cups"))].to_csv(out / "tabel_loso.csv", index=False)
    if neg_rows:
        pd.DataFrame(neg_rows).groupby(["percobaan", "kategori"])[["gambar", "kotak_per_gambar",
                                                                    "gambar_dengan_kotak"]].mean() \
            .to_csv(out / "tabel_negatif.csv")
    print(tab.to_string())


if __name__ == "__main__":
    main()
