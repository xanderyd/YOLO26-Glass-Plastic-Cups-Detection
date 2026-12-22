"""Membuat pembagian data revisi (Reviewer A2, A4, A5).

Tidak menyalin gambar: setiap varian berupa daftar berkas (.txt) yang menunjuk ke dataset/raw/<sumber>/images,
sehingga label dibaca Ultralytics dari dataset/raw/<sumber>/labels. Semua varian memakai kelompok kemiripan
dari audit_data.py (kelompok foto Roboflow + pasangan pHash), jadi gambar hampir sama selalu di split yang sama.

Varian:
  utama       70/10/20 terstratifikasi per kelompok kemiripan (data uji diperbesar dari 10% menjadi 20%)
  loso_1..5   leave-one-source-out: latih+validasi dari 4 sumber (85/15), uji = seluruh sumber yang ditinggalkan
  cups_saja   latih+validasi hanya dari bagian latih/validasi Cups; uji = data uji varian utama (semua sumber)

Catatan: nama folder dan berkas sengaja tidak memuat kata 'lvis' atau 'coco', karena Ultralytics memperlakukan
path seperti itu sebagai dataset resmi saat validasi.

Pemakaian:  python buat_split_revisi.py --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict

import pandas as pd
import yaml

from umum import DATA_REVISI, HASIL, KELAS, PROYEK, SUMBER, relatif


def kunci_strata(df_g: pd.DataFrame) -> str:
    """Strata = sumber dominan + kelas paling langka di kelompok, agar tiap sumber dan kelas ada di setiap split."""
    src = df_g.sumber.mode().iloc[0]
    if df_g.n_kaca.sum() and df_g.n_plastik.sum():
        k = "campur"
    elif df_g.n_kaca.sum():
        k = "kaca"
    elif df_g.n_plastik.sum():
        k = "plastik"
    else:
        k = "latar"
    return f"{src}|{k}"


def bagi(df: pd.DataFrame, fr: tuple[float, ...], seed: int, nama=("train", "val", "test")) -> pd.Series:
    grp = {g: kunci_strata(d) for g, d in df.groupby("kelompok_mirip")}
    pools = defaultdict(list)
    for g, k in grp.items():
        pools[k].append(g)
    rng = random.Random(seed)
    assign = {}
    for k in sorted(pools):
        names = sorted(pools[k])
        rng.shuffle(names)
        n = len(names)
        batas = [round(n * sum(fr[:i + 1])) for i in range(len(fr))]
        batas[-1] = n
        if n >= len(fr):  # setiap split minimal satu kelompok bila memungkinkan
            for i in range(len(fr) - 1):
                batas[i] = min(max(batas[i], i + 1), n - (len(fr) - 1 - i))
        for i, g in enumerate(names):
            assign[g] = nama[next(j for j, b in enumerate(batas) if i < b)]
    return df.kelompok_mirip.map(assign)


def tulis(var: str, df: pd.DataFrame, kolom: str, info: dict) -> None:
    d = DATA_REVISI / var
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"nc": len(KELAS), "names": dict(enumerate(KELAS))}
    for sp in ("train", "val", "test"):
        sub = df[df[kolom] == sp]
        if not len(sub):
            continue
        (d / f"daftar_{sp}.txt").write_text(
            "\n".join(relatif(PROYEK / p) for p in sub.path) + "\n", encoding="utf-8")
        cfg[sp] = f"daftar_{sp}.txt"
    (d / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    df[[kolom, "file", "sumber", "kelompok_mirip", "n_plastik", "n_kaca"]].rename(columns={kolom: "split"}) \
        .to_csv(d / "pembagian.csv", index=False)
    stat = df.groupby(kolom).agg(gambar=("file", "size"), plastik=("n_plastik", "sum"), kaca=("n_kaca", "sum"))
    info = {**info, "statistik": stat.to_dict(orient="index")}
    (d / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[{var}] {info.get('keterangan', '')}\n{stat}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    df = pd.read_csv(HASIL / "audit" / "daftar_berkas.csv")

    # utama 70/10/20
    df["utama"] = bagi(df, (0.7, 0.1, 0.2), args.seed)
    tulis("utama", df, "utama", {"keterangan": "70/10/20 per kelompok kemiripan", "seed": args.seed})
    # sumber per split pada varian utama, juga per-sumber untuk evaluasi
    uji = df[df.utama == "test"]
    for s in SUMBER:
        p = DATA_REVISI / "utama" / f"uji_sumber_{SUMBER.index(s) + 1}.txt"
        p.write_text("\n".join(relatif(PROYEK / x) for x in uji[uji.sumber == s].path) + "\n",
                     encoding="utf-8")

    # leave-one-source-out
    for i, s in enumerate(SUMBER, 1):
        sub = df.copy()
        sub["loso"] = "test"
        lain = sub.sumber != s
        sub.loc[lain, "loso"] = bagi(sub[lain], (0.85, 0.15), args.seed, ("train", "val"))
        tulis(f"loso_{i}", sub, "loso", {"keterangan": f"latih tanpa {s}, uji = seluruh {s}", "sumber_uji": s,
                                          "seed": args.seed})

    # latih hanya pada Cups, uji pada data uji utama
    sub = df.copy()
    sub["cups"] = ""
    sub.loc[(sub.sumber == "rf_cups") & (sub.utama == "train"), "cups"] = "train"
    sub.loc[(sub.sumber == "rf_cups") & (sub.utama == "val"), "cups"] = "val"
    sub.loc[sub.utama == "test", "cups"] = "test"
    tulis("cups_saja", sub, "cups", {"keterangan": "latih/validasi hanya Cups; uji = uji utama semua sumber",
                                     "seed": args.seed})

    # pemeriksaan: tidak ada kelompok kemiripan yang terbelah
    pecah = df.groupby("kelompok_mirip").utama.nunique()
    assert (pecah == 1).all(), "ada kelompok kemiripan di lebih dari satu split"
    print("\nPemeriksaan: setiap kelompok kemiripan berada di satu split saja.")
    print(Counter(df.utama))


if __name__ == "__main__":
    main()
