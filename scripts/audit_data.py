"""Audit data (Reviewer A5, A7d; Reviewer B5b).

1. Perceptual hash (pHash DCT 64 bit) untuk SEMUA gambar dataset/raw, lalu pasangan hampir sama
   (jarak Hamming <= --hamming) di dalam dan lintas sumber.
2. Kelompok kemiripan (union-find) yang menggabungkan kelompok foto Roboflow dan pasangan pHash.
   Kelompok ini dipakai buat_split_revisi.py agar gambar hampir sama tidak terpisah ke split berbeda.
3. Asal gambar LVIS: COCO train2017 atau val2017 (bobot pralatih COCO sudah melihat train2017).
4. Resolusi asli: gambar 640x640 (ekspor Roboflow) yang diperbesar ke 960 saat pelatihan.
5. Daftar berkas lengkap per sumber dan split lama (untuk repositori terbuka).

Hanya butuh numpy, pandas, dan Pillow (tanpa GPU).
Pemakaian:  python audit_data.py --hamming 6
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from PIL import Image

from umum import EXT_DIR, HASIL, IMAGE_EXTS, PROYEK, RAW_DIR, kelompok_roboflow, sumber_dari

N = 32
_k = np.arange(N)
_D = np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * N))
_D[0] *= 1 / np.sqrt(2)


def phash(path) -> np.ndarray:
    im = np.asarray(Image.open(path).convert("L").resize((N, N), Image.LANCZOS), dtype=float)
    c = (_D @ im @ _D.T)[:8, :8].flatten()
    return c > np.median(c[1:])


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def f(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def u(self, a, b):
        self.p[self.f(a)] = self.f(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamming", type=int, default=6)
    args = ap.parse_args()
    out = HASIL / "audit"
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in RAW_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.parent.name == "images")
    print(f"{len(files)} gambar di dataset/raw")
    # split lama (bila dataset/processed ada)
    split_lama = {}
    for sp in ("train", "val", "test"):
        d = PROYEK / "dataset" / "processed" / "images" / sp
        if d.is_dir():
            for p in d.iterdir():
                split_lama[p.stem] = sp

    rows, H = [], []
    for i, p in enumerate(files):
        W, Hh = Image.open(p).size
        lbl = p.parent.parent / "labels" / f"{p.stem}.txt"
        lines = [l for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()] if lbl.exists() else []
        rows.append(dict(file=p.name, sumber=sumber_dari(p.name), kelompok_rf=kelompok_roboflow(p.name),
                         split_lama=split_lama.get(p.stem, ""), W=W, H=Hh, n_plastik=sum(l[0] == "0" for l in lines),
                         n_kaca=sum(l[0] == "1" for l in lines), path=str(p.relative_to(PROYEK)).replace("\\", "/")))
        H.append(phash(p))
        if (i + 1) % 300 == 0:
            print(f"  pHash {i + 1}/{len(files)}")
    df = pd.DataFrame(rows)
    H = np.array(H, dtype=np.uint8)

    # pasangan hampir sama (blok agar hemat memori)
    pasangan = []
    for i0 in range(0, len(H), 256):
        d = (H[i0:i0 + 256, None, :] != H[None, :, :]).sum(2)
        for a, b in zip(*np.nonzero(d <= 10)):
            a += i0
            if b > a:
                pasangan.append((a, b, int(d[a - i0, b])))
    pr = pd.DataFrame(pasangan, columns=["i", "j", "hamming"])
    pr["a"], pr["b"] = df.file.values[pr.i], df.file.values[pr.j]
    pr["a_split"], pr["b_split"] = df.split_lama.values[pr.i], df.split_lama.values[pr.j]
    pr["same_group"] = df.kelompok_rf.values[pr.i] == df.kelompok_rf.values[pr.j]
    pr["lintas_sumber"] = df.sumber.values[pr.i] != df.sumber.values[pr.j]
    pr.drop(columns=["i", "j"]).to_csv(out / "phash_pairs.csv", index=False)

    # kelompok kemiripan
    uf = UF(len(df))
    for g, idx in df.groupby("kelompok_rf").groups.items():
        idx = list(idx)
        for x in idx[1:]:
            uf.u(idx[0], x)
    for _, r in pr[pr.hamming <= args.hamming].iterrows():
        uf.u(int(r.i), int(r.j))
    df["kelompok_mirip"] = [f"g{uf.f(i):05d}" for i in range(len(df))]

    # asal LVIS
    idx = json.loads((EXT_DIR / "lvis" / "lvis_glass_index.json").read_text(encoding="utf-8"))["images"]
    url = {it["id"]: it["url"] for it in idx}
    df["coco_split"] = [("train2017" if "train2017" in url.get(int(f.split("-")[1].split(".")[0]), "") else "val2017")
                        if s == "lvis" else "" for f, s in zip(df.file, df.sumber)]
    df["diperbesar_dari_640"] = (df.W == 640) & (df.H == 640) & df.sumber.str.startswith("rf_")
    df.to_csv(out / "daftar_berkas.csv", index=False)

    sel = pr[pr.hamming <= args.hamming]
    lintas_split = sel[(sel.a_split != sel.b_split) & ~sel.same_group]
    uji_bocor = set(lintas_split[lintas_split.a_split == "test"].a) | set(lintas_split[lintas_split.b_split == "test"].b)
    ring = dict(
        gambar=len(df), ambang_hamming=args.hamming,
        pasangan_hampir_sama=len(sel), pasangan_beda_kelompok_rf=int((~sel.same_group).sum()),
        pasangan_lintas_sumber=int(sel.lintas_sumber.sum()),
        pasangan_lintas_split_lama=len(lintas_split),
        gambar_uji_lama_punya_kembaran_di_latih_val=len(uji_bocor),
        gambar_uji_bocor_per_sumber=pd.Series([sumber_dari(x) for x in uji_bocor]).value_counts().to_dict(),
        kelompok_rf=int(df.kelompok_rf.nunique()), kelompok_mirip=int(df.kelompok_mirip.nunique()),
        lvis_per_coco_split=df[df.sumber == "lvis"].groupby(["split_lama", "coco_split"]).size().to_dict(),
        diperbesar_dari_640=int(df.diperbesar_dari_640.sum()),
    )
    ring["lvis_per_coco_split"] = {f"{a}/{b}": int(v) for (a, b), v in ring["lvis_per_coco_split"].items()}
    (out / "ringkasan_audit.json").write_text(json.dumps(ring, indent=2), encoding="utf-8")
    print(json.dumps(ring, indent=2))


if __name__ == "__main__":
    main()
