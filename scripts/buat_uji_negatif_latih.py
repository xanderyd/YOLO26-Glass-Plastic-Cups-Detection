"""Perluasan data uji negatif (A9) dari anotasi LVIS v1 LATIH, dengan kriteria yang sama persis dengan buat_uji_negatif.py.

Gambar LVIS latih belum pernah dipakai melatih atau memvalidasi model penelitian ini, kecuali yang sudah ada di
dataset (dibuang). Gambar juga dibuang bila pHash-nya berjarak Hamming <= 6 dari gambar mana pun di dataset atau dari
11 gambar negatif awal. Catatan: gambar LVIS latih berasal dari COCO train2017 yang telah dilihat bobot pralatih COCO.

Pemakaian:  python buat_uji_negatif_latih.py --target 300
Keluaran:   splits/uji_negatif_latih/{images,labels}, daftar_test.txt, kategori.csv, saringan.csv
"""
from __future__ import annotations

import argparse
import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from audit_data import phash
from buat_uji_negatif import LARANGAN, MIRIP
from umum import DATA_REVISI, EXT_DIR, HASIL, PROYEK, relatif


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=300, help="jumlah total gambar negatif termasuk 11 gambar awal")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hamming", type=int, default=6)
    args = ap.parse_args()
    out = DATA_REVISI / "uji_negatif_latih"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(EXT_DIR / "lvis" / "lvis_v1_train.json.zip") as z:
        d = json.loads(z.read(z.namelist()[0]))
    n2i = {c["name"]: c["id"] for c in d["categories"]}
    i2n = {v: k for k, v in n2i.items()}
    mirip = {n2i[n] for n in MIRIP if n in n2i}
    larang = {n2i[n] for n in LARANGAN}
    glass = n2i["glass_(drink_container)"]
    per = {}
    for a in d["annotations"]:
        per.setdefault(a["image_id"], set()).add(a["category_id"])

    daftar = pd.read_csv(HASIL / "audit" / "daftar_berkas.csv")
    sudah = {int(f[5:17]) for f in daftar.file if f.startswith("lvis-")}
    awal = pd.read_csv(DATA_REVISI / "uji_negatif" / "kategori.csv")
    sudah |= {int(f[4:16]) for f in awal.file}

    kand = []
    for im in d["images"]:
        cats = per.get(im["id"], set())
        if glass in im.get("neg_category_ids", []) and cats & mirip and not cats & larang and im["id"] not in sudah:
            kand.append((im, sorted(i2n[c] for c in cats & mirip)))
    print(f"Kandidat LVIS latih: {len(kand)} gambar (setelah membuang {len(sudah)} gambar yang sudah dipakai)")
    random.Random(args.seed).shuffle(kand)

    H_ref = np.array([phash(PROYEK / p) for p in daftar.path] +
                     [phash(DATA_REVISI / "uji_negatif" / "images" / f) for f in awal.file], dtype=np.uint8)
    perlu = args.target - len(awal)

    def unduh(it):
        im, _ = it
        p = out / "images" / f"negl-{im['id']:012d}.jpg"
        if not p.exists():
            req = urllib.request.Request(im["coco_url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                p.write_bytes(r.read())
        return p

    pilih, catat, i = [], [], 0
    while len(pilih) < perlu and i < len(kand):
        batch = kand[i:i + 64]
        i += len(batch)
        with ThreadPoolExecutor(16) as ex:
            paths = list(ex.map(unduh, batch))
        for (im, cats), p in zip(batch, paths):
            dmin = int((H_ref != phash(p)[None]).sum(1).min())
            ok = dmin > args.hamming
            catat.append(dict(file=p.name, coco_url=im["coco_url"], hamming_min=dmin, dipakai=ok and len(pilih) < perlu))
            if ok and len(pilih) < perlu:
                pilih.append((p, cats))
                (out / "labels" / f"{p.stem}.txt").write_text("", encoding="utf-8")
            elif not catat[-1]["dipakai"]:
                p.unlink()
    pd.DataFrame(catat).to_csv(out / "saringan.csv", index=False)
    pd.DataFrame([{"file": p.name, "kategori_mirip": ";".join(c)} for p, c in pilih]).to_csv(out / "kategori.csv", index=False)
    (out / "daftar_test.txt").write_text("\n".join(relatif(p) for p, _ in pilih) + "\n", encoding="utf-8")
    print(f"{len(pilih)} gambar dipakai; {sum(not c['dipakai'] and c['hamming_min'] <= args.hamming for c in catat)} "
          f"dibuang karena mirip (Hamming <= {args.hamming})")


if __name__ == "__main__":
    main()
