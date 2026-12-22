"""Data uji tambahan berisi gambar TANPA gelas target tetapi dengan objek mirip (Reviewer A9).

Sumber: anotasi LVIS v1 VALIDASI (gambar COCO val2017, bukan bagian latih COCO yang dilihat bobot pralatih).
Sebuah gambar dipilih bila
  * glass_(drink_container) tercantum di neg_category_ids, artinya anotator LVIS memastikan TIDAK ada gelas minum;
  * memuat minimal satu kategori mirip (mug, cangkir teh, gelas anggur, gelas sloki, botol, toples, teko, vas);
  * tidak memuat 'cup' atau 'Dixie_cup', karena kategori itu bisa berupa gelas plastik sekali pakai yang tak berlabel.
Gambar-gambar ini dipakai untuk menghitung kotak palsu per gambar per kategori objek mirip.

Pemakaian:  python buat_uji_negatif.py --maks 300
Keluaran:   splits/uji_negatif/{images,labels}, data.yaml, kategori.csv
"""
from __future__ import annotations

import argparse
import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yaml

from umum import DATA_REVISI, EXT_DIR, KELAS, relatif

MIRIP = ["mug", "teacup", "wineglass", "flute_glass", "shot_glass", "bottle", "beer_bottle", "water_bottle",
         "wine_bottle", "jar", "pitcher_(vessel_for_liquid)", "kettle", "teapot", "vase", "bowl"]
LARANGAN = ["cup", "Dixie_cup", "glass_(drink_container)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maks", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = DATA_REVISI / "uji_negatif"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(EXT_DIR / "lvis" / "lvis_v1_val.json.zip") as z:
        d = json.loads(z.read(z.namelist()[0]))
    n2i = {c["name"]: c["id"] for c in d["categories"]}
    i2n = {v: k for k, v in n2i.items()}
    mirip = {n2i[n] for n in MIRIP if n in n2i}
    larang = {n2i[n] for n in LARANGAN}
    glass = n2i["glass_(drink_container)"]
    per = {}
    for a in d["annotations"]:
        per.setdefault(a["image_id"], set()).add(a["category_id"])
    kand = []
    for im in d["images"]:
        cats = per.get(im["id"], set())
        if glass in im.get("neg_category_ids", []) and cats & mirip and not cats & larang:
            kand.append((im, sorted(i2n[c] for c in cats & mirip)))
    print(f"Kandidat: {len(kand)} gambar val2017")
    pick = random.Random(args.seed).sample(kand, min(args.maks, len(kand)))

    def unduh(it):
        im, _ = it
        stem = f"neg-{im['id']:012d}"  # awalan 'neg' agar tidak dianggap sumber lvis
        p = out / "images" / f"{stem}.jpg"
        if not p.exists():
            req = urllib.request.Request(im["coco_url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                p.write_bytes(r.read())
        (out / "labels" / f"{stem}.txt").write_text("", encoding="utf-8")
        return stem

    with ThreadPoolExecutor(16) as ex:
        stems = list(ex.map(unduh, pick))
    pd.DataFrame([{"file": f"{s}.jpg", "kategori_mirip": ";".join(c)} for s, (_, c) in zip(stems, pick)]) \
        .to_csv(out / "kategori.csv", index=False)
    (out / "daftar_test.txt").write_text("\n".join(relatif(out / "images" / f"{s}.jpg") for s in stems) + "\n", encoding="utf-8")
    cfg = {"train": "daftar_test.txt", "val": "daftar_test.txt", "test": "daftar_test.txt",
           "nc": len(KELAS), "names": dict(enumerate(KELAS))}
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"{len(stems)} gambar negatif ditulis ke {out}")


if __name__ == "__main__":
    main()
