"""Pemeriksaan manual label bahan (Reviewer A3).

Langkah 1 (buat lembar):  python scripts/audit_label.py buat --data utama --target 100
  Memilih gambar uji secara acak (terstratifikasi per sumber) sampai minimal 100 gelas kaca dan 100 gelas plastik
  tercakup, lalu SEMUA objek pada gambar terpilih dipotong ke results/audit_label/potongan/ dan dibuat
  results/audit_label/lembar_periksa.html. Buka berkas HTML itu di browser, nilai setiap potongan
  (label benar / bahan salah / bukan gelas / ragu), lalu klik "Unduh CSV" dan simpan sebagai
  results/audit_label/penilaian.csv. Sebaiknya dinilai oleh dua orang secara terpisah (penilaian_2.csv).

Langkah 2 (ringkas):     python scripts/audit_label.py ringkas
  Menghitung tingkat kesalahan label per kelas dan per sumber (dengan selang eksak), kesepakatan dua penilai
  (Cohen's kappa) bila ada, dan menulis label_terverifikasi.csv yang dipakai evaluasi.py
  (gambar dengan status 'benar' = seluruh objeknya dinilai benar).
"""
from __future__ import annotations

import argparse
import base64
import random
from pathlib import Path

import pandas as pd
from PIL import Image

from analisis_ulang_prediksi import cp
from umum import DATA_REVISI, HASIL, KELAS, label_dari_gambar

OUT = HASIL / "audit_label"
PILIHAN = ["benar", "bahan_salah", "bukan_gelas", "ragu"]


def buat(data: str, target: int, seed: int) -> None:
    (OUT / "potongan").mkdir(parents=True, exist_ok=True)
    files = [Path(l) for l in (DATA_REVISI / data / "daftar_test.txt").read_text().splitlines() if l.strip()]
    rng = random.Random(seed)
    rng.shuffle(files)
    files.sort(key=lambda f: rng.random())          # urutan acak tetap
    n = {0: 0, 1: 0}
    pilih = []
    for f in files:
        if n[0] >= target and n[1] >= target:
            break
        lbl = label_dari_gambar(f)
        rows = [l.split() for l in lbl.read_text().splitlines() if l.strip()] if lbl.exists() else []
        cls = [int(r[0]) for r in rows]
        if not rows or all(n[c] >= target for c in set(cls)):
            continue
        pilih.append((f, rows))
        for c in cls:
            n[c] += 1
    recs = []
    for f, rows in pilih:
        im = Image.open(f).convert("RGB")
        W, H = im.size
        for j, r in enumerate(rows):
            c, x, y, w, h = int(r[0]), *map(float, r[1:5])
            m = 0.15
            box = (max(0, (x - w / 2 - m * w) * W), max(0, (y - h / 2 - m * h) * H),
                   min(W, (x + w / 2 + m * w) * W), min(H, (y + h / 2 + m * h) * H))
            crop = im.crop(tuple(map(int, box)))
            crop.thumbnail((320, 320))
            nama = f"{f.stem}_{j}.jpg"
            crop.save(OUT / "potongan" / nama, quality=90)
            recs.append({"id": nama, "file": f.name, "objek": j, "sumber": f.stem.split("-")[0], "kelas_label": KELAS[c]})
    pd.DataFrame(recs).to_csv(OUT / "daftar_potongan.csv", index=False)
    # lembar HTML mandiri (gambar disisipkan base64); kelas label DISEMBUNYIKAN agar penilai tidak terpengaruh
    rng.shuffle(recs)
    kartu = []
    for r in recs:
        b64 = base64.b64encode((OUT / "potongan" / r["id"]).read_bytes()).decode()
        opsi = "".join(f'<label><input type="radio" name="{r["id"]}" value="{v}">{v}</label> ' for v in
                       ["kaca", "plastik", "bukan_gelas", "ragu"])
        kartu.append(f'<div class="k"><img src="data:image/jpeg;base64,{b64}"><div>{r["id"]}</div>{opsi}</div>')
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Pemeriksaan label bahan</title><style>
body{{font-family:sans-serif}} .k{{display:inline-block;width:340px;margin:6px;vertical-align:top;border:1px solid #ccc;padding:6px}}
img{{max-width:320px;max-height:320px}}</style></head><body>
<h2>Pemeriksaan label bahan: {len(recs)} potongan</h2><p>Pilih bahan yang menurut Anda benar untuk setiap gelas,
tanpa melihat label asli. Setelah selesai klik tombol di bawah dan simpan sebagai penilaian.csv.</p>
<button onclick="unduh()">Unduh CSV</button><br>{''.join(kartu)}
<script>function unduh(){{let s="id,penilaian\\n";document.querySelectorAll('.k').forEach(k=>{{let id=k.querySelector('div').innerText;
let v=k.querySelector('input:checked');s+=id+","+(v?v.value:"")+"\\n"}});let a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([s],{{type:'text/csv'}}));a.download='penilaian.csv';a.click()}}</script></body></html>"""
    (OUT / "lembar_periksa.html").write_text(html, encoding="utf-8")
    print(f"{len(pilih)} gambar, {len(recs)} objek (kaca {n[1]}, plastik {n[0]}). Buka {OUT / 'lembar_periksa.html'}")


def ringkas() -> None:
    d = pd.read_csv(OUT / "daftar_potongan.csv").merge(pd.read_csv(OUT / "penilaian.csv"), on="id")
    d["bahan_label"] = d.kelas_label.map({"gelas_kaca": "kaca", "gelas_plastik": "plastik"})
    d["status"] = d.apply(lambda r: "benar" if r.penilaian == r.bahan_label else
                          ("ragu" if r.penilaian in ("ragu", "", None) or pd.isna(r.penilaian) else "salah"), axis=1)
    rows = []
    for (k, s), g in list(d.groupby(["kelas_label", "sumber"])) + [((k, "semua"), g) for k, g in d.groupby("kelas_label")]:
        salah = int((g.status == "salah").sum())
        rows.append({"kelas": k, "sumber": s, "objek": len(g), "salah": salah, "ragu": int((g.status == "ragu").sum()),
                     "tingkat_salah": salah / len(g), "CI95": cp(salah, len(g))})
    pd.DataFrame(rows).to_csv(OUT / "tingkat_kesalahan_label.csv", index=False)
    print(pd.DataFrame(rows).to_string())
    if (OUT / "penilaian_2.csv").exists():
        d2 = d.merge(pd.read_csv(OUT / "penilaian_2.csv"), on="id", suffixes=("", "_2"))
        po = (d2.penilaian == d2.penilaian_2).mean()
        cats = sorted(set(d2.penilaian.dropna()) | set(d2.penilaian_2.dropna()))
        pe = sum((d2.penilaian == c).mean() * (d2.penilaian_2 == c).mean() for c in cats)
        print(f"Kesepakatan dua penilai: {po:.3f}, Cohen's kappa {(po - pe) / (1 - pe):.3f}")
    img = d.groupby("file").status.agg(lambda s: "benar" if (s == "benar").all() else "tidak")
    img.rename("status").reset_index().to_csv(OUT / "label_terverifikasi.csv", index=False)
    print(f"label_terverifikasi.csv: {int((img == 'benar').sum())} dari {len(img)} gambar seluruh labelnya benar")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("langkah", choices=["buat", "ringkas"])
    ap.add_argument("--data", default="utama")
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    buat(a.data, a.target, a.seed) if a.langkah == "buat" else ringkas()
