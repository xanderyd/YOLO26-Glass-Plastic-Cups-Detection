"""Evaluasi satu run dengan satu aturan untuk semua percobaan (Reviewer A4, A8, A9, A11, A3).

Untuk setiap run:
  1. model.val(split=test, save_json=True)  -> mAP resmi Ultralytics + predictions.json (conf >= 0,001)
  2. dari predictions.json (implementasi ulang yang sudah dicocokkan dengan Ultralytics 8.4.70):
     mAP per kelas dan tanpa kelas, P/R/F1 pada confidence 0,25 dan IoU 0,5, tingkat tertukar dengan dua
     penyebut, akurasi bahan bersyarat, kotak palsu per gambar, per sumber, selang bootstrap per kelompok foto
  3. kotak palsu pada data uji negatif (objek mirip tanpa gelas), per kategori objek
  4. bila results/audit_label/label_terverifikasi.csv ada: metrik pada subset berlabel terverifikasi
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import analisis_ulang_prediksi as A
from umum import DATA_REVISI, GROUP_RX, HASIL, label_dari_gambar, workers_aman

IOU_UTAMA = 0.5   # revisi: IoU 0,5 (bukan 0,45) agar sama dengan definisi mAP50


def recs_dari_daftar(daftar: Path, pred_json: Path, imgsz: int, kelompok: dict[str, str] | None = None) -> list[dict]:
    pred = {}
    for d in json.loads(pred_json.read_text(encoding="utf-8")):
        x, y, w, h = d["bbox"]
        pred.setdefault(str(d["image_id"]), []).append((x, y, x + w, y + h, int(d["category_id"]) - 1, d["score"]))
    recs = []
    for line in daftar.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        p = Path(line.strip())
        W, H = Image.open(p).size
        lbl = label_dari_gambar(p)
        rows = [l.split() for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()] if lbl.exists() else []
        g = np.array(rows, float).reshape(-1, 5)
        gxyxy = np.stack([(g[:, 1] - g[:, 3] / 2) * W, (g[:, 2] - g[:, 4] / 2) * H,
                          (g[:, 1] + g[:, 3] / 2) * W, (g[:, 2] + g[:, 4] / 2) * H], 1)
        pr = np.array(pred.get(p.stem, []), float).reshape(-1, 6)
        s = imgsz / max(W, H)
        luas = (gxyxy[:, 2] - gxyxy[:, 0]) * (gxyxy[:, 3] - gxyxy[:, 1]) * s * s
        m = GROUP_RX.match(p.stem)
        recs.append(dict(file=p.name, stem=p.stem, sumber=p.stem.split("-", 1)[0],
                         kelompok=(kelompok or {}).get(p.name, m.group(1) if m else p.stem),
                         gxyxy=gxyxy, gcls=g[:, 0].astype(int), pxyxy=pr[:, :4], pcls=pr[:, 4].astype(int),
                         conf=pr[:, 5], ukuran=np.digitize(luas, A.BATAS_UKURAN)))
    return recs


def ringkas(recs: list[dict]) -> dict:
    m = A.metrik_inti(recs, IOU_UTAMA)
    t = A.ringkas_titik(recs, 0.25, IOU_UTAMA)
    for k in A.KELAS:
        x = t[k]
        if x["n"]:
            x["tertukar_per_gt"] = x["tertukar"] / x["n"]
            x["tertukar_per_ditemukan"] = x["tertukar"] / x["ditemukan"] if x["ditemukan"] else np.nan
            x["tertukar_per_ditemukan_CI95"] = A.cp(x["tertukar"], x["ditemukan"]) if x["ditemukan"] else None
    return {"metrik": m, "titik_conf025_iou050": t}


def evaluasi_run(best: Path, p: dict, run_dir: Path, device: str = "0", B: int = 1000) -> dict:
    from ultralytics import YOLO

    data_dir = DATA_REVISI / p["data"]
    imgsz = p.get("ubah", {}).get("imgsz", 960)
    model = YOLO(str(best))
    v = model.val(data=str(data_dir / "data.yaml"), split="test", imgsz=imgsz, batch=16, device=device,
                  save_json=True, plots=True, workers=workers_aman(), project=str(run_dir), name="uji", exist_ok=True)
    resmi = {"precision": float(v.box.mp), "recall": float(v.box.mr), "mAP50": float(v.box.map50),
             "mAP50_95": float(v.box.map), "ms_inferensi": float(v.speed["inference"])}
    kelompok = pd.read_csv(data_dir / "pembagian.csv").set_index("file").kelompok_mirip.to_dict()
    recs = recs_dari_daftar(data_dir / "daftar_test.txt", Path(v.save_dir) / "predictions.json", imgsz, kelompok)
    out = {"run": run_dir.name, "percobaan": p["nama"], "data": p["data"], "resmi_ultralytics": resmi,
           "semua": ringkas(recs)}
    out["per_sumber"] = {s: ringkas([r for r in recs if r["sumber"] == s]) for s in sorted({r["sumber"] for r in recs})}
    bs = A.bootstrap(recs, B, iou_thr=IOU_UTAMA)
    out["bootstrap_CI95"] = {k: [float(bs[k].quantile(0.025)), float(bs[k].quantile(0.975))] for k in bs.columns}

    # subset berlabel terverifikasi (A3)
    ver = HASIL / "audit_label" / "label_terverifikasi.csv"
    if ver.exists():
        ok = set(pd.read_csv(ver).query("status == 'benar'").file)   # hanya gambar yang seluruh labelnya dinilai benar
        sub = [r for r in recs if r["file"] in ok]
        if sub:
            out["subset_terverifikasi"] = ringkas(sub)
            out["subset_terverifikasi"]["gambar"] = len(sub)

    # data uji negatif (A9)
    neg = DATA_REVISI / "uji_negatif"
    if (neg / "daftar_test.txt").exists():
        kat = pd.read_csv(neg / "kategori.csv").set_index("file").kategori_mirip.to_dict()
        rows = []
        files = [l for l in (neg / "daftar_test.txt").read_text().splitlines() if l.strip()]
        for i in range(0, len(files), 32):
            for r in model.predict(files[i:i + 32], imgsz=imgsz, conf=0.25, device=device, verbose=False):
                c = r.boxes.cls.int().tolist()
                rows.append({"file": Path(r.path).name, "kotak_plastik": c.count(0), "kotak_kaca": c.count(1),
                             "kategori": kat.get(Path(r.path).name, "")})
        dn = pd.DataFrame(rows)
        dn.to_csv(run_dir / "uji_negatif.csv", index=False)
        dn["kotak"] = dn.kotak_plastik + dn.kotak_kaca
        per_kat = {}
        for k in sorted({x for s in dn.kategori for x in s.split(";") if x}):
            sub = dn[dn.kategori.str.contains(k, regex=False)]
            per_kat[k] = {"gambar": len(sub), "kotak_per_gambar": float(sub.kotak.mean()),
                          "gambar_dengan_kotak": float((sub.kotak > 0).mean())}
        out["uji_negatif"] = {"gambar": len(dn), "kotak_per_gambar": float(dn.kotak.mean()),
                              "gambar_dengan_kotak_palsu": float((dn.kotak > 0).mean()),
                              "kotak_plastik": int(dn.kotak_plastik.sum()), "kotak_kaca": int(dn.kotak_kaca.sum()),
                              "per_kategori": per_kat}

    (run_dir / "evaluasi.json").write_text(json.dumps(out, indent=2, default=lambda o: o.tolist()
                                           if hasattr(o, "tolist") else float(o)), encoding="utf-8")
    print(f"  mAP50 {resmi['mAP50']:.3f} | mAP50-95 {resmi['mAP50_95']:.3f} | tanpa kelas "
          f"{out['semua']['metrik']['mAP50_tanpa_kelas']:.3f} | akurasi bahan bersyarat "
          f"{out['semua']['metrik']['akurasi_bahan_bersyarat']:.3f}")
    return out
