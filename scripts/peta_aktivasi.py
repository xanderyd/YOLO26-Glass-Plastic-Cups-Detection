"""Analisis visual (Reviewer A6): peta aktivasi EigenCAM pada backbone dan neck YOLO26s.

EigenCAM tidak memerlukan gradien kelas: peta diambil dari komponen utama pertama aktivasi sebuah lapisan,
sehingga cocok untuk detektor tanpa NMS. Peta ini hanya ILUSTRASI daerah yang aktif, bukan bukti kausal
bahwa model memakai ciri bahan tertentu. Untuk tiap gambar disimpan: gambar + kotak prediksi + peta lapisan
10 (C2PSA, akhir backbone), 16 (neck P3), dan 19 (neck P4).

Pemakaian:
  python scripts/peta_aktivasi.py --bobot results/runs/y26s_b0/weights/best.pt --data utama --n 12
Keluaran:  results/peta_aktivasi/<run>/*.jpg dan ringkasan rasio energi di dalam kotak (energi_dalam_kotak.csv)
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from umum import DATA_REVISI, HASIL, KELAS, label_dari_gambar

LAPISAN = {10: "C2PSA (backbone)", 16: "neck P3", 19: "neck P4"}


def eigencam(act: torch.Tensor) -> np.ndarray:
    a = act[0].float().cpu().numpy()                       # C x H x W
    c, h, w = a.shape
    m = a.reshape(c, -1).T
    m = m - m.mean(0)
    _, _, vt = np.linalg.svd(m, full_matrices=False)
    cam = (m @ vt[0]).reshape(h, w)
    if cam.max() < -cam.min():                               # tanda komponen utama sembarang
        cam = -cam
    cam = np.maximum(cam, 0)
    return cam / (cam.max() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bobot", type=Path, required=True)
    ap.add_argument("--data", default="utama")
    ap.add_argument("--n", type=int, default=12, help="gambar per kelas")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox

    yolo = YOLO(str(args.bobot))
    net = yolo.model.eval()
    dev = next(net.parameters()).device
    files = [Path(l) for l in (DATA_REVISI / args.data / "daftar_test.txt").read_text().splitlines() if l.strip()]
    per_kelas = {0: [], 1: []}
    for f in files:
        lbl = label_dari_gambar(f)
        cls = {int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()} if lbl.exists() else set()
        for c in cls:
            per_kelas[c].append(f)
    rng = random.Random(args.seed)
    out = HASIL / "peta_aktivasi" / args.bobot.parent.parent.name
    out.mkdir(parents=True, exist_ok=True)
    acts, hooks = {}, []
    for i in LAPISAN:
        hooks.append(net.model[i].register_forward_hook(lambda m, inp, o, i=i: acts.__setitem__(i, o)))
    rows = []
    for c, fs in per_kelas.items():
        for f in rng.sample(fs, min(args.n, len(fs))):
            img0 = cv2.imread(str(f))
            img = LetterBox((args.imgsz, args.imgsz), auto=False)(image=img0)
            dev = next(net.parameters()).device              # predict() memindahkan model ke GPU setelah gambar pertama
            x = torch.from_numpy(img[:, :, ::-1].transpose(2, 0, 1).copy()).float().div(255)[None].to(dev)
            with torch.no_grad():
                net(x.half() if next(net.parameters()).dtype == torch.float16 else x)
            r = yolo.predict(img, imgsz=args.imgsz, conf=0.25, verbose=False)[0]
            tiles = [r.plot()]
            mask = np.zeros(img.shape[:2], bool)
            for b in r.boxes.xyxy.int().tolist():
                mask[b[1]:b[3], b[0]:b[2]] = True
            for i, nama in LAPISAN.items():
                cam = cv2.resize(eigencam(acts[i]), (img.shape[1], img.shape[0]))
                rows.append({"file": f.name, "kelas": KELAS[c], "lapisan": nama,
                             "energi_dalam_kotak": float(cam[mask].sum() / (cam.sum() + 1e-9)) if mask.any() else np.nan,
                             "luas_kotak": float(mask.mean())})
                heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
                t = cv2.addWeighted(img, 0.5, heat, 0.5, 0)
                cv2.putText(t, nama, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                tiles.append(t)
            cv2.imwrite(str(out / f"{KELAS[c]}_{f.stem}.jpg"), cv2.resize(np.hstack(tiles), None, fx=0.5, fy=0.5))
    for h in hooks:
        h.remove()
    df = pd.DataFrame(rows)
    df.to_csv(out / "energi_dalam_kotak.csv", index=False)
    print(df.groupby(["kelas", "lapisan"])[["energi_dalam_kotak", "luas_kotak"]].mean())
    print(f"Gambar disimpan di {out}")


if __name__ == "__main__":
    main()
