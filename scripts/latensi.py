"""Latensi inferensi semua model pada SATU perangkat (Tabel 6), agar sebanding antarmodel.

Waktu forward model saja (tanpa praproses/pascaproses), FP32, model sudah di-fuse, masukan acak berukuran
imgsz x imgsz sesuai percobaan:
  * GPU: batch 16, dilaporkan per gambar (median 50 ulangan setelah 20 pemanasan). Batch 1 di GPU laptop
    ternyata dibatasi overhead peluncuran kernel (±13 ms untuk semua varian), sehingga tidak membedakan model.
  * CPU: batch 1 (median 20 ulangan setelah 3 pemanasan), mewakili perangkat tepi tanpa GPU.
Pemakaian:  python scripts/latensi.py
Keluaran:  results/tabel/latensi.csv
"""
from __future__ import annotations

import json
import platform
import time

import numpy as np
import pandas as pd
import torch

from umum import HASIL


def ukur(model, x, n, warm, cuda):
    with torch.no_grad():
        for _ in range(warm):
            model(x)
        ts = []
        for _ in range(n):
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if cuda:
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def main():
    from ultralytics import YOLO

    torch.set_num_threads(max(1, torch.get_num_threads()))
    rows = []
    sudah = {}
    for run in sorted((HASIL / "runs").glob("*")):
        best = run / "weights" / "best.pt"
        if not (best.exists() and (run / "evaluasi.json").exists()):
            continue
        p = json.loads((run / "setelan.json").read_text()) if (run / "setelan.json").exists() else {}
        imgsz = int(p.get("cfg", {}).get("imgsz", 960))
        model_id = (p.get("model", "yolo26s.pt"), imgsz)
        if model_id not in sudah:   # arsitektur + ukuran sama -> latensi sama; ukur sekali saja
            m = YOLO(str(best)).model.float().eval().fuse()
            g = ukur(m.cuda(), torch.rand(16, 3, imgsz, imgsz, device="cuda"), 50, 20, True) / 16
            c = ukur(m.cpu(), torch.rand(1, 3, imgsz, imgsz), 20, 3, False)
            sudah[model_id] = (g, c)
        g, c = sudah[model_id]
        rows.append(dict(run=run.name, percobaan=run.name.rsplit("_b", 1)[0], model=model_id[0], imgsz=imgsz,
                         gpu_ms_per_gambar_b16=g, cpu_ms_b1=c))
        print(rows[-1])
    df = pd.DataFrame(rows)
    df["gpu"] = torch.cuda.get_device_name(0)
    df["cpu"] = platform.processor()
    df.to_csv(HASIL / "tabel" / "latensi.csv", index=False)


if __name__ == "__main__":
    main()
