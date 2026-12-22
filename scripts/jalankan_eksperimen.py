"""Melatih dan mengevaluasi semua percobaan di configs/eksperimen.yaml (di GPU, mis. RunPod RTX 4090).

Setiap run disimpan di results/runs/<nama>_b<benih>/. Run yang sudah punya weights/best.pt dan evaluasi.json
dilewati, sehingga skrip aman dijalankan ulang setelah pod mati.

Pemakaian:
  python scripts/jalankan_eksperimen.py --prioritas 1            # semua percobaan prioritas 1
  python scripts/jalankan_eksperimen.py --hanya y26s loso_1      # percobaan tertentu
  python scripts/jalankan_eksperimen.py --hanya-evaluasi         # evaluasi ulang tanpa melatih
Setelah selesai:  python scripts/ringkas_eksperimen.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from evaluasi import evaluasi_run
from umum import CFG_LATIH, DATA_REVISI, HASIL, WORKSPACE, augmentasi, workers_aman


UJI_ASAP = {}


def latih(p: dict, benih: int, run_dir: Path, device: str) -> Path:
    from ultralytics import YOLO

    best = run_dir / "weights" / "best.pt"
    if best.exists():
        print(f"  sudah dilatih: {best}")
        return best
    cfg = yaml.safe_load(CFG_LATIH.read_text(encoding="utf-8"))
    cfg.update(p.get("ubah", {}))
    cfg.update(UJI_ASAP)
    cfg.update(seed=benih, deterministic=True, data=str(DATA_REVISI / p["data"] / "data.yaml"), device=device,
               project=str(run_dir.parent), name=run_dir.name, exist_ok=True, workers=workers_aman(), plots=True)
    t0 = time.time()
    YOLO(p["model"]).train(augmentations=augmentasi(), **cfg)
    (run_dir / "waktu_latih_menit.txt").write_text(f"{(time.time() - t0) / 60:.1f}")
    (run_dir / "setelan.json").write_text(json.dumps({**p, "benih": benih, "cfg": cfg}, indent=2, default=str))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prioritas", type=int, default=1, help="jalankan percobaan dengan prioritas <= nilai ini")
    ap.add_argument("--hanya", nargs="*", default=None)
    ap.add_argument("--hanya-evaluasi", action="store_true")
    ap.add_argument("--device", default="0")
    ap.add_argument("--benih", nargs="*", type=int, default=None, help="batasi ke benih tertentu (mis. --benih 0)")
    ap.add_argument("--uji-asap", action="store_true",
                    help="uji cepat alur kerja di CPU: 1 epoch, 30%% data, 320 px (hasil TIDAK untuk artikel)")
    args = ap.parse_args()
    if args.uji_asap:
        UJI_ASAP.update(epochs=1, fraction=0.3, imgsz=320, batch=4, amp=False)
        global HASIL
        HASIL = HASIL / "_uji_asap"
    daftar = yaml.safe_load((WORKSPACE / "configs" / "eksperimen.yaml").read_text(encoding="utf-8"))
    for p in daftar["percobaan"]:
        if args.hanya is not None and p["nama"] not in args.hanya:
            continue
        if args.hanya is None and p["prioritas"] > args.prioritas:
            continue
        if not (DATA_REVISI / p["data"] / "data.yaml").exists():
            raise FileNotFoundError(f"{p['data']} belum dibuat. Jalankan audit_data.py lalu buat_split_revisi.py")
        for b in p.get("benih", daftar["benih"]):
            if args.benih is not None and b not in args.benih:
                continue
            run_dir = HASIL / "runs" / f"{p['nama']}_b{b}"
            if args.uji_asap:
                p = {**p, "ubah": {**p.get("ubah", {}), "imgsz": 320}}
            print(f"\n=== {run_dir.name} ===")
            best = run_dir / "weights" / "best.pt"
            if not args.hanya_evaluasi:
                best = latih(p, b, run_dir, args.device)
            if best.exists() and (args.hanya_evaluasi or not (run_dir / "evaluasi.json").exists()):
                evaluasi_run(best, p, run_dir, args.device, B=50 if args.uji_asap else 1000)


if __name__ == "__main__":
    main()
