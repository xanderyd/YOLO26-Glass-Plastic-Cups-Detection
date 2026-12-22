"""Angka tambahan untuk mengisi naskah revisi DSI dari run yang sudah dievaluasi (tanpa melatih ulang).

Keluaran di results/artikel/:
  tabel7_penemuan_bahan.csv   per benih y26s: gelas asli, ditemukan, benar, tertukar, recall/tertukar dengan CI eksak
  recall_per_ukuran.csv       recall per kelas dan ukuran (y26s, per benih) dengan CI eksak
  recall_besar_per_sumber.csv recall gelas besar per sumber (y26s benih 0)
  epoch.csv                   epoch terbaik dan epoch terakhir setiap run (penghentian dini)
  uji_negatif_per_kategori.csv kotak palsu pada data uji negatif per kategori objek mirip (semua run y26s)
  kurva_pr_f1_loss_y26s_b0.png Gambar 2 (PR dan F1 pada IoU 0,5, loss latih/validasi)
Pemakaian:  python scripts/analisis_artikel.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analisis_ulang_prediksi as A
from evaluasi import IOU_UTAMA, recs_dari_daftar
from umum import DATA_REVISI, HASIL, KELAS

UKURAN = ["kecil", "sedang", "besar"]


def recs_run(run: Path, data: str = "utama", imgsz: int = 960):
    d = DATA_REVISI / data
    kel = pd.read_csv(d / "pembagian.csv").set_index("file").kelompok_mirip.to_dict()
    return recs_dari_daftar(d / "daftar_test.txt", run / "uji" / "predictions.json", imgsz, kel)


def main():
    out = HASIL / "artikel"
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted((HASIL / "runs").glob("y26s_b*"))

    t7, uk, neg = [], [], []
    for run in runs:
        recs = recs_run(run)
        ev = json.loads((run / "evaluasi.json").read_text(encoding="utf-8"))
        t = A.ringkas_titik(recs, 0.25, IOU_UTAMA)
        s = A.ap_per_kelas(*A.kumpul_stat(recs), 2)
        a = A.ap_per_kelas(*A.kumpul_stat(recs, agnostik=True), 1)
        bs = ev["bootstrap_CI95"]
        for c, k in enumerate(KELAS):
            x = t[k]
            t7.append(dict(run=run.name, kelas=k, n=x["n"], ditemukan=x["ditemukan"], benar=x["tp"],
                           tertukar=x["tertukar"], recall=x["tp"] / x["n"], recall_CI=A.cp(x["tp"], x["n"]),
                           ditemukan_per_n=x["ditemukan"] / x["n"],
                           tertukar_bersyarat=x["tertukar"] / x["ditemukan"],
                           tertukar_bersyarat_CI=A.cp(x["tertukar"], x["ditemukan"]),
                           AP50=s["ap"][c, 0], AP50_CI=tuple(bs["AP50_" + ("plastik" if c == 0 else "kaca")])))
        n_all = sum(t[k]["n"] for k in KELAS)
        dit = sum(t[k]["ditemukan"] for k in KELAS)
        ben = sum(t[k]["tp"] for k in KELAS)
        t7.append(dict(run=run.name, kelas="tanpa_kelas", n=n_all, ditemukan=dit, benar=ben,
                       tertukar=dit - ben, recall=dit / n_all, recall_CI=A.cp(dit, n_all),
                       akurasi_bahan=ben / dit, akurasi_bahan_CI=A.cp(ben, dit),
                       AP50=a["ap"][0, 0], AP50_CI=tuple(bs["mAP50_tanpa_kelas"]),
                       fp_latar_per_gambar=t["fp_latar_per_gambar"]))

        n = A.nasib(recs, 0.25, IOU_UTAMA)
        g = np.concatenate([r["gcls"] for r in recs])
        h = np.concatenate([x["hasil"] for x in n])
        u = np.concatenate([r["ukuran"] for r in recs])
        src = np.concatenate([[r["sumber"]] * len(r["gcls"]) for r in recs])
        for c, k in enumerate(KELAS):
            for ui, un in enumerate(UKURAN):
                sel = (g == c) & (u == ui)
                if sel.any():
                    b = int((h[sel] == 0).sum())
                    uk.append(dict(run=run.name, kelas=k, ukuran=un, n=int(sel.sum()), benar=b,
                                   recall=b / sel.sum(), CI=A.cp(b, int(sel.sum())), ditafsirkan=bool(sel.sum() >= 10)))
        if run.name.endswith("b0"):
            rows = []
            for c, k in enumerate(KELAS):
                for s_ in np.unique(src):
                    sel = (g == c) & (u == 2) & (src == s_)
                    if sel.sum():
                        b = int((h[sel] == 0).sum())
                        rows.append(dict(kelas=k, sumber=s_, n_besar=int(sel.sum()), recall_besar=b / sel.sum(),
                                         CI=A.cp(b, int(sel.sum()))))
            pd.DataFrame(rows).to_csv(out / "recall_besar_per_sumber.csv", index=False)

            fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
            warna = ["#f47230", "#257de0", "#444444"]
            for c, k in enumerate(KELAS):
                rc, pr = s["prc"][c]
                ax[0].plot(rc, pr, color=warna[c], label=f"{k} (AP50 {s['ap'][c, 0]:.3f})")
                ax[1].plot(s["x"], s["F1"][c], color=warna[c], label=k)
            rc, pr = a["prc"][0]
            ax[0].plot(rc, pr, color=warna[2], ls="--", label=f"tanpa kelas (AP50 {a['ap'][0, 0]:.3f})")
            ax[0].set(xlabel="Recall", ylabel="Precision", title="(a) Kurva precision-recall (IoU 0,5)",
                      xlim=(0, 1), ylim=(0, 1.02))
            ax[1].plot(s["x"], s["F1"].mean(0), color=warna[2], ls="--", label="rata-rata")
            ax[1].axvline(0.25, color="grey", lw=0.8, ls=":")
            ax[1].set(xlabel="Ambang confidence", ylabel="F1", title="(b) F1 terhadap confidence", xlim=(0, 1), ylim=(0, 1))
            log = pd.read_csv(run / "results.csv")
            log.columns = [c.strip() for c in log.columns]
            for col, lab, ls in (("train/box_loss", "latih box", "-"), ("val/box_loss", "validasi box", "--"),
                                 ("train/cls_loss", "latih cls", "-"), ("val/cls_loss", "validasi cls", "--")):
                ax[2].plot(log.epoch, log[col], ls=ls, label=lab, color="#257de0" if "box" in col else "#f47230")
            ax[2].set(xlabel="Epoch", ylabel="Loss", title="(c) Loss latih dan validasi", ylim=(0, 3))
            ax2 = ax[2].twinx()
            ax2.plot(log.epoch, log["metrics/mAP50-95(B)"], color="#444444", lw=1, label="mAP50-95 validasi")
            ax2.set_ylim(0, 1)
            ax2.set_ylabel("mAP50-95 validasi")
            for x in ax:
                x.legend(frameon=False, fontsize=8)
                x.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(out / f"kurva_pr_f1_loss_{run.name}.png", dpi=200)
            plt.close(fig)

        # data uji negatif: urutan baris uji_negatif.csv mengikuti daftar_test.txt (nama berkas tidak tersimpan)
        nd = DATA_REVISI / "uji_negatif"
        files = [Path(l).name for l in (nd / "daftar_test.txt").read_text().splitlines() if l.strip()]
        kat = pd.read_csv(nd / "kategori.csv").set_index("file").kategori_mirip.to_dict()
        dn = pd.read_csv(run / "uji_negatif.csv")
        dn["file"] = files[: len(dn)]
        dn["kategori"] = dn.file.map(kat)
        dn["run"] = run.name
        neg.append(dn)

    pd.DataFrame(t7).to_csv(out / "tabel7_penemuan_bahan.csv", index=False)
    pd.DataFrame(uk).to_csv(out / "recall_per_ukuran.csv", index=False)
    dn = pd.concat(neg)
    dn.to_csv(out / "uji_negatif_semua_run.csv", index=False)
    rows = []
    for k in sorted({x for s_ in dn.kategori for x in str(s_).split(";") if x}):
        sub = dn[dn.kategori.str.split(";").apply(lambda v: k in v)]
        rows.append(dict(kategori=k, gambar=sub.file.nunique(), fp_plastik_per_gambar=sub.kotak_plastik.mean(),
                         fp_kaca_per_gambar=sub.kotak_kaca.mean()))
    rows.append(dict(kategori="semua", gambar=dn.file.nunique(), fp_plastik_per_gambar=dn.kotak_plastik.mean(),
                     fp_kaca_per_gambar=dn.kotak_kaca.mean()))
    pd.DataFrame(rows).to_csv(out / "uji_negatif_per_kategori.csv", index=False)

    ep = []
    for run in sorted((HASIL / "runs").glob("*")):
        f = run / "results.csv"
        if f.exists() and (run / "evaluasi.json").exists():
            log = pd.read_csv(f)
            log.columns = [c.strip() for c in log.columns]
            ep.append(dict(run=run.name, epoch_terbaik=int(log.loc[log["metrics/mAP50-95(B)"].idxmax(), "epoch"]),
                           epoch_terakhir=int(log.epoch.max()),
                           val_cls_loss_min_epoch=int(log.loc[log["val/cls_loss"].idxmin(), "epoch"]),
                           val_box_loss_min_epoch=int(log.loc[log["val/box_loss"].idxmin(), "epoch"])))
    pd.DataFrame(ep).to_csv(out / "epoch.csv", index=False)
    print("Selesai:", out)


if __name__ == "__main__":
    main()
