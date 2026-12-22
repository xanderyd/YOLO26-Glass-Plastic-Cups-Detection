"""Analisis ulang prediksi data uji YOLO26s (tanpa GPU, tanpa pelatihan ulang).

Menjawab catatan Reviewer A yang cukup dihitung dari prediksi yang sudah ada:
  A4  selang kepercayaan (Clopper-Pearson dan bootstrap per kelompok foto)
  A8  mAP tanpa kelas (gelas vs bukan gelas), akurasi bahan bersyarat, kurva PR dan F1 terhadap confidence,
      sensitivitas terhadap ambang confidence dan IoU (0,45 vs 0,50)
  A9  kotak palsu per gambar
  A11 asal angka P 0,893 dan R 0,805 (titik F1 maksimum Ultralytics) vs Tabel 4 (confidence 0,25)
  A5  evaluasi ulang pada data uji yang sudah dibersihkan dari gambar hampir sama (perceptual hash)

Masukan (folder --data):
  meta.csv          satu baris per gambar: split, file, W, H, labels (YOLO, dipisah '|')
  predictions.json  keluaran model.val(save_json=True) pada split test (conf >= 0,001)
  phash_pairs.csv   pasangan gambar dengan jarak Hamming pHash <= 10 (dari audit_data.py)
  results.csv       log pelatihan Ultralytics
Keluaran: folder --out berisi CSV, JSON ringkasan, dan grafik PNG.

Pemakaian:  python analisis_ulang_prediksi.py --data ../results/audit --out ../results/analisis_ulang
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

KELAS = ["gelas_plastik", "gelas_kaca"]
IOU_THR = np.linspace(0.5, 0.95, 10)
GROUP_RX = re.compile(r"^(.+?)_\d+$")
BATAS_UKURAN = (32 ** 2, 96 ** 2)
IMGSZ = 960


# ----------------------------------------------------------------------------- data
def muat(data: Path):
    meta = pd.read_csv(data / "meta.csv")
    test = meta[meta.split == "test"].reset_index(drop=True)
    pred = {}
    for d in json.loads((data / "predictions.json").read_text(encoding="utf-8")):
        x, y, w, h = d["bbox"]
        pred.setdefault(str(d["image_id"]), []).append((x, y, x + w, y + h, int(d["category_id"]) - 1, d["score"]))
    recs = []
    for _, r in test.iterrows():
        stem = Path(r.file).stem
        W, H = r.W, r.H
        g = np.array([[float(v) for v in l.split()] for l in str(r.labels).split("|")]
                     if isinstance(r.labels, str) and r.labels.strip() else np.zeros((0, 5))).reshape(-1, 5)
        gxyxy = np.stack([(g[:, 1] - g[:, 3] / 2) * W, (g[:, 2] - g[:, 4] / 2) * H,
                          (g[:, 1] + g[:, 3] / 2) * W, (g[:, 2] + g[:, 4] / 2) * H], 1)
        p = np.array(pred.get(stem, []), float).reshape(-1, 6)
        s = IMGSZ / max(W, H)
        luas = (gxyxy[:, 2] - gxyxy[:, 0]) * (gxyxy[:, 3] - gxyxy[:, 1]) * s * s
        m = GROUP_RX.match(stem)
        recs.append(dict(file=r.file, stem=stem, sumber=stem.split("-", 1)[0], kelompok=m.group(1) if m else stem,
                         gxyxy=gxyxy, gcls=g[:, 0].astype(int), pxyxy=p[:, :4], pcls=p[:, 4].astype(int),
                         conf=p[:, 5], ukuran=np.digitize(luas, BATAS_UKURAN)))
    return meta, recs


def iou_m(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


# ------------------------------------------------------------- AP gaya Ultralytics
def _match(iou, ok):
    """Sama dengan BaseValidator.match_predictions: kolom = 10 ambang IoU."""
    correct = np.zeros((iou.shape[1], len(IOU_THR)), bool)
    iou = iou * ok
    for i, t in enumerate(IOU_THR):
        m = np.array(np.nonzero(iou >= t)).T
        if len(m):
            if len(m) > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def _compute_ap(rec, prec):
    # sama dengan ultralytics 8.4.70 utils/metrics.py::compute_ap (sentinel ganda di ujung kurva)
    mrec = np.concatenate(([0.0], rec, [rec[-1] if len(rec) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return np.trapezoid(np.interp(x, mrec, mpre), x)


def kumpul_stat(recs, agnostik=False):
    tp, conf, pcls, tcls = [], [], [], []
    for r in recs:
        g = np.zeros_like(r["gcls"]) if agnostik else r["gcls"]
        p = np.zeros_like(r["pcls"]) if agnostik else r["pcls"]
        iou = iou_m(r["gxyxy"], r["pxyxy"])
        tp.append(_match(iou, g[:, None] == p[None, :]) if len(p) else np.zeros((0, 10), bool))
        conf.append(r["conf"]), pcls.append(p), tcls.append(g)
    return [np.concatenate(x) for x in (tp, conf, pcls, tcls)]


def ap_per_kelas(tp, conf, pcls, tcls, nc):
    """Kembalikan ap (nc,10), kurva P/R/F1 terhadap confidence (nc,1000), dan titik F1 maksimum."""
    i = np.argsort(-conf)
    tp, conf, pcls = tp[i], conf[i], pcls[i]
    x = np.linspace(0, 1, 1000)
    ap = np.zeros((nc, 10))
    P = np.zeros((nc, 1000))
    R = np.zeros((nc, 1000))
    prc = []
    for c in range(nc):
        sel = pcls == c
        nl = (tcls == c).sum()
        if sel.sum() == 0 or nl == 0:
            prc.append((np.array([0]), np.array([0])))
            continue
        fpc = (1 - tp[sel]).cumsum(0)
        tpc = tp[sel].cumsum(0)
        rec = tpc / (nl + 1e-16)
        pre = tpc / (tpc + fpc)
        R[c] = np.interp(-x, -conf[sel], rec[:, 0], left=0)
        P[c] = np.interp(-x, -conf[sel], pre[:, 0], left=1)
        for j in range(10):
            ap[c, j] = _compute_ap(rec[:, j], pre[:, j])
        prc.append((rec[:, 0], pre[:, 0]))
    F1 = 2 * P * R / (P + R + 1e-16)
    # Ultralytics: F1 rata-rata kelas dihaluskan (box filter 0,1) lalu diambil indeks maksimumnya
    nf = round(len(F1.mean(0)) * 0.1 * 2) // 2 + 1
    yp = np.concatenate((np.ones(nf // 2) * F1.mean(0)[0], F1.mean(0), np.ones(nf // 2) * F1.mean(0)[-1]))
    f1s = np.convolve(yp, np.ones(nf) / nf, mode="valid")
    k = f1s.argmax()
    return dict(ap=ap, P=P, R=R, F1=F1, x=x, idx_maks=k, conf_maks=x[k], P_maks=P[:, k], R_maks=R[:, k], prc=prc)


# ---------------------------------------------------- nasib tiap objek pada ambang tetap
def nasib(recs, conf_thr=0.25, iou_thr=0.45):
    """Seperti ConfusionMatrix Ultralytics: 0 benar, 1 tertukar, 2 terlewat; juga kotak palsu per gambar."""
    out = []
    for r in recs:
        keep = r["conf"] > conf_thr
        pc, pb = r["pcls"][keep], r["pxyxy"][keep]
        iou = iou_m(r["gxyxy"], pb)
        h = np.full(len(r["gcls"]), 2)
        m = np.zeros((0, 3))
        xx = np.nonzero(iou > iou_thr)
        if len(xx[0]):
            m = np.stack([xx[0], xx[1], iou[xx[0], xx[1]]], 1)
            if len(m) > 1:
                m = m[m[:, 2].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[m[:, 2].argsort()[::-1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
        for gi, pi in m[:, :2].astype(int):
            h[gi] = 0 if pc[pi] == r["gcls"][gi] else 1
        used = set(m[:, 1].astype(int).tolist())
        fp = np.zeros(2, int)
        for pi, c in enumerate(pc):
            if pi not in used:
                fp[c] += 1
        out.append(dict(hasil=h, fp=fp))
    return out


def ringkas_titik(recs, conf_thr=0.25, iou_thr=0.45):
    n = nasib(recs, conf_thr, iou_thr)
    g = np.concatenate([r["gcls"] for r in recs])
    h = np.concatenate([x["hasil"] for x in n])
    fp = np.sum([x["fp"] for x in n], 0)
    res = {}
    for c, k in enumerate(KELAS):
        sel = g == c
        tp = int(((h == 0) & sel).sum())
        sw = int(((h == 1) & sel).sum())
        fn = int(sel.sum()) - tp
        # FP kelas c = kotak latar berlabel c + objek kelas lain yang ditebak c
        fpc = int(fp[c]) + int(((h == 1) & (g == 1 - c)).sum())
        p = tp / (tp + fpc) if tp + fpc else 0.0
        rr = tp / sel.sum() if sel.sum() else 0.0
        res[k] = dict(n=int(sel.sum()), tp=tp, tertukar=sw, terlewat=int(((h == 2) & sel).sum()), fp=fpc,
                      fp_latar=int(fp[c]), precision=p, recall=rr, f1=2 * p * rr / (p + rr) if p + rr else 0.0,
                      ditemukan=tp + sw)
    res["fp_latar_per_gambar"] = float(fp.sum() / len(recs))
    return res


def cp(k, n, a=0.05):
    """Selang eksak Clopper-Pearson 95%."""
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return round(float(lo), 4), round(float(hi), 4)


def metrik_inti(recs, iou_thr=0.45):
    s = ap_per_kelas(*kumpul_stat(recs), 2)
    a = ap_per_kelas(*kumpul_stat(recs, agnostik=True), 1)
    t = ringkas_titik(recs, 0.25, iou_thr)
    pl, kc = t["gelas_plastik"], t["gelas_kaca"]
    ada = [c for c in range(2) if (np.concatenate([r["gcls"] for r in recs]) == c).any()]  # kelas yang ada (Ultralytics)
    return {
        "mAP50": s["ap"][ada, 0].mean(), "mAP50_95": s["ap"][ada].mean(),
        "AP50_plastik": s["ap"][0, 0], "AP50_kaca": s["ap"][1, 0],
        "mAP50_tanpa_kelas": a["ap"][0, 0], "mAP50_95_tanpa_kelas": a["ap"][0].mean(),
        "recall_plastik": pl["recall"], "recall_kaca": kc["recall"],
        "precision_plastik": pl["precision"], "precision_kaca": kc["precision"],
        "tertukar_plastik_per_gt": pl["tertukar"] / pl["n"] if pl["n"] else np.nan,
        "tertukar_kaca_per_gt": kc["tertukar"] / kc["n"] if kc["n"] else np.nan,
        "akurasi_bahan_bersyarat": (pl["tp"] + kc["tp"]) / max(1, pl["ditemukan"] + kc["ditemukan"]),
        "fp_latar_per_gambar": t["fp_latar_per_gambar"],
    }


def bootstrap(recs, B=2000, seed=0, iou_thr=0.45):
    grup = {}
    for i, r in enumerate(recs):
        grup.setdefault(r["kelompok"], []).append(i)
    keys = list(grup)
    rng = np.random.default_rng(seed)
    hasil = []
    for _ in range(B):
        pick = rng.choice(len(keys), len(keys), replace=True)
        sub = [recs[i] for k in pick for i in grup[keys[k]]]
        hasil.append(metrik_inti(sub, iou_thr))
    return pd.DataFrame(hasil)


# ------------------------------------------------------------------------------ main
def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--data", type=Path, required=True)
    ap_.add_argument("--out", type=Path, required=True)
    ap_.add_argument("--B", type=int, default=2000)
    ap_.add_argument("--hamming", type=int, default=6, help="ambang pHash untuk 'hampir sama'")
    args = ap_.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta, recs = muat(args.data)
    R = {}

    # 1) Reproduksi angka utama dan asal P 0,893 / R 0,805
    s = ap_per_kelas(*kumpul_stat(recs), 2)
    R["reproduksi"] = dict(mAP50=s["ap"][:, 0].mean(), mAP50_95=s["ap"].mean(),
                           conf_titik_F1_maks=float(s["conf_maks"]),
                           P_per_kelas_titik_F1_maks=s["P_maks"].tolist(), R_per_kelas_titik_F1_maks=s["R_maks"].tolist(),
                           P_rata=float(s["P_maks"].mean()), R_rata=float(s["R_maks"].mean()))

    # 2) Tanpa kelas + akurasi bahan bersyarat
    a = ap_per_kelas(*kumpul_stat(recs, agnostik=True), 1)
    t = ringkas_titik(recs)
    R["tanpa_kelas"] = dict(AP50=a["ap"][0, 0], AP50_95=a["ap"][0].mean())
    R["titik_conf025_iou045"] = t
    for k in KELAS:
        x = t[k]
        x["tertukar_per_gt_CI95"] = cp(x["tertukar"], x["n"])
        x["tertukar_per_ditemukan"] = x["tertukar"] / x["ditemukan"]
        x["tertukar_per_ditemukan_CI95"] = cp(x["tertukar"], x["ditemukan"])
        x["recall_CI95_eksak"] = cp(x["tp"], x["n"])
    ditemukan = sum(t[k]["ditemukan"] for k in KELAS)
    benar = sum(t[k]["tp"] for k in KELAS)
    R["akurasi_bahan_bersyarat"] = dict(benar=benar, ditemukan=ditemukan, akurasi=benar / ditemukan,
                                        CI95=cp(benar, ditemukan))

    # 3) Sensitivitas ambang
    rows = []
    for iou in (0.45, 0.5):
        for c in (0.1, 0.25, 0.4, 0.5, 0.6):
            tt = ringkas_titik(recs, c, iou)
            rows.append(dict(iou=iou, conf=c, **{f"{k}_{m}": tt[k][m] for k in KELAS
                                                  for m in ("recall", "precision", "tertukar", "terlewat", "fp_latar")},
                             fp_latar_per_gambar=tt["fp_latar_per_gambar"]))
    pd.DataFrame(rows).to_csv(out / "sensitivitas_ambang.csv", index=False)

    # 4) Per sumber: hitungan dan selang eksak
    rows = []
    for src in sorted({r["sumber"] for r in recs}):
        sub = [r for r in recs if r["sumber"] == src]
        tt = ringkas_titik(sub)
        for k in KELAS:
            x = tt[k]
            if x["n"]:
                rows.append(dict(sumber=src, gambar=len(sub), kelas=k, n=x["n"], benar=x["tp"], tertukar=x["tertukar"],
                                 terlewat=x["terlewat"], recall=x["recall"], recall_CI=cp(x["tp"], x["n"]),
                                 tertukar_CI=cp(x["tertukar"], x["n"]), fp_latar=x["fp_latar"]))
    pd.DataFrame(rows).to_csv(out / "per_sumber_dengan_CI.csv", index=False)

    # 5) Ukuran objek dengan selang eksak (hanya untuk laporan; sel < 10 objek tidak ditafsirkan)
    n = nasib(recs)
    g = np.concatenate([r["gcls"] for r in recs])
    h = np.concatenate([x["hasil"] for x in n])
    u = np.concatenate([r["ukuran"] for r in recs])
    src = np.concatenate([[r["sumber"]] * len(r["gcls"]) for r in recs])
    rows = []
    for c, k in enumerate(KELAS):
        for ui, un in enumerate(["kecil", "sedang", "besar"]):
            sel = (g == c) & (u == ui)
            if sel.any():
                rows.append(dict(kelas=k, ukuran=un, n=int(sel.sum()), benar=int((h[sel] == 0).sum()),
                                 recall=(h[sel] == 0).mean(), CI=cp(int((h[sel] == 0).sum()), int(sel.sum())),
                                 ditafsirkan=bool(sel.sum() >= 10)))
    pd.DataFrame(rows).to_csv(out / "recall_per_ukuran_CI.csv", index=False)
    # recall gelas besar saja per sumber (mengendalikan ukuran)
    rows = []
    for c, k in enumerate(KELAS):
        for s_ in np.unique(src):
            sel = (g == c) & (u == 2) & (src == s_)
            if sel.sum():
                rows.append(dict(kelas=k, sumber=s_, n_besar=int(sel.sum()), recall_besar=(h[sel] == 0).mean(),
                                 CI=cp(int((h[sel] == 0).sum()), int(sel.sum()))))
    pd.DataFrame(rows).to_csv(out / "recall_besar_per_sumber.csv", index=False)

    # 6) Kebocoran antar-foto: buang gambar uji yang punya pasangan hampir sama di train/val
    pairs = pd.read_csv(args.data / "phash_pairs.csv")
    pairs = pairs[pairs.hamming <= args.hamming]
    bocor = set()
    for _, p in pairs.iterrows():
        if p.a_split == "test" and p.b_split != "test":
            bocor.add(p.a)
        if p.b_split == "test" and p.a_split != "test":
            bocor.add(p.b)
    bersih = [r for r in recs if r["file"] not in bocor]
    R["kebocoran"] = dict(ambang_hamming=args.hamming, gambar_uji_bocor=len(bocor),
                          per_sumber=pd.Series([b.split("-")[0] for b in bocor]).value_counts().to_dict(),
                          pasangan_lintas_sumber=int((pairs.a.str.split("-").str[0]
                                                      != pairs.b.str.split("-").str[0]).sum()),
                          metrik_semua=metrik_inti(recs), metrik_bersih=metrik_inti(bersih), n_bersih=len(bersih))
    # per sumber setelah dibersihkan
    rows = []
    for s_ in sorted({r["sumber"] for r in recs}):
        a1 = [r for r in recs if r["sumber"] == s_]
        a2 = [r for r in bersih if r["sumber"] == s_]
        m1, m2 = metrik_inti(a1), metrik_inti(a2)
        rows.append(dict(sumber=s_, gambar=len(a1), gambar_bersih=len(a2), mAP50=m1["mAP50"], mAP50_bersih=m2["mAP50"],
                         mAP50_95=m1["mAP50_95"], mAP50_95_bersih=m2["mAP50_95"],
                         mAP50_tanpa_kelas=m1["mAP50_tanpa_kelas"]))
    pd.DataFrame(rows).to_csv(out / "per_sumber_sebelum_sesudah_pembersihan.csv", index=False)

    # 7) Bootstrap per kelompok foto
    bs = bootstrap(recs, args.B)
    titik = metrik_inti(recs)
    ci = pd.DataFrame({"nilai": titik, "CI2.5": bs.quantile(0.025), "CI97.5": bs.quantile(0.975)})
    ci.to_csv(out / "bootstrap_CI95.csv")
    R["bootstrap"] = ci.round(4).to_dict()

    # 8) Kotak palsu per gambar (latar) + gambar tanpa gelas
    neg = [r for r in recs if len(r["gcls"]) == 0]
    R["kotak_palsu"] = dict(per_gambar=t["fp_latar_per_gambar"], gambar_negatif_uji=len(neg))

    # 9) Grafik: PR, F1-confidence, kurva loss
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    warna = ["#f47230", "#257de0", "#444444"]
    for c, k in enumerate(KELAS):
        rc, pr = s["prc"][c]
        ax[0].plot(rc, pr, color=warna[c], label=f"{k} (AP50 {s['ap'][c, 0]:.3f})")
        ax[1].plot(s["x"], s["F1"][c], color=warna[c], label=k)
    rc, pr = a["prc"][0]
    ax[0].plot(rc, pr, color=warna[2], ls="--", label=f"tanpa kelas (AP50 {a['ap'][0, 0]:.3f})")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="(a) Kurva precision-recall (IoU 0,5)", xlim=(0, 1), ylim=(0, 1.02))
    ax[1].plot(s["x"], s["F1"].mean(0), color=warna[2], ls="--", label="rata-rata")
    ax[1].axvline(0.25, color="grey", lw=0.8, ls=":")
    ax[1].set(xlabel="Ambang confidence", ylabel="F1", title="(b) F1 terhadap confidence", xlim=(0, 1), ylim=(0, 1))
    log = pd.read_csv(args.data / "results.csv")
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
    fig.savefig(out / "kurva_pr_f1_loss.png", dpi=200)
    R["log_pelatihan"] = dict(epoch_terbaik=int(log.loc[log["metrics/mAP50-95(B)"].idxmax(), "epoch"]),
                              val_box_loss_min_epoch=int(log.loc[log["val/box_loss"].idxmin(), "epoch"]),
                              val_cls_loss_min_epoch=int(log.loc[log["val/cls_loss"].idxmin(), "epoch"]),
                              val_box_loss_e100=float(log.loc[log.epoch == 100, "val/box_loss"].iloc[0]),
                              val_box_loss_e150=float(log["val/box_loss"].iloc[-1]),
                              map5095_e120=float(log.loc[log.epoch == 120, "metrics/mAP50-95(B)"].iloc[0]),
                              map5095_e150=float(log["metrics/mAP50-95(B)"].iloc[-1]))

    # 10) Resolusi asli (gambar 640x640 yang diperbesar ke 960)
    meta["sumber"] = meta.file.str.split("-").str[0]
    meta["640x640"] = (meta.W == 640) & (meta.H == 640)
    R["resolusi"] = meta.groupby("sumber")["640x640"].agg(["sum", "size"]).to_dict()

    (out / "ringkasan.json").write_text(json.dumps(R, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist")
                                                   else float(o)), encoding="utf-8")
    print(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


if __name__ == "__main__":
    main()
