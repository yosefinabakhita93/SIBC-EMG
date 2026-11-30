#!/usr/bin/env python3
"""
Tahap 3 — Fitur EMG + persamaan keputusan regresi logistik
==========================================================
Persamaan (sama dengan lembar tugas):
  MAV = (1/N) Σ|x[n]|                     RMS = sqrt((1/N) Σ x[n]²)
  WL  = Σ|x[n] − x[n−1]|                  ZC  = #{n : x[n]·x[n−1] < 0  dan  |x[n] − x[n−1]| > thr}
  z   = b0 + w1·(MAV−μ1)/σ1 + w2·(RMS−μ2)/σ2 + w3·(WL−μ3)/σ3 + w4·(ZC−μ4)/σ4
  P(grip) = 1 / (1 + e^(−z))

x[n] = sinyal hasil filter tahap 2 (band-pass + notch), dalam satuan ADC,
dipotong per jendela 200 ms yang digeser tiap 50 ms.

Perintah:
  record   rekam data berlabel (alat asli atau --sim)
  simdata  buat set data sintetis lengkap (2 subjek x 2 label x 2 sesi) untuk uji program
  train    latih dari sesi 1: validasi silang per blok, pembanding ambang MAV, simpan model JSON
  test     uji model pada sesi 2 (elektroda dilepas-pasang)

Contoh (alat asli; tiap anggota, tiap label, 20 s):
  python tahap3_learning.py record --port COM3 --subject A --session 1 --label relax
  python tahap3_learning.py record --port COM3 --subject A --session 1 --label grip
  ... ulangi untuk subjek B, lalu sesi 2 setelah elektroda dilepas & dipasang ulang ...
  python tahap3_learning.py train --session 1
  python tahap3_learning.py test  --session 2
"""

import argparse
import glob
import json
import os
import re
import sys
import time
from datetime import datetime

import numpy as np

from emg_common import FS, SerialSource, SimSource
from tahap2_filter import FILTER_PARAMS, CausalFilter

FEATURES = ["MAV", "RMS", "WL", "ZC"]
WIN = int(0.200 * FS)        # 200 ms
STEP = int(0.050 * FS)       # 50 ms
ZC_THR = 0.1                 # ADC; abaikan lintasan nol yang terlalu kecil (sinyal terfilter shield
                             # hanya ±0,2 ADC rileks / ±2 ADC genggam; dipilih dari rekaman 17/11)
SKIP = int(0.5 * FS)         # buang 0,5 s awal tiap rekaman (transien filter + reaksi subjek)
BLOCK = 5 * FS               # blok 5 s untuk validasi silang
LABELS = {"relax": 0, "grip": 1}
FNAME_RE = re.compile(r"S(?P<session>\d+)_(?P<subject>[^_]+)_(?P<label>relax|grip)_")


# --------------------------------------------------------------------------
# Fitur (numpy saja; dipakai juga oleh tahap 4)
# --------------------------------------------------------------------------
def extract_features(x, zc_thr=ZC_THR):
    """x: satu jendela sinyal terfilter. Kembalikan [MAV, RMS, WL, ZC]."""
    x = np.asarray(x, dtype=float)
    dx = x[1:] - x[:-1]
    mav = np.mean(np.abs(x))
    rms = np.sqrt(np.mean(x ** 2))
    wl = np.sum(np.abs(dx))
    zc = np.sum((x[1:] * x[:-1] < 0) & (np.abs(dx) > zc_thr))
    return np.array([mav, rms, wl, zc], dtype=float)


def decision(feat, model):
    """Persamaan keputusan: kembalikan (z, P(grip)). Tanpa scikit-learn."""
    zf = (np.asarray(feat) - np.asarray(model["mu"])) / np.asarray(model["sigma"])
    z = model["b0"] + float(np.dot(model["w"], zf))
    return z, 1.0 / (1.0 + np.exp(-z))


def comb2(adc):
    """
    Filter yang dipakai fallback Arduino: comb ganda c[n] = x[n] - 2x[n-20] + x[n-40].
    Pada fs = 1000 Hz, 20 sampel = satu periode 50 Hz, sehingga 50 Hz, semua harmoniknya,
    dan DC jatuh tepat di nol filter. Cukup penjumlahan bilangan bulat, ringan untuk Uno.
    """
    x = np.asarray(adc, dtype=float)
    c = np.zeros_like(x)
    c[40:] = x[40:] - 2 * x[20:-20] + x[:-40]
    return c


def recording_features(adc, win=WIN, step=STEP, zc_thr=ZC_THR, filter_params=None):
    """Filter (kausal, sama seperti real-time) lalu potong jendela -> (F, indeks_awal, mav_mentah)."""
    y, _ = CausalFilter(filter_params).process(adc)
    comb = comb2(adc)
    F, starts, raw_mav = [], [], []
    for s in range(SKIP, len(y) - win + 1, step):
        F.append(extract_features(y[s:s + win], zc_thr))
        starts.append(s)
        raw_mav.append(np.mean(np.abs(comb[s:s + win])))       # MAV versi Arduino (fallback)
    return np.array(F), np.array(starts), np.array(raw_mav)


def load_session(data_dir, session):
    files = sorted(glob.glob(os.path.join(data_dir, f"S{session}_*.csv")))
    if not files:
        sys.exit(f"Tidak ada rekaman sesi {session} di '{data_dir}'.")
    X, y, groups, subj, raw_mav = [], [], [], [], []
    print(f"Rekaman sesi {session}:")
    for i, f in enumerate(files):
        m = FNAME_RE.search(os.path.basename(f))
        if not m:
            print(f"  lewati (nama tak dikenali): {f}")
            continue
        adc = np.loadtxt(f, delimiter=",", skiprows=1)[:, 1]
        F, starts, rm = recording_features(adc)
        # blok 5 s; jendela yang melintasi batas blok dibuang supaya blok benar-benar terpisah
        blk = starts // BLOCK
        keep = (starts + WIN - 1) // BLOCK == blk
        X.append(F[keep])
        y += [LABELS[m["label"]]] * int(keep.sum())
        groups += list(i * 100 + blk[keep])
        subj += [m["subject"]] * int(keep.sum())
        raw_mav.append(rm[keep])
        print(f"  {os.path.basename(f):42s} subjek={m['subject']:3s} label={m['label']:5s} "
              f"jendela={int(keep.sum())}")
    return (np.vstack(X), np.array(y), np.array(groups), np.array(subj),
            np.concatenate(raw_mav))


# --------------------------------------------------------------------------
# Pembanding: ambang tunggal pada MAV
# --------------------------------------------------------------------------
def fit_threshold(v, y):
    """Cari ambang T yang memaksimalkan akurasi aturan 'grip jika v > T'."""
    cand = np.unique(np.quantile(v, np.linspace(0.01, 0.99, 197)))
    acc = [np.mean((v > T) == y) for T in cand]
    return float(cand[int(np.argmax(acc))])


# --------------------------------------------------------------------------
# Perintah: record / simdata
# --------------------------------------------------------------------------
def cmd_record(args):
    os.makedirs(args.data, exist_ok=True)
    src = SimSource(realtime=True, seed=int(time.time())) if args.sim else SerialSource(args.port)
    src.intent = args.label == "grip"
    print(f"Subjek {args.subject}, sesi {args.session}: siapkan '{args.label.upper()}'. "
          "Mulai 3 detik lagi...")
    time.sleep(3)
    if args.sim:
        src.t0 = time.perf_counter() - src.n / FS
    else:
        src.ser.reset_input_buffer()
    n_target = int(args.duration * FS)
    xs, n, t0 = [], 0, time.perf_counter()
    while n < n_target:
        x, _ = src.read_chunk()
        xs.append(x)
        n += len(x)
        print(f"  {n / FS:5.1f} s", end="\r")
    dt = time.perf_counter() - t0
    src.close()
    adc = np.concatenate(xs)[:n_target]
    fname = os.path.join(args.data, f"S{args.session}_{args.subject}_{args.label}_"
                                    f"{datetime.now():%Y%m%d_%H%M%S}.csv")
    np.savetxt(fname, np.column_stack([np.arange(len(adc)), adc]), delimiter=",",
               header="n,adc", comments="", fmt="%d")
    print(f"\nTersimpan: {fname}  (laju ~{n / dt:.0f} sampel/s)")

    # ---- cek kualitas cepat: ulangi rekaman kalau ada PERINGATAN ----
    y, _ = CausalFilter().process(adc)
    y = y[SKIP:]
    raw = adc[SKIP:] - np.mean(adc[SKIP:])
    hum = float(np.sqrt(2) * np.std(raw))            # ~amplitudo dengung (mendominasi sinyal mentah)
    n_sat = int(np.sum((adc <= 0) | (adc >= 1023)))
    sec = [float(np.sqrt(np.mean(y[i:i + FS] ** 2))) for i in range(0, len(y) - FS + 1, FS)]
    print(f"Cek kualitas: ADC {int(adc.min())}–{int(adc.max())}, saturasi {n_sat}, "
          f"dengung ~±{hum:.0f} ADC, RMS terfilter {np.mean(sec):.2f} ADC "
          f"(per detik {min(sec):.2f}–{max(sec):.2f})")
    warn = []
    if n_sat:
        warn.append("ada saturasi: turunkan gain")
    if hum > 150:
        warn.append("dengung besar (> ±150 ADC): tekan/ganti elektroda, pelintir kabel, jauhi listrik")
    if args.label == "grip" and min(sec) < 0.5 * np.median(sec):
        warn.append("genggaman melemah/terputus di tengah: tahan genggam konstan 20 s")
    if args.label == "relax" and max(sec) > 3 * np.median(sec):
        warn.append("ada lonjakan saat rileks (gerakan/kabel tersenggol/detak jantung)")
    for w_ in warn:
        print(f"  PERINGATAN: {w_}")
    if not warn:
        print("  OK")


def cmd_simdata(args):
    """Data sintetis: sesi 2 sengaja dibuat berbeda (gain & offset bergeser) seperti elektroda dipasang ulang."""
    os.makedirs(args.data, exist_ok=True)
    subjects = {"A": 1.0, "B": 0.8}
    seed = 10
    for session, shift in [(1, (1.0, 512)), (2, (0.7, 495))]:
        for subj, g in subjects.items():
            for label in LABELS:
                seed += 1
                src = SimSource(realtime=False, seed=seed, gain=g * shift[0], offset=shift[1],
                                hum=55 + 35 * (session - 1))
                src.intent = label == "grip"
                xs = []
                while sum(len(c) for c in xs) < args.duration * FS:
                    xs.append(src.read_chunk()[0])
                adc = np.concatenate(xs)[: int(args.duration * FS)]
                f = os.path.join(args.data, f"S{session}_{subj}_{label}_sim.csv")
                np.savetxt(f, np.column_stack([np.arange(len(adc)), adc]), delimiter=",",
                           header="n,adc", comments="", fmt="%d")
    print(f"Data sintetis dibuat di '{args.data}/'")


# --------------------------------------------------------------------------
# Perintah: train
# --------------------------------------------------------------------------
def cmd_train(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    os.makedirs(args.outdir, exist_ok=True)
    X, y, groups, subj, raw_mav = load_session(args.data, args.session)
    print(f"Total jendela: {len(y)} (rileks {np.sum(y == 0)}, genggam {np.sum(y == 1)}), "
          f"blok independen: {len(np.unique(groups))}")

    # ---- validasi silang per BLOK ----
    # Jendela bertumpang-tindih 75 %, jadi jendela tetangga hampir kembar. Kalau CV mengacak
    # jendela, "kembaran" jendela uji ada di data latih -> akurasi tampak terlalu tinggi.
    # GroupKFold memastikan satu blok 5 s utuh berada di latih ATAU uji, tidak keduanya.
    cv = GroupKFold(n_splits=args.folds)
    pred_lr = np.zeros_like(y)
    pred_th = np.zeros_like(y)
    for tr, te in cv.split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
        m.fit(X[tr], y[tr])
        pred_lr[te] = m.predict(X[te])
        T = fit_threshold(X[tr, 0], y[tr])
        pred_th[te] = X[te, 0] > T
    acc_lr = float(np.mean(pred_lr == y))
    acc_th = float(np.mean(pred_th == y))

    # ---- model final dari seluruh sesi 1 ----
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(X, y)
    sc, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    params = dict(
        fs=FS, win=WIN, step=STEP, zc_thr=ZC_THR, features=FEATURES, filter=FILTER_PARAMS,
        mu=sc.mean_.tolist(), sigma=sc.scale_.tolist(),
        w=lr.coef_[0].tolist(), b0=float(lr.intercept_[0]),
        p_on=0.6, p_off=0.4,
        mav_threshold=fit_threshold(X[:, 0], y),
        trained_on=f"sesi {args.session}", n_windows=int(len(y)),
    )
    # ambang fallback Arduino: MAV 200 ms dari comb ganda (sama persis dengan sketch tahap 4),
    # dikirim dalam satuan 0,1 ADC supaya tetap teliti sebagai bilangan bulat
    T_comb = fit_threshold(raw_mav, y)
    params["fallback_mav_threshold"] = T_comb
    params["fallback_on"] = int(round(T_comb * 1.15 * 10))
    params["fallback_off"] = int(round(T_comb * 0.85 * 10))
    params["fallback_cv_acc"] = float(np.mean((raw_mav > T_comb) == y))

    # cek: persamaan numpy == scikit-learn
    P_np = np.array([decision(f, params)[1] for f in X])
    diff = float(np.max(np.abs(P_np - model.predict_proba(X)[:, 1])))

    with open(args.model, "w") as fh:
        json.dump(params, fh, indent=2)

    # ---- laporan ----
    print("\n=== Persamaan keputusan hasil latih ===")
    terms = " ".join(f"{'+' if w >= 0 else '-'} {abs(w):.3f}·({n} − {m:.2f})/{s:.2f}"
                     for n, w, m, s in zip(FEATURES, params["w"], params["mu"], params["sigma"]))
    print(f"z = {params['b0']:.3f} {terms}")
    print("P(grip) = 1 / (1 + e^(−z));  grip jika P > 0,6 → S70;  relax jika P < 0,4 → S45")
    print(f"(cek: selisih maks persamaan numpy vs scikit-learn = {diff:.1e})")

    print("\n=== Kenapa tiap fitur berbobot demikian ===")
    print("Fitur  rata2 rileks  rata2 genggam  Cohen d   bobot w (terstandar)")
    for j, n in enumerate(FEATURES):
        a, b = X[y == 0, j], X[y == 1, j]
        d = (b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2)
        print(f"{n:5s}  {a.mean():12.2f}  {b.mean():13.2f}  {d:7.2f}   {params['w'][j]:+.3f}")
    C = np.corrcoef(X.T)
    print("Korelasi antar-fitur (MAV, RMS, WL, ZC):")
    for n, row in zip(FEATURES, C):
        print(f"  {n:4s} " + " ".join(f"{v:+.2f}" for v in row))
    print("  Catatan: fitur yang saling berkorelasi tinggi (mis. MAV–RMS) 'berbagi' informasi,\n"
          "  sehingga bobot salah satunya bisa kecil/negatif walau fitur itu sendiri pemisah yang baik.")

    print("\n=== Validasi silang per blok 5 s (sesi 1) ===")
    print(f"Regresi logistik 4 fitur : akurasi {acc_lr * 100:.1f} %   target >= 95 %  "
          f"[{'OK' if acc_lr >= 0.95 else 'BELUM'}]")
    print(f"Ambang tunggal MAV       : akurasi {acc_th * 100:.1f} %")
    cm = confusion_matrix(y, pred_lr, labels=[0, 1])
    print("Confusion matrix regresi logistik (baris = sebenarnya, kolom = prediksi):")
    print(f"            relax  grip\n  relax   {cm[0, 0]:7d} {cm[0, 1]:5d}\n  grip    {cm[1, 0]:7d} {cm[1, 1]:5d}")
    for s in np.unique(subj):
        mk = subj == s
        print(f"  akurasi subjek {s}: {np.mean(pred_lr[mk] == y[mk]) * 100:.1f} %")

    # ---- gambar sebaran fitur ----
    fig, axs = plt.subplots(1, 5, figsize=(17, 3.6))
    for j, n in enumerate(FEATURES):
        axs[j].hist(X[y == 0, j], bins=40, alpha=0.6, label="relax")
        axs[j].hist(X[y == 1, j], bins=40, alpha=0.6, label="grip")
        axs[j].set_title(f"{n}  (w = {params['w'][j]:+.2f})")
        axs[j].set_xlabel("nilai fitur (ADC)" if n != "ZC" else "jumlah")
    axs[0].axvline(params["mav_threshold"], color="k", ls="--", lw=1, label="ambang MAV")
    axs[0].legend(fontsize=8)
    axs[4].scatter(X[y == 0, 0], X[y == 0, 3], s=4, alpha=0.5, label="relax")
    axs[4].scatter(X[y == 1, 0], X[y == 1, 3], s=4, alpha=0.5, label="grip")
    axs[4].set_xlabel("MAV")
    axs[4].set_ylabel("ZC")
    axs[4].set_title("MAV vs ZC")
    fig.suptitle(f"Tahap 3 — sebaran fitur sesi {args.session} | CV regresi logistik "
                 f"{acc_lr * 100:.1f} %, ambang MAV {acc_th * 100:.1f} %")
    fig.tight_layout()
    fpath = os.path.join(args.outdir, "tahap3_sebaran_fitur.png")
    fig.savefig(fpath, dpi=150)
    plt.close(fig)

    summary = dict(cv_acc_logreg=acc_lr, cv_acc_mav=acc_th, confusion=cm.tolist(),
                   numpy_vs_sklearn_maxdiff=diff)
    with open(os.path.join(args.outdir, "tahap3_train.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nModel: {args.model}\nGambar: {fpath}")
    print(f"Ambang fallback Arduino (MAV comb, satuan 0,1 ADC): on={params['fallback_on']}, "
          f"off={params['fallback_off']}  (akurasi aturan ini di data latih {params['fallback_cv_acc'] * 100:.1f} %)")


# --------------------------------------------------------------------------
# Perintah: test (sesi 2)
# --------------------------------------------------------------------------
def cmd_test(args):
    with open(args.model) as fh:
        model = json.load(fh)
    X, y, _, subj, _ = load_session(args.data, args.session)
    P = np.array([decision(f, model)[1] for f in X])
    pred = (P > 0.5).astype(int)
    acc = float(np.mean(pred == y))
    acc_th = float(np.mean((X[:, 0] > model["mav_threshold"]) == y))
    cm = np.array([[np.sum((y == a) & (pred == b)) for b in (0, 1)] for a in (0, 1)])
    print(f"\n=== Uji sesi {args.session} (model dari {model['trained_on']}) ===")
    print(f"Regresi logistik 4 fitur : akurasi {acc * 100:.1f} %   target >= 85 %  "
          f"[{'OK' if acc >= 0.85 else 'BELUM'}]")
    print(f"Ambang tunggal MAV       : akurasi {acc_th * 100:.1f} %")
    print(f"Jendela ragu (0,4 ≤ P ≤ 0,6, ditahan histeresis): {np.mean((P >= 0.4) & (P <= 0.6)) * 100:.1f} %")
    print(f"            relax  grip\n  relax   {cm[0, 0]:7d} {cm[0, 1]:5d}\n  grip    {cm[1, 0]:7d} {cm[1, 1]:5d}")
    for s in np.unique(subj):
        mk = subj == s
        print(f"  akurasi subjek {s}: {np.mean(pred[mk] == y[mk]) * 100:.1f} %")
    print("Rata-rata fitur sesi ini vs μ latih (pergeseran akibat elektroda dipasang ulang):")
    for j, n in enumerate(FEATURES):
        print(f"  {n:4s} rileks {X[y == 0, j].mean():9.2f}  genggam {X[y == 1, j].mean():9.2f}  "
              f"(μ latih {model['mu'][j]:.2f})")
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, f"tahap3_test_sesi{args.session}.json"), "w") as fh:
        json.dump(dict(acc_logreg=acc, acc_mav=acc_th, confusion=cm.tolist()), fh, indent=2)


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    p.add_argument("--model", default="model_tahap3.json")
    p.add_argument("--outdir", default="hasil")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("record")
    r.add_argument("--port")
    r.add_argument("--sim", action="store_true")
    r.add_argument("--subject", required=True, help="kode anggota, mis. A / B")
    r.add_argument("--session", type=int, required=True)
    r.add_argument("--label", required=True, choices=list(LABELS))
    r.add_argument("--duration", type=float, default=20)
    r.set_defaults(func=cmd_record)

    s = sub.add_parser("simdata")
    s.add_argument("--duration", type=float, default=20)
    s.set_defaults(func=cmd_simdata)

    t = sub.add_parser("train")
    t.add_argument("--session", type=int, default=1)
    t.add_argument("--folds", type=int, default=5)
    t.set_defaults(func=cmd_train)

    u = sub.add_parser("test")
    u.add_argument("--session", type=int, default=2)
    u.set_defaults(func=cmd_test)

    args = p.parse_args()
    if args.cmd == "record" and not args.sim and not args.port:
        p.error("isi --port, atau --sim")
    args.func(args)


if __name__ == "__main__":
    main()
