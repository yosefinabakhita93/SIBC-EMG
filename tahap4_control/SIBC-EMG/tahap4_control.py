#!/usr/bin/env python3
"""
Tahap 4 — Keputusan real-time → servo
=====================================
Sketch Arduino: arduino/tahap4_control/tahap4_control.ino

Alur per 50 ms (sesuai jendela tahap 3):
  sampel ADC ─► filter kausal (tahap 2) ─► jendela 200 ms ─► MAV, RMS, WL, ZC
  ─► z = b0 + Σ wi·(fi−μi)/σi ─► P = 1/(1+e^−z)          (numpy saja, tanpa scikit-learn)
  ─► histeresis: P > 0,6 → grip, P < 0,4 → relax, di antaranya tahan keadaan
  ─► voting: mayoritas dari N keputusan histeresis terakhir (default 3)
  ─► bila keadaan berubah kirim "S70" / "S45"; selain itu kirim ulang tiap 200 ms (heartbeat)

Arduino membalas "#A<sudut>" saat servo benar-benar diperintah bergerak. Posisi balasan itu
di aliran sampel = jam Arduino, sehingga latensi (onset EMG → perintah servo) terukur tepat,
termasuk semua jeda USB & Python.

Perintah:
  run      jalankan kontrol; --protocol latensi | salah | bebas
             latensi : 20 kontraksi (rileks 3 s, genggam 2 s) untuk latensi median & p95
             salah   : 2 menit aba-aba acak, hitung gerakan salah
             bebas   : tanpa aba-aba (mis. uji genggam benda), lama = --duration
  analyze  hitung latensi, gerakan salah, keberhasilan genggam benda dari log
  benda    buat templat tabel uji genggam 3 benda x 10 percobaan

Contoh:
  python tahap4_control.py run --port COM3 --protocol latensi
  python tahap4_control.py run --port COM3 --protocol salah
  python tahap4_control.py run --port COM3 --protocol bebas --duration 180
  python tahap4_control.py analyze --log hasil/control_log.csv
  python tahap4_control.py run --sim --protocol latensi       # uji tanpa alat
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import deque

import numpy as np

from emg_common import FS, SerialSource, SimSource
from tahap2_filter import CausalFilter
from tahap3_learning import decision, extract_features

ANGLE = {0: 45, 1: 70}
HEARTBEAT_S = 0.2


# --------------------------------------------------------------------------
# Jadwal aba-aba
# --------------------------------------------------------------------------
def make_protocol(name, duration, seed=0):
    if name == "latensi":
        cues, t = [(0.0, 3.0, "relax")], 3.0
        for _ in range(20):
            cues += [(t, t + 2.0, "grip"), (t + 2.0, t + 5.0, "relax")]
            t += 5.0
        return cues
    if name == "salah":
        rng = np.random.default_rng(seed)
        cues, t, lab = [], 0.0, "relax"
        while t < 120.0:
            d = float(rng.uniform(4, 8))
            cues.append((t, min(t + d, 120.0), lab))
            t += d
            lab = "grip" if lab == "relax" else "relax"
        return cues
    return [(0.0, float(duration), "bebas")]


def cue_at(cues, t):
    for a, b, lab in cues:
        if a <= t < b:
            return lab
    return None


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def cmd_run(args):
    with open(args.model) as fh:
        model = json.load(fh)
    win, step, zc_thr = model["win"], model["step"], model["zc_thr"]
    p_on, p_off = model["p_on"], model["p_off"]
    cues = make_protocol(args.protocol, args.duration)
    total_n = int(cues[-1][1] * FS)

    src = SimSource(realtime=not args.fast, seed=7) if args.sim else SerialSource(args.port)
    src.send(f"T{model['fallback_on']},{model['fallback_off']}")   # ambang fallback ke Arduino
    src.send(f"S{ANGLE[0]}")

    filt = CausalFilter(model["filter"])
    ybuf = np.zeros(0)
    raw_all, events, rows = [], [], []
    votes = deque(maxlen=args.vote)
    hyst, out = 0, 0
    n_total, next_eval, last_send = 0, win, 0
    last_cue = None
    print(f"Protokol '{args.protocol}' ({cues[-1][1]:.0f} s). Ctrl+C untuk berhenti "
          "(Arduino akan pindah ke fallback setelah 0,5 s).")
    try:
        while n_total < total_n:
            t_now = n_total / FS
            cue = cue_at(cues, t_now)
            if cue != last_cue:
                if args.protocol != "bebas":
                    print(f"[{t_now:6.1f} s]  >>> {cue.upper():6s} <<<")
                last_cue = cue
            if args.sim:   # subjek tiruan mengikuti aba-aba dengan waktu reaksi 250 ms
                src.intent = cue_at(cues, max(0.0, t_now - 0.25)) in ("grip",)

            x, ev = src.read_chunk()
            for i, txt in ev:
                events.append((n_total + i, txt))
            if len(x) == 0:
                continue
            y, _ = filt.process(x)
            raw_all.append(x)
            ybuf = np.concatenate([ybuf, y])[-2 * FS:]
            n_total += len(x)

            while next_eval <= n_total:
                end = len(ybuf) - (n_total - next_eval)
                w = ybuf[end - win:end]
                f = extract_features(w, zc_thr)
                z, P = decision(f, model)
                # histeresis
                if P > p_on:
                    hyst = 1
                elif P < p_off:
                    hyst = 0
                votes.append(hyst)
                voted = 1 if sum(votes) * 2 > len(votes) else 0
                cmd = ""
                if voted != out:
                    out = voted
                    src.send(f"S{ANGLE[out]}")
                    cmd, last_send = f"S{ANGLE[out]}", next_eval
                elif next_eval - last_send >= HEARTBEAT_S * FS:
                    src.send(f"S{ANGLE[out]}")          # heartbeat, bukan perubahan
                    last_send = next_eval
                rows.append([next_eval, next_eval / FS, cue_at(cues, next_eval / FS) or "",
                             *np.round(f, 3), round(z, 4), round(P, 4), hyst, voted, cmd])
                next_eval += step
    except KeyboardInterrupt:
        print("\nDihentikan.")
    finally:
        try:
            src.send(f"S{ANGLE[0]}")
        except Exception:
            pass
        src.close()

    # ---- simpan ----
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    base = os.path.splitext(args.log)[0]
    with open(args.log, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["n", "t_s", "cue", "MAV", "RMS", "WL", "ZC", "z", "P", "hyst", "state", "cmd"])
        wr.writerows(rows)
    raw = np.concatenate(raw_all) if raw_all else np.zeros(0)
    np.savetxt(base + "_raw.csv", np.column_stack([np.arange(len(raw)), raw]),
               delimiter=",", header="n,adc", comments="", fmt="%d")
    with open(base + "_events.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["n", "t_s", "msg"])
        wr.writerows([(n, round(n / FS, 4), m) for n, m in events])
    with open(base + "_meta.json", "w") as fh:
        json.dump(dict(protocol=args.protocol, cues=cues, vote=args.vote, model=args.model,
                       sim=bool(args.sim)), fh, indent=2)
    print(f"Log: {args.log} (+ _raw.csv, _events.csv, _meta.json)")
    print(f"Lanjut: python tahap4_control.py analyze --log {args.log}")


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------
def detect_onsets(adc, filter_params):
    """
    Onset kontraksi dari sinyal mentah, dihitung OFFLINE dengan envelope non-kausal
    (filtfilt, tanpa delay) supaya onset tidak ikut terlambat. Ini acuan 'kapan otot mulai'.
    """
    from scipy.signal import butter, filtfilt, sosfiltfilt
    from tahap2_filter import design_filters
    sos, _ = design_filters(filter_params)          # rantai filter yang sama, tapi maju-mundur
    y = sosfiltfilt(sos, adc - np.mean(adc))
    b, a = butter(2, 5, fs=FS)
    env = filtfilt(b, a, np.abs(y))
    lo, hi = np.percentile(env, 20), np.percentile(env, 80)
    thr = lo + 0.2 * (hi - lo)
    above = env > thr
    onsets, i, n = [], int(0.5 * FS), len(env)
    hold, quiet = int(0.15 * FS), int(0.5 * FS)
    while i < n - hold:
        if above[i] and not above[i - 1] and above[i:i + hold].all() and not above[i - quiet:i].any():
            onsets.append(i)
            i += FS                       # onset berikutnya minimal 1 s kemudian
        else:
            i += 1
    return np.array(onsets), env, thr


def cmd_analyze(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = os.path.splitext(args.log)[0]
    with open(base + "_meta.json") as fh:
        meta = json.load(fh)
    with open(meta["model"]) as fh:
        model = json.load(fh)
    log = list(csv.DictReader(open(args.log)))
    raw = np.loadtxt(base + "_raw.csv", delimiter=",", skiprows=1)[:, 1]
    ev = list(csv.DictReader(open(base + "_events.csv")))
    cues = [tuple(c) for c in meta["cues"]]

    acks = [(int(e["n"]), int(e["msg"][1:])) for e in ev if e["msg"].startswith("A")]
    grip_acks = np.array([n for n, a in acks if a == ANGLE[1]])
    onsets, env, thr = detect_onsets(raw, model["filter"])

    print(f"=== Analisis tahap 4: protokol '{meta['protocol']}' ({len(raw) / FS:.0f} s) ===")
    res = dict(protocol=meta["protocol"])

    # ---- latensi ----
    lat = []
    for o in onsets:
        cand = grip_acks[(grip_acks >= o - int(0.1 * FS)) & (grip_acks <= o + int(1.5 * FS))]
        if len(cand):
            lat.append((cand[0] - o) / FS * 1000)
    lat = np.array(lat)
    if len(lat):
        med, p95 = float(np.median(lat)), float(np.percentile(lat, 95))
        res.update(latency_ms=lat.tolist(), latency_median_ms=med, latency_p95_ms=p95)
        print(f"Kontraksi terdeteksi: {len(onsets)}, diikuti perintah genggam: {len(lat)}")
        print(f"Latensi onset EMG → perintah servo: median {med:.0f} ms, p95 {p95:.0f} ms   "
              f"target p95 < 400 ms  [{'OK' if p95 < 400 else 'BELUM'}]")
        print("  (belum termasuk waktu gerak mekanis servo 45°→70°; ukur dari video dan "
              "jumlahkan, mis. SG90 ±0,1 s/60° → ±40 ms)")
    else:
        print("Tidak ada pasangan onset–perintah genggam untuk diukur latensinya.")

    # ---- gerakan salah ----
    if meta["protocol"] != "bebas":
        wrong, missed = 0, 0
        for e in ev:
            if not e["msg"].startswith("A"):
                continue
            t = int(e["n"]) / FS
            state = "grip" if int(e["msg"][1:]) == ANGLE[1] else "relax"
            now, before = cue_at(cues, t), cue_at(cues, max(0.0, t - 1.0))
            if state != now and state != before:   # bukan sesuai aba-aba & bukan reaksi terlambat
                wrong += 1
        for a, b, lab in cues:
            if lab == "grip" and not any(a <= n / FS < b + 0.5 for n in grip_acks):
                missed += 1
        dur_min = cues[-1][1] / 60
        per2 = wrong / dur_min * 2
        res.update(wrong_moves=wrong, wrong_per_2min=per2, missed_grips=missed)
        print(f"Gerakan salah: {wrong} dalam {dur_min:.1f} menit → {per2:.1f} per 2 menit   "
              f"target ≤ 3  [{'OK' if per2 <= 3 else 'BELUM'}]")
        print(f"Aba-aba genggam yang terlewat (servo tidak menggenggam): {missed}")

    # ---- genggam benda ----
    if args.benda and os.path.exists(args.benda):
        rows = [r for r in csv.DictReader(open(args.benda)) if r["berhasil"].strip() != ""]
        if rows:
            ok = np.array([int(r["berhasil"]) for r in rows])
            print(f"Keberhasilan genggam benda: {ok.mean() * 100:.0f} % ({ok.sum()}/{len(ok)})   "
                  f"target ≥ 80 %  [{'OK' if ok.mean() >= 0.8 else 'BELUM'}]")
            for bnd in dict.fromkeys(r["benda"] for r in rows):
                v = np.array([int(r["berhasil"]) for r in rows if r["benda"] == bnd])
                print(f"  {bnd:15s} {v.sum()}/{len(v)}")
            res["grip_success"] = float(ok.mean())

    # ---- gambar ----
    t_log = np.array([float(r["t_s"]) for r in log])
    P = np.array([float(r["P"]) for r in log])
    st = np.array([int(r["state"]) for r in log])
    t_raw = np.arange(len(raw)) / FS
    fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    axs[0].plot(t_raw, env, lw=0.7)
    axs[0].axhline(thr, color="k", ls=":", lw=0.8)
    axs[0].plot(onsets / FS, env[onsets], "rv", ms=5, label="onset")
    axs[0].set_ylabel("Envelope acuan")
    axs[0].legend(fontsize=8)
    axs[1].plot(t_log, P, lw=0.8)
    axs[1].axhline(0.6, color="r", ls="--", lw=0.8)
    axs[1].axhline(0.4, color="b", ls="--", lw=0.8)
    axs[1].set_ylabel("P(grip)")
    axs[2].step(t_log, st, where="post", label="keadaan (setelah voting)")
    for n, a in acks:
        axs[2].axvline(n / FS, color="g" if a == ANGLE[1] else "gray", lw=0.6, alpha=0.6)
    axs[2].set_ylabel("grip=1")
    axs[2].set_xlabel("Waktu (s)")
    for ax in axs:
        for a, b, lab in cues:
            if lab == "grip":
                ax.axvspan(a, b, color="tab:orange", alpha=0.12)
    title = f"Tahap 4 — protokol {meta['protocol']}"
    if "latency_p95_ms" in res:
        title += f" | latensi median {res['latency_median_ms']:.0f} ms, p95 {res['latency_p95_ms']:.0f} ms"
    if "wrong_per_2min" in res:
        title += f" | salah {res['wrong_per_2min']:.1f}/2 menit"
    axs[0].set_title(title)
    fig.tight_layout()
    png = base + "_analisis.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    with open(base + "_analisis.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"Gambar: {png}")


def cmd_benda(args):
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["benda", "percobaan", "berhasil"])
        for b in args.names:
            for i in range(1, 11):
                wr.writerow([b, i, ""])
    print(f"Templat: {args.out} — isi kolom 'berhasil' dengan 1 (berhasil) / 0 (gagal).")


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--port")
    r.add_argument("--sim", action="store_true")
    r.add_argument("--fast", action="store_true", help="simulasi secepatnya (tanpa menunggu waktu nyata)")
    r.add_argument("--model", default="model_tahap3.json")
    r.add_argument("--protocol", choices=["latensi", "salah", "bebas"], default="bebas")
    r.add_argument("--duration", type=float, default=120, help="detik (untuk protokol bebas)")
    r.add_argument("--vote", type=int, default=3, help="jumlah keputusan untuk voting (ganjil)")
    r.add_argument("--log", default="hasil/control_log.csv")
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("analyze")
    a.add_argument("--log", default="hasil/control_log.csv")
    a.add_argument("--benda", default="hasil/tabel_genggam_benda.csv")
    a.set_defaults(func=cmd_analyze)

    b = sub.add_parser("benda")
    b.add_argument("--out", default="hasil/tabel_genggam_benda.csv")
    b.add_argument("--names", nargs=3, default=["botol", "bola", "spidol"])
    b.set_defaults(func=cmd_benda)

    args = p.parse_args()
    if args.cmd == "run" and not args.sim and not args.port:
        p.error("isi --port, atau --sim")
    args.func(args)


if __name__ == "__main__":
    main()
