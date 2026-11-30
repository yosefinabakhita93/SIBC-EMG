#!/usr/bin/env python3
"""
Tahap 1 — Baca & tampilkan sinyal EMG real-time
===============================================
Sketch Arduino: arduino/tahap1_stream/tahap1_stream.ino  (1000 Hz, "<adc>\\n")
(Sketch tahap 4 memakai protokol yang sama, jadi script ini juga bisa dipakai dengannya.)

Fitur:
  - Plot 3 detik terakhir, offset (~512) dihapus otomatis, skala dalam mV.
  - Judul plot: laju sampel terukur, jumlah sampel saturasi (0/1023), RMS 0,5 s terakhir.
  - Mode rekam 10 s terpandu: RILEKS (0–3 s) -> GENGGAM (3–7 s) -> RILEKS (7–10 s),
    lalu cetak tabel RMS rileks vs genggam + rasio (target >= 5x), simpan CSV + PNG.

Contoh:
  pip install pyserial numpy scipy matplotlib
  python tahap1_realtime_plot.py --port COM3            # lihat sinyal, atur gain
  python tahap1_realtime_plot.py --port COM3 --record   # bukti tahap 1 (10 s)
  python tahap1_realtime_plot.py --sim --record         # uji tanpa alat
"""

import argparse
import os
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from scipy.signal import sosfilt, sosfilt_zi

from emg_common import ADC_MAX, FS, SerialSource, SimSource, adc_to_mv


def notch50_sos():
    """
    Filter PRATINJAU = filter resmi tahap 2 (tahap2_filter.py), hanya untuk tampilan;
    CSV rekaman tetap mentah. Jadi yang terlihat live sama persis dengan yang dilaporkan.
    """
    from tahap2_filter import design_filters
    return design_filters()[0]

SHOW_S = 3.0                 # lebar jendela plot (detik)
OFFSET_TAU_S = 1.0           # konstanta waktu estimasi offset (detik)

# Rekaman terpandu: (detik mulai, detik selesai, label)
PROTOCOL = [(0, 3, "rileks"), (3, 7, "genggam"), (7, 10, "rileks")]
REC_S = PROTOCOL[-1][1]


def cue_at(t):
    return next((lab for a, b, lab in PROTOCOL if a <= t < b), "selesai")


class Reader(threading.Thread):
    """
    Membaca serial di thread terpisah. Kalau pembacaan dilakukan di loop plot,
    setiap gambar ulang (~50 ms) membuat buffer serial menumpuk dan sampel bisa hilang.
    """

    def __init__(self, src, guided, notch=False):
        super().__init__(daemon=True)
        self.src, self.guided = src, guided
        self.sos = notch50_sos() if notch else None
        self.zi = None
        self.lock = threading.Lock()
        self.buf = deque(maxlen=int(SHOW_S * FS))   # sinyal tanpa offset (untuk plot)
        self.raw_buf = deque(maxlen=int(SHOW_S * FS))  # nilai ADC mentah 3 s terakhir (diagnosis)
        self.all_raw = []                           # semua sampel mentah (untuk rekam)
        self.offset = None
        # Offset otomatis = rata-rata bergerak eksponensial (EMA):
        #   offset[n] = offset[n-1] + alpha * (x[n] - offset[n-1]),  alpha = 1/(tau*fs)
        # Mengikuti pergeseran pelan (drift), tapi terlalu lambat untuk "memakan" EMG.
        self.alpha = 1.0 / (OFFSET_TAU_S * FS)
        self.n_sat = 0
        self.t_start = None
        self.running = True

    def run(self):
        while self.running:
            if self.guided and self.t_start is not None:
                # hanya berpengaruh pada SimSource: meniru subjek mengikuti aba-aba
                self.src.intent = cue_at(time.perf_counter() - self.t_start) == "genggam"
            x, _ = self.src.read_chunk()
            if len(x) == 0:
                continue
            with self.lock:
                if self.t_start is None:
                    self.t_start = time.perf_counter()
                    self.offset = float(x[0])
                    if self.sos is not None:
                        self.zi = sosfilt_zi(self.sos) * x[0]
                xd = x
                if self.sos is not None:     # tampilan saja; rekaman tetap mentah
                    xd, self.zi = sosfilt(self.sos, x, zi=self.zi)
                for v in xd:
                    self.offset += self.alpha * (v - self.offset)
                    self.buf.append(v - self.offset)
                self.raw_buf.extend(x.tolist())
                self.all_raw.extend(x.tolist())
                self.n_sat += int(np.sum((x <= 0) | (x >= ADC_MAX)))

    def rate(self):
        """Laju terukur = jumlah sampel / waktu berjalan (bukti >= 490 sampel/s)."""
        if self.t_start is None:
            return 0.0
        dt = time.perf_counter() - self.t_start
        return len(self.all_raw) / dt if dt > 0 else 0.0


def analyze_recording(raw, rate, outdir):
    raw = np.asarray(raw[: int(REC_S * FS)], dtype=float)
    centered = raw - raw.mean()
    t = np.arange(len(raw)) / FS
    n_sat = int(np.sum((raw <= 0) | (raw >= ADC_MAX)))

    print("\n=== Bukti Tahap 1 ===")
    print(f"Laju sampel terukur : {rate:.1f} sampel/s   (target >= 490)")
    print(f"Min / maks ADC      : {int(raw.min())} / {int(raw.max())}   (saturasi jika 0 atau 1023)")
    print(f"Sampel saturasi     : {n_sat}   (target 0)")

    # versi terfilter (filter resmi tahap 2): berapa bagian RMS yang sebenarnya dengung & gangguan lain
    sos = notch50_sos()
    notched = sosfilt(sos, raw, zi=sosfilt_zi(sos) * raw[0])[0]
    notched = notched - notched.mean()

    rms, rms_n = {}, {}
    print("\nSegmen      Waktu     RMS mentah (ADC / mV)   RMS terfilter (ADC / mV)")
    for a, b, lab in PROTOCOL:
        # buang 1 s awal (waktu reaksi) & 0,3 s akhir tiap segmen (transisi)
        sl = slice(int((a + 1.0) * FS), int((b - 0.3) * FS))
        r = float(np.sqrt(np.mean(centered[sl] ** 2)))
        rn = float(np.sqrt(np.mean(notched[sl] ** 2)))
        rms.setdefault(lab, []).append(r)
        rms_n.setdefault(lab, []).append(rn)
        print(f"{lab:10s}  {a:>2}-{b:<2} s   {r:7.2f} / {float(adc_to_mv(r)):7.1f}        "
              f"{rn:7.2f} / {float(adc_to_mv(rn)):7.1f}")
    relax, grip = np.mean(rms["rileks"]), np.mean(rms["genggam"])
    ratio = grip / relax if relax > 0 else float("inf")
    ratio_n = np.mean(rms_n["genggam"]) / max(np.mean(rms_n["rileks"]), 1e-9)
    print(f"\nRasio RMS genggam / rileks (mentah)          = {ratio:.2f}x   (target >= 5x)")
    print(f"Rasio RMS genggam / rileks (terfilter)       = {ratio_n:.2f}x   (filter tahap 2)")

    os.makedirs(outdir, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    csv_path = os.path.join(outdir, f"tahap1_rekam_{stamp}.csv")
    np.savetxt(csv_path, np.column_stack([t, raw]), delimiter=",",
               header="t_s,adc", comments="", fmt=["%.4f", "%d"])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, adc_to_mv(centered), lw=0.5, color="tab:blue")
    ytop = float(np.max(np.abs(adc_to_mv(centered)))) * 1.1
    ax.set_ylim(-ytop, ytop)
    for a, b, lab in PROTOCOL:
        ax.axvspan(a, b, alpha=0.08 if lab == "rileks" else 0.18,
                   color="gray" if lab == "rileks" else "tab:orange")
        ax.text((a + b) / 2, ytop * 0.88, lab, ha="center")
    ax.set_xlabel("Waktu (s)")
    ax.set_ylabel("EMG (mV, offset dihapus)")
    ax.set_title(f"Tahap 1 — rileks/genggam/rileks | fs={rate:.0f} Hz | "
                 f"rasio RMS={ratio:.1f}x | saturasi={n_sat}")
    fig.tight_layout()
    png_path = os.path.join(outdir, f"tahap1_rekam_{stamp}.png")
    fig.savefig(png_path, dpi=150)
    print(f"\nTersimpan: {csv_path}\n           {png_path}")
    return csv_path


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", help="mis. COM3 atau /dev/ttyACM0")
    p.add_argument("--sim", action="store_true", help="sinyal sintetis (tanpa alat)")
    p.add_argument("--record", action="store_true", help="rekam 10 s terpandu lalu analisis")
    p.add_argument("--outdir", default="hasil")
    p.add_argument("--headless", action="store_true", help="tanpa jendela plot")
    p.add_argument("--notch", "--filter", dest="notch", action="store_true",
                   help="tampilkan sinyal setelah filter tahap 2 (tampilan saja; CSV tetap mentah)")
    p.add_argument("--fixed-scale", action="store_true",
                   help="sumbu Y tetap ±2600 mV (rentang penuh ADC); bawaan: skala otomatis")
    args = p.parse_args()
    if not args.sim and not args.port:
        p.error("isi --port, atau pakai --sim untuk uji tanpa alat")

    src = SimSource() if args.sim else SerialSource(args.port)
    rd = Reader(src, guided=args.record, notch=args.notch)
    rd.start()

    if args.headless:
        while len(rd.all_raw) < REC_S * FS:
            time.sleep(0.1)
    else:
        fig, ax = plt.subplots(figsize=(10, 4))
        n_show = int(SHOW_S * FS)
        (line,) = ax.plot(np.arange(-n_show, 0) / FS, np.zeros(n_show), lw=0.6)
        ax.set_xlim(-SHOW_S, 0)
        ax.set_ylim(-2600, 2600)           # mV; rentang penuh ADC (±2,5 V di sekitar offset)
        ax.set_xlabel("Waktu (s, 0 = sekarang)")
        ax.set_ylabel("EMG (mV, offset dihapus)")
        ax.grid(alpha=0.3)

        def update(_):
            with rd.lock:
                y = adc_to_mv(np.array(rd.buf))
                r = np.array(rd.raw_buf)
                n_sat = rd.n_sat
            if len(y) == 0:
                return (line,)
            line.set_ydata(np.concatenate([np.zeros(n_show - len(y)), y]))
            if not args.fixed_scale:
                # skala otomatis: ikuti puncak 3 s terakhir (min ±20 mV) supaya sinyal kecil tetap terlihat
                lim = max(20.0, float(np.max(np.abs(y))) * 1.2)
                ax.set_ylim(-lim, lim)
            rms_mv = float(np.sqrt(np.mean(y[-FS // 2:] ** 2)))
            sat3 = int(np.sum((r <= 0) | (r >= ADC_MAX)))
            # saturasi 3 s terakhir berubah begitu gain diputar; total = sejak program mulai
            title = (f"fs: {rd.rate():.0f}/s | ADC 3 s: {int(r.min())}–{int(r.max())} | "
                     f"saturasi 3 s: {sat3} (total {n_sat}) | RMS 0,5 s: {rms_mv:.0f} mV")
            if args.record and rd.t_start is not None:
                el = time.perf_counter() - rd.t_start
                title = f"[{el:4.1f} s] >>> {cue_at(el).upper()} <<<   " + title
                if el >= REC_S + 0.2:
                    plt.close(fig)
            ax.set_title(title)
            return (line,)

        _anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)
        plt.show()

    rd.running = False
    time.sleep(0.1)
    src.close()

    if args.record:
        with rd.lock:
            raw, rate = list(rd.all_raw), rd.rate()
        if len(raw) < REC_S * FS:
            print(f"Rekaman terlalu pendek ({len(raw)} sampel). Ulangi dan tunggu 10 s penuh.")
            return
        analyze_recording(raw, rate, args.outdir)


if __name__ == "__main__":
    main()
