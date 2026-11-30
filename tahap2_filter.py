#!/usr/bin/env python3
"""
Tahap 2 — Filter digital kausal untuk Olimex SHIELD-EKG-EMG (keluaran mentah)
=============================================================================
Sensor: Olimex SHIELD-EKG-EMG, keluaran MENTAH (bukan envelope) ke A0.
Shield ini dirancang untuk EKG: sudah punya filter analog 0,16–40 Hz
("Besselworth" orde 3, fc = 40 Hz). Jadi EMG yang sampai ke Arduino praktis hanya
pita ~20–45 Hz, dan apa pun di atas ~45 Hz hampir pasti interferensi.

Temuan dari rekaman tahap 1 (17/11/2026) yang menentukan rancangan:
  1. Dengung PLN 50 Hz menguasai 99,8 % daya sinyal mentah, frekuensinya bergeser
     49,5–50,5 Hz, plus harmonik 100/150/200 Hz.
  2. Detak jantung (EKG) ikut terekam sebagai lonjakan tiap ~1 s, energinya di frekuensi rendah.
  3. Garis dasar bergeser pelan karena gerakan lengan/kabel.

Rantai filter (semuanya KAUSAL = hanya sampel sekarang & masa lalu):

  adc ─► high-pass 20 Hz ─► low-pass 45 Hz ─► notch 50 Hz ×2 ─► notch 100 Hz ─► [terfilter] ─► |·| ─► low-pass 4 Hz ─► [envelope]
         Butterworth o.2     Butterworth o.1    Q = 5, 2 tingkat   Q = 5            fitur tahap 3   penyearah  Butterworth o.1

Alasan:
  - High-pass 20 Hz: buang offset DC, garis dasar bergeser, dan sebagian besar energi detak jantung.
  - Low-pass 45 Hz: selaras dengan batas hardware shield; buang harmonik dengung.
  - Notch 50 Hz Q = 5 dipasang 2 tingkat: lebih lebar & lebih dalam daripada satu notch sempit (Q = 30),
    karena frekuensi PLN bergeser ±0,5 Hz.
  - Notch 100 Hz: harmonik ke-2 dengung.
  - Orde dibuat rendah karena pitanya sempit & dekat 0 Hz: orde tinggi = delay grup besar (target < 20 ms).
    Tabel pembanding rancangan dicetak di terminal (--compare).
  - Envelope 4 Hz: EMG shield ini hanya ~20–45 Hz, sehingga |x| berdenyut kuat; envelope perlu
    dihaluskan agar tidak "berlubang" saat genggam. Harganya delay ~40 ms. Envelope hanya untuk
    tampilan/pemantauan: keputusan tahap 3–4 memakai fitur jendela dari sinyal terfilter
    (delay < 20 ms). Trade-off lubang vs delay dicetak di --compare.
  - Tidak memakai filtfilt: filtfilt maju-mundur (non-kausal), mustahil untuk real-time.

Keluaran (folder hasil/):
  tahap2_bode.png       magnitudo, fase, delay grup
  tahap2_sinyal.png     mentah vs terfilter vs envelope
  tahap2_spektrum.png   PSD Welch sebelum/sesudah
  ringkasan angka vs target di terminal

Contoh:
  python tahap2_filter.py --input hasil/tahap1_rekam_20261117_111808.csv --compare
  python tahap2_filter.py --sim
"""

import argparse
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import (butter, filtfilt, iirnotch, sosfilt, sosfilt_zi,
                          sosfreqz, tf2sos, welch)

from emg_common import FS, SimSource, adc_to_mv

# Parameter filter (diekspor ke tahap 3 & 4 lewat model JSON)
FILTER_PARAMS = dict(
    fs=FS,
    hp_f=20.0, hp_order=2,                 # high-pass Butterworth
    lp_f=45.0, lp_order=1,                 # low-pass Butterworth
    notches=[[50.0, 5.0, 2], [100.0, 5.0, 1]],   # [frekuensi, Q, jumlah tingkat]
    env_fc=4.0, env_order=1,               # envelope (lihat tabel trade-off di --compare)
)

# Protokol rekaman tahap 1
PROTOCOL = [(0, 3, "rileks"), (3, 7, "genggam"), (7, 10, "rileks")]
SKIP_START, SKIP_END = 1.0, 0.3   # detik dibuang di awal/akhir segmen (waktu reaksi, transisi)


# --------------------------------------------------------------------------
# Rancangan filter
# --------------------------------------------------------------------------
def design_filters(p=None):
    """Kembalikan (sos_utama, sos_envelope)."""
    p = dict(FILTER_PARAMS, **(p or {}))
    fs = p["fs"]
    secs = [butter(p["hp_order"], p["hp_f"], btype="highpass", fs=fs, output="sos"),
            butter(p["lp_order"], p["lp_f"], btype="lowpass", fs=fs, output="sos")]
    for f0, q, n in p["notches"]:
        b, a = iirnotch(f0, q, fs=fs)
        secs += [tf2sos(b, a)] * int(n)
    sos_main = np.vstack(secs)
    sos_env = butter(p["env_order"], p["env_fc"], btype="lowpass", fs=fs, output="sos")
    return sos_main, sos_env


def describe(p=None):
    p = dict(FILTER_PARAMS, **(p or {}))
    notch = ", ".join(f"notch {f:g} Hz Q={q:g}" + (f" ×{n}" if n > 1 else "") for f, q, n in p["notches"])
    return (f"high-pass {p['hp_f']:g} Hz (orde {p['hp_order']}), low-pass {p['lp_f']:g} Hz "
            f"(orde {p['lp_order']}), {notch}; envelope low-pass {p['env_fc']:g} Hz (orde {p['env_order']})")


class CausalFilter:
    """
    Filter streaming: panggil process(potongan) berulang kali.
    State internal (zi) dibawa antar-potongan, sehingga hasilnya identik dengan
    memfilter seluruh sinyal sekaligus (dibuktikan di check_streaming).
    """

    def __init__(self, params=None):
        self.sos_main, self.sos_env = design_filters(params)
        self.zi_main = None
        self.zi_env = sosfilt_zi(self.sos_env) * 0.0

    def process(self, x):
        x = np.asarray(x, dtype=float)
        if len(x) == 0:
            return x, x
        if self.zi_main is None:
            # mulai dari kondisi tunak untuk offset sampel pertama -> tanpa lonjakan awal
            self.zi_main = sosfilt_zi(self.sos_main) * x[0]
        y, self.zi_main = sosfilt(self.sos_main, x, zi=self.zi_main)
        env, self.zi_env = sosfilt(self.sos_env, np.abs(y), zi=self.zi_env)
        return y, env


# --------------------------------------------------------------------------
# Analisis
# --------------------------------------------------------------------------
def group_delay(sos, fs, n=2 ** 15):
    """Delay grup = -dφ/dω (detik), dihitung numerik dari fase."""
    w, h = sosfreqz(sos, worN=np.linspace(0.5, fs / 2, n), fs=fs)
    gd = -np.gradient(np.unwrap(np.angle(h)), 2 * np.pi * w)
    return w, h, gd


def passband_delay(sos, p=None):
    """Delay grup di pita kerja EMG shield (hp_f .. 40 Hz): (median, maks) dalam ms."""
    p = dict(FILTER_PARAMS, **(p or {}))
    w, _, gd = group_delay(sos, p["fs"])
    m = (w >= p["hp_f"]) & (w <= 40.0)
    return float(np.median(gd[m]) * 1e3), float(np.max(gd[m]) * 1e3)


def check_streaming(x, params=None):
    """Bukti: filter per-potongan 20 sampel == filter sekaligus."""
    y_full, e_full = CausalFilter(params).process(x)
    f2 = CausalFilter(params)
    parts = [f2.process(x[i:i + 20]) for i in range(0, len(x), 20)]
    y_str = np.concatenate([q[0] for q in parts])
    e_str = np.concatenate([q[1] for q in parts])
    return max(np.max(np.abs(y_full - y_str)), np.max(np.abs(e_full - e_str)))


def segment_rms(v, label):
    """RMS gabungan semua segmen berlabel `label` (bagian tengahnya saja)."""
    parts = [v[int((a + SKIP_START) * FS): int((b - SKIP_END) * FS)]
             for a, b, l in PROTOCOL if l == label]
    return float(np.sqrt(np.mean(np.concatenate(parts) ** 2)))


def envelope_holes(env):
    """'Lubang' = sampel saat genggam yang envelope-nya di bawah titik tengah rileks–genggam. Target 0 %."""
    relax = np.concatenate([env[int((a + SKIP_START) * FS): int((b - SKIP_END) * FS)]
                            for a, b, l in PROTOCOL if l == "rileks"])
    grip = np.concatenate([env[int((a + SKIP_START) * FS): int((b - SKIP_END) * FS)]
                           for a, b, l in PROTOCOL if l == "genggam"])
    mid = (relax.mean() + grip.mean()) / 2
    return dict(env_relax=float(relax.mean()), env_grip=float(grip.mean()),
                hole_pct=float(np.mean(grip < mid) * 100))


def plot_bode_only(sos_main, sos_env, outdir):
    """Plot Bode (magnitudo, fase, delay grup) -> path PNG."""
    w, h, gd = group_delay(sos_main, FS)
    we, he, gde = group_delay(sos_env, FS)
    fig, axs = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    axs[0].plot(w, 20 * np.log10(np.abs(h) + 1e-12), label="filter utama")
    axs[0].plot(we, 20 * np.log10(np.abs(he) + 1e-12), label="low-pass envelope")
    axs[0].set_ylim(-80, 5)
    axs[0].set_ylabel("Magnitudo (dB)")
    axs[1].plot(w, np.degrees(np.unwrap(np.angle(h))), label="filter utama")
    axs[1].plot(we, np.degrees(np.unwrap(np.angle(he))), label="low-pass envelope")
    axs[1].set_ylabel("Fase (derajat)")
    axs[2].plot(w, gd * 1e3, label="filter utama")
    axs[2].plot(we, gde * 1e3, label="low-pass envelope")
    axs[2].axhline(20, color="r", ls="--", lw=1, label="batas 20 ms")
    axs[2].set_ylim(-5, 60)
    axs[2].set_ylabel("Delay grup (ms)")
    axs[2].set_xlabel("Frekuensi (Hz)")
    axs[2].set_xlim(0, 150)
    for ax in axs:
        ax.axvspan(FILTER_PARAMS["hp_f"], 40, color="tab:green", alpha=0.08)
        for f0 in (50, 100):
            ax.axvline(f0, color="gray", lw=0.6, ls=":")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    axs[0].set_title("Tahap 2 — respons frekuensi (area hijau = pita kerja EMG shield)")
    fig.tight_layout()
    bode_path = os.path.join(outdir, "tahap2_bode.png")
    fig.savefig(bode_path, dpi=150)
    plt.close(fig)
    return bode_path


def compare_designs(x):
    """Tabel pembanding: kenapa rancangan ini yang dipilih."""
    cands = [
        ("Acuan awal: band-pass 20–450 o.4, notch 50 Q30",
         None),
        ("Band-pass 10–40 o.8 (pratinjau tahap 1), notch Q5",
         dict(hp_f=10.0, hp_order=4, lp_f=40.0, lp_order=4, notches=[[50.0, 5.0, 1]])),
        ("HP 10 o.2, LP 45 o.1, notch 50 Q5 ×2, notch 100",
         dict(hp_f=10.0)),
        ("HP 20 o.2, LP 45 o.1, notch 50 Q5 ×2, notch 100  ← dipilih",
         dict()),
        ("HP 25 o.2, LP 45 o.1, notch 50 Q5 ×2, notch 100",
         dict(hp_f=25.0)),
    ]
    print("\n=== Pembanding rancangan (data ini) ===")
    print(f"{'Rancangan':58s} {'RMS rileks':>10s} {'RMS genggam':>11s} {'Rasio':>6s} {'Delay med/maks (ms)':>20s}")
    for name, p in cands:
        if p is None:   # rancangan awal (untuk sensor EMG pita lebar)
            sos = np.vstack([butter(2, [20, 450], btype="bandpass", fs=FS, output="sos"),
                             tf2sos(*iirnotch(50, 30, fs=FS))])
            w, _, gd = group_delay(sos, FS)
            m = (w >= 20) & (w <= 40)
            dmed, dmax = float(np.median(gd[m]) * 1e3), float(np.max(gd[m]) * 1e3)
        else:
            sos, _ = design_filters(p)
            dmed, dmax = passband_delay(sos, p)
        y = sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])[0]
        r, g = segment_rms(y, "rileks"), segment_rms(y, "genggam")
        print(f"{name:58s} {r:10.2f} {g:11.2f} {g / r:5.1f}x {dmed:9.1f} / {dmax:5.1f}")

    print("\n=== Trade-off envelope: kehalusan (lubang) vs delay ===")
    print(f"{'Low-pass envelope':22s} {'Lubang saat genggam':>20s} {'Delay maks (ms)':>16s}")
    for fc, o in [(2, 1), (3, 1), (4, 1), (6, 1), (8, 1), (15, 2)]:
        f_ = CausalFilter(dict(env_fc=float(fc), env_order=o))
        _, e = f_.process(x)
        we, _, g = group_delay(f_.sos_env, FS)
        mark = "  ← dipilih" if (fc, o) == (FILTER_PARAMS["env_fc"], FILTER_PARAMS["env_order"]) else ""
        print(f"{fc:>4g} Hz orde {o:<10d} {envelope_holes(e)['hole_pct']:>18.1f} % {g[we <= fc].max() * 1e3:>15.0f}{mark}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", help="CSV rekaman tahap 1 (kolom t_s,adc)")
    p.add_argument("--sim", action="store_true", help="pakai sinyal sintetis")
    p.add_argument("--compare", action="store_true", help="cetak tabel pembanding rancangan")
    p.add_argument("--bode", action="store_true",
                   help="gambar respons frekuensi (Bode) + delay grup; bisa dipakai tanpa data")
    p.add_argument("--outdir", default="hasil")
    args = p.parse_args()
    if not args.input and not args.sim and not args.bode:
        p.error("isi --input <csv tahap 1>, --sim, atau --bode")
    matplotlib.use("Agg")
    os.makedirs(args.outdir, exist_ok=True)
    if args.bode and not args.input and not args.sim:
        sos_main, sos_env = design_filters()
        path = plot_bode_only(sos_main, sos_env, args.outdir)
        d_med, d_max = passband_delay(sos_main)
        w, h, _ = group_delay(sos_main, FS)
        print("=== Respons frekuensi Tahap 2 ===")
        print(f"Filter      : {describe()}")
        print(f"50 / 100 Hz : {20*np.log10(abs(h[np.argmin(np.abs(w-50))])):.1f} dB / "
              f"{20*np.log10(abs(h[np.argmin(np.abs(w-100))])):.1f} dB")
        print(f"Delay grup  : median {d_med:.1f} ms, maks {d_max:.1f} ms ({FILTER_PARAMS['hp_f']:g}–40 Hz)")
        print(f"Gambar      : {path}")
        return

    # ---- data ----
    if args.sim:
        src = SimSource(realtime=False, seed=1)
        xs, n = [], 0
        while n < PROTOCOL[-1][1] * FS:
            src.intent = any(a <= n / FS < b and l == "genggam" for a, b, l in PROTOCOL)
            xs.append(src.read_chunk()[0])
            n += len(xs[-1])
        x = np.concatenate(xs)[: PROTOCOL[-1][1] * FS]
        label = "sintetis"
    else:
        x = np.loadtxt(args.input, delimiter=",", skiprows=1)[:, 1]
        label = os.path.basename(args.input)
    t = np.arange(len(x)) / FS
    full = len(x) >= PROTOCOL[-1][1] * FS

    # ---- filter kausal ----
    filt = CausalFilter()
    y, env = filt.process(x)
    err = check_streaming(x)
    centered = x - np.median(x)

    # ---- Bode & delay ----
    w, h, gd = group_delay(filt.sos_main, FS)
    we, he, gde = group_delay(filt.sos_env, FS)
    d_med, d_max = passband_delay(filt.sos_main)
    env_max = float(np.max(gde[we <= FILTER_PARAMS["env_fc"]]) * 1e3)
    i50, i100 = np.argmin(np.abs(w - 50)), np.argmin(np.abs(w - 100))
    bode_path = plot_bode_only(filt.sos_main, filt.sos_env, args.outdir)

    # ---- plot sinyal ----
    b, a = butter(FILTER_PARAMS["env_order"], FILTER_PARAMS["env_fc"], fs=FS)
    env_nc = filtfilt(b, a, np.abs(y))
    k = int(0.3 * FS)   # sembunyikan 0,3 s awal (transien)
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axs[0].plot(t, centered, lw=0.3)
    axs[0].set_ylabel("Mentah (ADC)")
    axs[1].plot(t[k:], y[k:], lw=0.4, color="tab:green")
    axs[1].set_ylabel("Terfilter (ADC)")
    axs[2].plot(t[k:], env[k:], color="tab:red", label="envelope kausal (dipakai)")
    axs[2].plot(t[k:], env_nc[k:], color="k", lw=0.8, ls="--", label="pembanding non-kausal (filtfilt)")
    axs[2].set_ylabel("Envelope (ADC)")
    axs[2].set_xlabel("Waktu (s)")
    axs[2].legend(fontsize=8)
    for ax in axs:
        for a0, b0, l in PROTOCOL:
            if l == "genggam":
                ax.axvspan(a0, b0, color="tab:orange", alpha=0.15)
        ax.grid(alpha=0.3)
    axs[0].set_title(f"Tahap 2 — mentah vs terfilter vs envelope ({label})")
    fig.tight_layout()
    sig_path = os.path.join(args.outdir, "tahap2_sinyal.png")
    fig.savefig(sig_path, dpi=150)
    plt.close(fig)

    # ---- spektrum Welch (segmen rileks: dengung paling murni) ----
    NPER = 2 * FS
    segs = [(a + SKIP_START, b - SKIP_END) for a, b, l in PROTOCOL if l == "rileks"] if full else [(1.0, len(x) / FS)]
    Pb, Pa = [], []
    for a0, b0 in segs:
        s = slice(int(a0 * FS), int(b0 * FS))
        n = min(NPER, s.stop - s.start)
        f, P1 = welch(centered[s] - np.mean(centered[s]), fs=FS, nperseg=n, nfft=NPER)
        _, P2 = welch(y[s], fs=FS, nperseg=n, nfft=NPER)
        Pb.append(P1)
        Pa.append(P2)
    Pb, Pa = np.mean(Pb, axis=0), np.mean(Pa, axis=0)
    band = lambda P, lo, hi: P[(f >= lo) & (f <= hi)].sum()
    att50 = 10 * np.log10(band(Pb, 48, 52) / band(Pa, 48, 52))
    att100 = 10 * np.log10(band(Pb, 98, 102) / band(Pa, 98, 102))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.semilogy(f, Pb, lw=0.8, label="sebelum (mentah)")
    ax.semilogy(f, Pa, lw=0.8, label="sesudah (filter utama)")
    for f0 in (50, 100):
        ax.axvline(f0, color="r", ls=":", lw=1)
    ax.set_xlim(0, 250)
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("PSD (ADC²/Hz)")
    ax.set_title(f"Tahap 2 — spektrum Welch saat rileks | 50 Hz turun {att50:.1f} dB, 100 Hz turun {att100:.1f} dB")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    spec_path = os.path.join(args.outdir, "tahap2_spektrum.png")
    fig.savefig(spec_path, dpi=150)
    plt.close(fig)

    # ---- ringkasan ----
    ok = lambda c: "OK" if c else "BELUM"
    print("=== Ringkasan Tahap 2 ===")
    print(f"Data                        : {label}, {len(x)} sampel")
    print(f"Filter                      : {describe()}")
    print(f"Streaming == sekaligus      : selisih maks {err:.1e}  (kausal, bisa real-time)")
    print(f"Respons teori               : {20*np.log10(abs(h[i50])):.1f} dB di 50 Hz, {20*np.log10(abs(h[i100])):.1f} dB di 100 Hz")
    print(f"Komponen 50 Hz turun (PSD)  : {att50:.1f} dB   target >= 20 dB  [{ok(att50 >= 20)}]")
    print(f"Komponen 100 Hz turun (PSD) : {att100:.1f} dB")
    print(f"Delay grup filter utama     : median {d_med:.1f} ms, maks {d_max:.1f} ms "
          f"({FILTER_PARAMS['hp_f']:g}–40 Hz)   target < 20 ms  [{ok(d_max < 20)}]")
    print(f"Delay grup envelope         : puncak {env_max:.1f} ms (0–{FILTER_PARAMS['env_fc']:g} Hz)   "
          "(info: envelope untuk tampilan; keputusan memakai sinyal terfilter)")
    if full:
        r_raw, g_raw = segment_rms(centered - np.mean(centered), "rileks"), segment_rms(centered - np.mean(centered), "genggam")
        r_f, g_f = segment_rms(y, "rileks"), segment_rms(y, "genggam")
        holes = envelope_holes(env)
        print(f"RMS rileks / genggam mentah : {r_raw:.2f} / {g_raw:.2f} ADC  → rasio {g_raw / r_raw:.1f}x")
        print(f"RMS rileks / genggam filter : {r_f:.2f} / {g_f:.2f} ADC  → rasio {g_f / r_f:.1f}x")
        print(f"Envelope rileks / genggam   : {holes['env_relax']:.2f} / {holes['env_grip']:.2f} ADC")
        print(f"Lubang envelope saat genggam: {holes['hole_pct']:.1f} % sampel di bawah ambang tengah  "
              f"target ~0 %  [{ok(holes['hole_pct'] < 5)}]")
    print(f"\nGambar: {bode_path}\n        {sig_path}\n        {spec_path}")
    if args.compare and full:
        compare_designs(x)


if __name__ == "__main__":
    main()
