"""
emg_common.py — bagian yang dipakai bersama oleh tahap 1–4
==========================================================
- Konstanta sistem (laju sampel, baud, ADC).
- SerialSource : membaca aliran dari Arduino per potongan (chunk).
- SimSource    : sinyal EMG sintetis untuk menguji program tanpa alat.

Protokol serial (sama untuk sketch tahap 1 dan tahap 4):
  Arduino -> PC : satu angka ADC per baris "<0..1023>\\n" pada 1000 Hz
                  baris yang diawali '#' adalah pesan status, mis. "#A70" (servo ke 70°)
  PC -> Arduino : "S<sudut>\\n" (gerakkan servo), "T<on>,<off>\\n" (ambang fallback)

Posisi pesan '#' di dalam aliran sampel dicatat. Karena Arduino mengirim sampel
dengan laju tetap, indeks sampel = jam Arduino. Jadi waktu kejadian di Arduino
bisa diukur tepat tanpa terpengaruh jeda USB atau Python.
"""

import sys
import time

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

FS = 1000          # Hz
BAUD = 115200     # 230400 tidak bisa dibuat persis oleh Uno 16 MHz (meleset 3,5 %): PC→Arduino gagal
ADC_MAX = 1023
VREF = 5.0         # V


def adc_to_mv(x):
    return np.asarray(x, dtype=float) * VREF / ADC_MAX * 1000.0


# --------------------------------------------------------------------------
class SerialSource:
    """Aliran dari Arduino asli."""

    def __init__(self, port):
        try:
            import serial
        except ImportError:
            sys.exit("pyserial belum terpasang: pip install pyserial")
        self.ser = serial.Serial(port, BAUD, timeout=0.1)
        time.sleep(2.0)                  # Uno reset saat port dibuka
        self.ser.reset_input_buffer()
        self._rest = b""
        self.intent = False              # tidak dipakai (hanya untuk SimSource)

    def read_chunk(self):
        """Kembalikan (sampel: np.ndarray, pesan: list[(indeks_dalam_chunk, teks)])."""
        n = self.ser.in_waiting
        data = self.ser.read(n if n else 1)
        self._rest += data
        *lines, self._rest = self._rest.split(b"\n")
        samples, events = [], []
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith(b"#"):
                events.append((len(samples), ln[1:].decode("ascii", "ignore")))
                continue
            try:
                samples.append(int(ln))
            except ValueError:
                pass                     # baris rusak (mis. potongan pertama) dibuang
        return np.asarray(samples, dtype=float), events

    def send(self, text):
        self.ser.write((text + "\n").encode("ascii"))

    def close(self):
        self.ser.close()


# --------------------------------------------------------------------------
class SimSource:
    """
    EMG sintetis yang meniru Olimex SHIELD-EKG-EMG di ADC Uno (dikalibrasi dari rekaman 17/11/2026):
      offset ~512 + EMG (noise pita ~20–45 Hz karena filter hardware shield 40 Hz;
      RMS terfilter ±0,25 ADC rileks, ±2 ADC genggam) + dengung 50 Hz (±55 ADC) dan harmonik 100 Hz
      + artefak gerak frekuensi rendah. Pembulatan ke bilangan bulat = kuantisasi ADC.
    Atribut `intent` (True = genggam) diatur dari luar.
    Juga meniru Arduino tahap 4: perintah "S.." dibalas "#A.." beberapa ms kemudian.
    """

    def __init__(self, realtime=True, seed=0, gain=1.0, offset=512.0,
                 relax_amp=0.15, grip_amp=3.0, hum=55.0, chunk=20,
                 ack_delay=3):
        self.realtime = realtime
        self.rng = np.random.default_rng(seed)
        self.gain, self.offset = gain, offset
        self.relax_amp, self.grip_amp = relax_amp, grip_amp
        self.hum, self.chunk, self.ack_delay = hum, chunk, ack_delay
        self.sos = butter(2, [20, 45], btype="band", fs=FS, output="sos")
        self.zi = sosfilt_zi(self.sos) * 0.0
        # skala supaya noise pita bersatuan std = 1
        self.norm = 1.0 / np.std(sosfilt(self.sos, self.rng.standard_normal(20000)))
        self.level = relax_amp
        self.tau = 0.03 * FS            # otot naik/turun ~30 ms
        self.phase = self.rng.uniform(0, 2 * np.pi)
        self.intent = False
        self.n = 0
        self.pending = []               # (indeks_jatuh_tempo, teks)
        self.t0 = time.perf_counter()

    def read_chunk(self):
        k = self.chunk
        if self.realtime:
            target = self.t0 + (self.n + k) / FS
            dt = target - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
        white = self.rng.standard_normal(k)
        bp, self.zi = sosfilt(self.sos, white, zi=self.zi)
        tgt = self.grip_amp if self.intent else self.relax_amp
        decay = np.exp(-np.arange(1, k + 1) / self.tau)
        amps = tgt + (self.level - tgt) * decay
        self.level = amps[-1]
        t = (self.n + np.arange(k)) / FS
        # kekuatan genggam tidak pernah konstan: modulasi pelan +-25 %
        wobble = 1.0 + 0.25 * np.sin(2 * np.pi * 0.3 * t + self.phase)
        x = (self.offset
             + self.gain * bp * self.norm * amps * wobble
             + self.hum * np.sin(2 * np.pi * 50 * t)
             + 0.04 * self.hum * np.sin(2 * np.pi * 100 * t + 1.0)
             + 1.2 * self.rng.standard_normal(k)                   # noise elektronik pita lebar
             + 6.0 * np.sin(2 * np.pi * 0.4 * t))         # artefak gerak pelan
        x = np.clip(np.round(x), 0, ADC_MAX)

        events, keep = [], []
        for due, txt in self.pending:
            if due < self.n + k:
                events.append((max(0, due - self.n), txt))
            else:
                keep.append((due, txt))
        self.pending = keep
        self.n += k
        return x, events

    def send(self, text):
        if text.startswith("S"):
            # seperti Arduino: balas hanya bila sudut berubah
            if text[1:] != getattr(self, "_angle", None):
                self._angle = text[1:]
                self.pending.append((self.n + self.ack_delay, "A" + text[1:]))
        elif text.startswith("T"):
            self.pending.append((self.n + self.ack_delay, "T" + text[1:]))

    def close(self):
        pass
