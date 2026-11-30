# Tangan Robot Terintegrasi EMG — Tugas Proyek UTS SIBC 2026

Rantai lengkap otot → aktuator: sinyal EMG lengan bawah dibaca Arduino Uno + Olimex SHIELD-EKG-EMG
pada 1000 Hz, difilter secara kausal di Python, diubah menjadi fitur (MAV, RMS, WL, ZC), diputuskan
dengan persamaan regresi logistik, lalu menggerakkan servo jari (45° = terbuka, 70° = menggenggam).
Bila PC berhenti, Arduino mengambil alih dengan ambang MAV (fallback).

## Ringkasan hasil (17 November 2026)

| Tahap | Target minimum | Hasil | Bukti |
|---|---|---|---|
| 1. Sinyal real-time | tanpa saturasi; RMS genggam/rileks ≥ 5×; ≥ 490 sampel/s | saturasi 0; 989 sampel/s; rasio 1,1× mentah, **8,2× setelah filter** | `hasil/tahap1/` |
| 2. Filter digital | 50 Hz turun ≥ 20 dB; delay grup < 20 ms; envelope tanpa lubang | **69,3 dB**; delay maks **19,3 ms**; lubang **1,3 %** | `hasil/tahap2/` |
| 3. Persamaan & learning | akurasi CV ≥ 95 %; sesi kedua ≥ 85 % | CV **96,0 %**; sesi kedua **98,1 %** (ambang MAV: 95,1 % / 97,2 %) | `hasil/tahap3/` |
| 4. Kontrol servo | latensi p95 < 400 ms; genggam ≥ 80 %; salah ≤ 3/2 menit; fallback bekerja | median **180 ms**, p95 **208 ms**; benda **30/30**; salah **3/2 menit**; fallback: video | `hasil/tahap4/` |

Rasio mentah tahap 1 rendah karena dengung PLN 50 Hz menyumbang 99,8 % daya sinyal mentah
(lihat Catatan & kegagalan). Latensi diukur dari onset EMG sampai Arduino menerima perintah;
waktu gerak mekanis servo (±40 ms untuk 25°) belum termasuk.

## Isi repositori

```
emg_common.py                 pembaca serial (115200 baud) & simulator EMG
tahap1_realtime_plot.py       tahap 1: plot real-time, rekam bukti 10 s, --filter untuk demo
tahap2_filter.py              tahap 2: rancangan filter, Bode, delay grup, Welch, --compare, --bode
tahap3_learning.py            tahap 3: record / train / test, regresi logistik 4 fitur
tahap4_control.py             tahap 4: run (latensi / salah / bebas) / analyze / benda
model_tahap3.json             model hasil latih (bobot, μ, σ, ambang fallback)
arduino/tahap1_stream/        sketch tahap 1: streaming ADC 1000 Hz
arduino/tahap4_control/       sketch tahap 4: servo, balasan latensi, fallback comb
data/                         rekaman tahap 3: S<sesi>_<subjek>_<label>_<waktu>.csv (2 subjek × 2 label × 2 sesi)
hasil/tahap1/                 rekaman bukti (rekaman 2) + ringkasan; lainnya/ = rekaman uji gain & pemasangan
hasil/tahap2/                 bode, sinyal, spektrum, ringkasan + tabel pembanding rancangan
hasil/tahap3/                 sebaran fitur, keluaran train & test
hasil/tahap4/latensi/         uji latensi 20 kontraksi (resmi)
hasil/tahap4/salah/           uji gerakan salah 2 menit
hasil/tahap4/benda/           uji genggam 3 benda × 10 + tabel_genggam_benda.csv
hasil/tahap4/benda_percobaan1/  percobaan benda pertama (tanpa tabel; kedutan di akhir)
hasil/tahap4/fallback/        awal uji fallback (bukti utama: video)
```

Setiap folder uji tahap 4 berisi `control_log.csv` (keputusan tiap 50 ms), `control_log_raw.csv`
(sampel ADC), `control_log_events.csv` (balasan Arduino), `control_log_meta.json`,
`analyze_output.txt` dan `control_log_analisis.png`.

## Perangkat & pemasangan

- Arduino Uno + **Olimex SHIELD-EKG-EMG**, keluaran mentah. Jumper: **AIN_SEL 1–2 (A0)**, **REF_E tertutup**,
  **3.3V/5V di 5V**, D4/D9 disarankan di D4 (D9 dipakai servo), CAL terbuka. Gain: trimmer **TR1** (±25 putaran).
- Shield ini dirancang untuk EKG: filter analog bawaan 0,16–40 Hz, sehingga EMG yang terbaca hanya
  pita ~20–45 Hz. Rancangan filter tahap 2 disesuaikan dengan ini.
- Servo: sinyal → **D9**, catu 5 V terpisah dengan GND disatukan ke Arduino; kabel servo dijauhkan dari kabel elektroda.
- Elektroda: ketiganya di **lengan yang sama**. L dan R di otot fleksor jari (sisi telapak, ±1/3 dari siku),
  sejajar serat otot, jarak ±2 cm; referensi di tulang siku. Kulit dibersihkan alkohol, kabel dipelintir.
- Laptop memakai baterai dan **tidak disentuh subjek** selama merekam (badan yang menyentuh laptop menaikkan dengung ±6×).
- **Cek cepat sebelum merekam:** saat rileks, `ADC 3 s` di judul plot tahap 1 harus sekitar ±100 dari offset (mis. 420–600).

## Instalasi

```bash
pip install pyserial numpy scipy matplotlib scikit-learn
```

Ganti `COM5` dengan port Arduino. Tutup Serial Monitor sebelum menjalankan script.
Semua script bisa diuji tanpa alat dengan `--sim`.

## Cara menjalankan

### Tahap 1 — baca sinyal
Upload `arduino/tahap1_stream/tahap1_stream.ino` (atau `tahap4_control.ino`, protokolnya sama).
```bash
python tahap1_realtime_plot.py --port COM5            # atur gain: genggam kuat tanpa saturasi
python tahap1_realtime_plot.py --port COM5 --filter   # tampilan setelah filter tahap 2 (demo)
python tahap1_realtime_plot.py --port COM5 --record   # rileks 3 s → genggam 4 s → rileks 3 s
```

### Tahap 2 — filter (tanpa alat)
```bash
python tahap2_filter.py --bode
python tahap2_filter.py --input hasil/tahap1/tahap1_rekam_20261117_111808.csv --compare --outdir hasil/tahap2
```

### Tahap 3 — fitur & learning
```bash
python tahap3_learning.py record --port COM5 --subject A --session 1 --label relax   # 20 s per file
python tahap3_learning.py record --port COM5 --subject A --session 1 --label grip
# ... subjek B; lalu lepas & pasang ulang elektroda dan ulangi dengan --session 2
python tahap3_learning.py --outdir hasil/tahap3 train --session 1                    # -> model_tahap3.json
python tahap3_learning.py --outdir hasil/tahap3 test  --session 2
```

### Tahap 4 — kontrol servo
Upload `arduino/tahap4_control/tahap4_control.ino`.
```bash
python tahap4_control.py run --port COM5 --protocol latensi --log hasil/tahap4/latensi/control_log.csv
python tahap4_control.py run --port COM5 --protocol salah   --log hasil/tahap4/salah/control_log.csv
python tahap4_control.py run --port COM5 --protocol bebas --duration 420 --log hasil/tahap4/benda/control_log.csv
python tahap4_control.py analyze --log hasil/tahap4/latensi/control_log.csv
python tahap4_control.py analyze --log hasil/tahap4/benda/control_log.csv --benda hasil/tahap4/benda/tabel_genggam_benda.csv
```
**Uji fallback:** saat `run` berjalan, tekan Ctrl+C. Setelah 0,5 s Arduino mengirim `#F` dan servo dikendalikan
ambang MAV di Arduino (ambang 90/67 dikirim Python saat `run` dimulai). Jangan membuka port lagi setelahnya:
membuka port me-reset Uno dan ambang kembali ke bawaan.

## Rancangan singkat

- **Sampling:** 1000 Hz dengan `micros()` (jadwal tetap), 115200 baud (beban 52 %).
- **Filter (tahap 2):** high-pass 20 Hz Butterworth orde 2 → low-pass 45 Hz orde 1 → notch 50 Hz Q = 5 dua tingkat
  → notch 100 Hz Q = 5; semuanya kausal (`sosfilt` dengan state). Envelope: low-pass 4 Hz dari |y| (tampilan saja).
- **Fitur (tahap 3):** MAV, RMS, WL, ZC (ambang 0,1 ADC) pada jendela 200 ms, geser 50 ms.
- **Keputusan:** z = b0 + Σ wi·(fi − μi)/σi, P = 1/(1 + e^−z); P > 0,6 → S70, P < 0,4 → S45, di antaranya tahan;
  voting mayoritas 3 keputusan; heartbeat tiap 200 ms. Persamaan dihitung dengan numpy saja.
- **Fallback Arduino:** filter comb c[n] = x[n] − 2x[n−20] + x[n−40] (membuang DC, 50 Hz dan semua harmoniknya),
  MAV 200 ms dengan ring buffer, histeresis on/off.
- **Latensi:** posisi balasan `#A70` di aliran sampel = jam Arduino, sehingga jeda USB dan Python ikut terukur.

## Protokol serial

| Arah | Pesan | Arti |
|---|---|---|
| Arduino → PC | `<0..1023>` | satu sampel ADC per baris, 1000 Hz |
| Arduino → PC | `#A<sudut>` / `#B<sudut>` | servo bergerak karena PC / fallback |
| Arduino → PC | `#F`, `#T<on>,<off>` | masuk fallback; ambang fallback diterima |
| PC → Arduino | `S<sudut>` | gerakkan servo (juga heartbeat tiap 200 ms) |
| PC → Arduino | `T<on>,<off>` | ambang fallback (satuan 0,1 ADC) dari tahap 3 |

## Catatan & kegagalan yang ditemukan

- **Dengung PLN 50 Hz** menguasai sinyal mentah (99,8 % daya) dan berubah ±55 sampai ±430 ADC antar-pemasangan;
  frekuensinya bergeser 49,5–50,5 Hz dan disertai harmonik 100–250 Hz. Ditangani dengan notch lebar dua tingkat,
  low-pass 45 Hz, dan cek kualitas sinyal sebelum merekam.
- **Gain:** menaikkan gain (rekaman 2 → 4) memperbesar dengung dari ±55 ke ±420 ADC tanpa memperbaiki pemisahan
  otot; gain rekaman 2 dipilih. Rekamannya ada di `hasil/tahap1/lainnya/`.
- **Detak jantung (EKG)** ikut terekam pada gain lebih tinggi (lonjakan tiap ±1,04 s); high-pass 20 Hz meredamnya.
- **Baud 230400** tidak bisa dibuat persis oleh Uno 16 MHz (222 222, galat 3,5 %): data Arduino→PC masih terbaca
  (±1 % baris hilang, 989 sampel/s), tetapi perintah PC→Arduino gagal total. Diganti 115200.
- **Dengung sangat besar** (subjek menyentuh laptop) membuat filter Python kebobolan dan P(grip) macet di 1, sementara
  fallback comb tetap bekerja. Rencana perbaikan: filter Python yang setahan fallback terhadap harmonik.
- **Artefak awal program:** jendela keputusan pertama (detik 0,2) terkena transien filter sehingga servo menggenggam
  ±50 ms; terhitung sebagai 1 dari 3 gerakan salah. Rencana perbaikan: masa pemanasan 0,5 s.
- **Kedutan servo** setelah ±200 s uji benda (otot lelah, elektroda/kabel bergeser); dikurangi dengan istirahat,
  plester kabel, atau `--vote 5`.

## Hubungan dengan program acuan

Program acuan (`emg_ml_robot_hand.py`, `emg_robot_hand.ino`) dipakai sebagai titik awal:

- **Dipertahankan:** sampling laju tetap dengan `micros()`, parser perintah `S<sudut>` non-blocking,
  watchdog PC, alur record → train → run, rumus MAV/RMS/WL/ZC.
- **Diubah:** 500 → 1000 Hz; filter kausal ditambahkan (belum ada di acuan); Random Forest 8 fitur → regresi
  logistik 4 fitur dengan persamaan numpy; validasi silang acak per jendela → per blok 5 s + uji sesi kedua;
  histeresis, log, dan pengukuran latensi ditambahkan.
- **Perbaikan bug fallback:** acuan memakai rata-rata ADC mentah > 150; untuk sensor mentah nilai ini selalu ~512
  sehingga servo selalu menggenggam. Sekarang fallback memakai MAV dari sinyal comb dengan histeresis.

## Video demo

Tautan video (≤ 3 menit): _isi tautan di sini_
