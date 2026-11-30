/*
 * Tahap 1 — Streaming EMG mentah ke PC
 * ------------------------------------
 * - Baca sensor EMG (raw) di A0 pada laju TETAP 1000 Hz (pakai micros(), bukan delay()).
 * - Kirim satu angka per baris: "<adc>\n"  (0..1023)
 * - Baud 115200: 1000 sampel/s x maks 6 byte ("1023\r\n") = 6000 byte/s,
 *   di bawah kapasitas ~11500 byte/s (52 %) -> tidak ada sampel yang tertahan.
 *
 * Kenapa 1000 Hz? Energi EMG permukaan ada di ~20–450 Hz.
 * Nyquist: fs harus > 2 x 450 Hz = 900 Hz.
 */

#define ANALOG_PIN  A0
#define BAUD        115200
#define SAMPLE_US   1000UL    // 1000 us -> 1000 Hz

unsigned long nextSample;

void setup() {
  Serial.begin(BAUD);
  nextSample = micros();
}

void loop() {
  unsigned long now = micros();
  if ((long)(now - nextSample) >= 0) {
    nextSample += SAMPLE_US;          // jadwal tetap, tidak menumpuk error
    int raw = analogRead(ANALOG_PIN); // ~112 us di Uno, aman untuk 1000 Hz
    Serial.println(raw);
  }
}
