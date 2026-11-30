/*
 * Tahap 4 — Kontrol servo dari PC + fallback ambang di Arduino
 * ------------------------------------------------------------
 * Diturunkan dari program acuan emg_robot_hand.ino (pola sampling micros(),
 * parser perintah non-blocking, watchdog PC). Perubahan:
 *   - 1000 Hz, 115200 baud (230400 meleset 3,5 % di Uno 16 MHz), kirim "<adc>\n" saja (protokol sama dengan tahap 1)
 *   - Balasan "#A<sudut>" saat servo diperintah PC berubah posisi -> untuk ukur latensi
 *   - Watchdog 500 ms (kode acuan 1000 ms)
 *   - PERBAIKAN fallback: kode acuan membandingkan rata-rata nilai ADC mentah (> 150).
 *     Untuk sensor RAW, nilai itu selalu ~512 (offset), sehingga fallback selalu "genggam".
 *     Pada Olimex SHIELD-EKG-EMG sinyal mentah juga didominasi dengung 50 Hz (±55 ADC vs
 *     EMG ±2 ADC), jadi |adc − offset| pun tidak membedakan rileks dan genggam.
 *     Di sini fallback memakai comb ganda c[n] = x[n] − 2x[n−20] + x[n−40]:
 *     20 sampel = satu periode 50 Hz pada 1000 Hz, sehingga DC, 50 Hz dan semua harmoniknya
 *     jatuh di nol filter. Lalu MAV = rata-rata |c| dalam 200 ms + histeresis (ambang on/off).
 *     Cukup penjumlahan bilangan bulat, ringan untuk Uno.
 *   - Ambang fallback dikirim dari PC: "T<on>,<off>" dalam satuan 0,1 ADC (dihitung di tahap 3)
 *
 * Pesan ke PC:  "#A<sudut>" servo digerakkan oleh PC
 *               "#F"        PC diam > 500 ms, pindah ke mode fallback
 *               "#B<sudut>" servo digerakkan oleh fallback
 *               "#T<on>,<off>" ambang fallback diterima
 */
#include <Servo.h>

#define ANALOG_PIN     A0
#define SERVO_PIN      9
#define ANGLE_RELAX    45
#define ANGLE_GRIP     70
#define BAUD           115200
#define SAMPLE_US      1000UL     // 1000 Hz
#define PC_TIMEOUT_MS  500UL
#define FB_WIN         200        // jendela MAV fallback: 200 sampel = 200 ms

Servo servo;

// --- fallback ---
int      fbOn  = 30;              // ambang bawaan, satuan 0,1 ADC (3,0); ditimpa perintah "T"
int      fbOff = 20;              // (2,0 ADC)
int16_t  rawBuf[40];              // 40 sampel mentah terakhir untuk comb ganda
uint8_t  rawIdx = 0;              // rawBuf[rawIdx] = x[n-40], rawBuf[(rawIdx+20)%40] = x[n-20]
uint16_t devBuf[FB_WIN];          // |c| terakhir (ring buffer)
uint32_t devSum = 0;
uint16_t devIdx = 0;
uint16_t warmup = 0;              // abaikan keputusan sampai buffer terisi
bool     fbGrip = false;

// --- mode PC ---
bool          pcMode    = false;
unsigned long lastPcCmd = 0;
unsigned long nextSample;
int           currentAngle = ANGLE_RELAX;

char    cmdBuf[16];
uint8_t cmdLen = 0;

void moveServo(int angle, char tag) {
  if (angle == currentAngle) return;   // hanya lapor bila benar-benar berubah
  servo.write(angle);
  currentAngle = angle;
  Serial.print('#'); Serial.print(tag); Serial.println(angle);
}

void handleCommand(const char *s) {
  if (s[0] == 'S' || s[0] == 's') {             // "S70"
    int angle = constrain(atoi(s + 1), 0, 180);
    pcMode = true;
    lastPcCmd = millis();
    moveServo(angle, 'A');
  } else if (s[0] == 'T' || s[0] == 't') {      // "T40,28"
    const char *comma = strchr(s, ',');
    if (comma) {
      fbOn  = atoi(s + 1);
      fbOff = atoi(comma + 1);
      Serial.print("#T"); Serial.print(fbOn); Serial.print(','); Serial.println(fbOff);
    }
  }
}

void setup() {
  Serial.begin(BAUD);
  servo.attach(SERVO_PIN);
  servo.write(ANGLE_RELAX);
  for (int i = 0; i < FB_WIN; i++) devBuf[i] = 0;
  for (int i = 0; i < 40; i++) rawBuf[i] = 512;
  nextSample = micros();
}

void loop() {
  // 1) perintah dari PC (non-blocking)
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (cmdLen > 0) { cmdBuf[cmdLen] = '\0'; handleCommand(cmdBuf); cmdLen = 0; }
    } else if (cmdLen < sizeof(cmdBuf) - 1) {
      cmdBuf[cmdLen++] = c;
    }
  }

  // 2) sampling laju tetap
  unsigned long now = micros();
  if ((long)(now - nextSample) >= 0) {
    nextSample += SAMPLE_US;
    int raw = analogRead(ANALOG_PIN);
    Serial.println(raw);

    // MAV fallback dari comb ganda (buang DC, 50 Hz, dan harmoniknya)
    int c = raw - 2 * rawBuf[(rawIdx + 20) % 40] + rawBuf[rawIdx];
    rawBuf[rawIdx] = raw;
    rawIdx = (rawIdx + 1) % 40;
    uint16_t dev = (uint16_t)abs(c);
    devSum += dev;
    devSum -= devBuf[devIdx];
    devBuf[devIdx] = dev;
    devIdx = (devIdx + 1) % FB_WIN;
    int mav10 = devSum / (FB_WIN / 10);         // MAV dalam satuan 0,1 ADC
    if (warmup < 300) warmup++;

    // 3) watchdog: PC diam terlalu lama -> fallback
    if (pcMode && (millis() - lastPcCmd > PC_TIMEOUT_MS)) {
      pcMode = false;
      fbGrip = (currentAngle == ANGLE_GRIP);
      Serial.println("#F");
    }
    if (!pcMode && warmup >= 300) {
      if (!fbGrip && mav10 > fbOn)       fbGrip = true;    // histeresis
      else if (fbGrip && mav10 < fbOff)  fbGrip = false;
      moveServo(fbGrip ? ANGLE_GRIP : ANGLE_RELAX, 'B');
    }
  }
}
