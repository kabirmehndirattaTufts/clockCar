// Cardbot sketch (MCU side of the UNO Q). Motors + MPU-6050 yaw, called from server.py over the Bridge.
//
// Gyro drift fix: whenever the motors have been off for STILL_MS, the car can't be turning,
// so the sketch slowly learns the gyro's resting offset (auto-zero) and ignores tiny rates.
// While the motors run, every reading counts, so turns stay accurate.
//
// Provided to Python: set_motors(l, r), set_four(fl, rl, fr, rr), test_motor(idx, speed),
//   zero_yaw(), calibrate_gyro(), get_yaw(), get_gz(), get_bus(), get_bias(),
//   matrix_clear(), matrix_add(char code), matrix_show(loops)  (LED matrix text)

#include <Wire.h>
#include "Arduino_RouterBridge.h"

// motor = {PWM pin, DIR pin, direction (+1 or -1 if that motor is wired backwards)}
const int FL[3] = {5, 4, 1};
const int RL[3] = {6, 7, -1};
const int FR[3] = {9, 8, 1};
const int RR[3] = {10, 2, 1};
const int* MOTORS[4] = {FL, RL, FR, RR};

// ======================= settings =======================
const unsigned long WATCHDOG_MS = 500;   // stop the motors if no command arrives for this long
const unsigned long IMU_US = 5000;       // read the gyro at 200 Hz
const float LSB_PER_DPS = 65.5f;         // +-500 deg/s range
const unsigned long STILL_MS = 600;      // motors off this long = car is sitting still
const float STILL_GATE = 1.0f;           // at rest, rates below this (deg/s) count as zero
const float BIAS_ALPHA = 0.002f;         // auto-zero speed (about 2.5 s time constant)
const float BIAS_TRUST = 3.0f;           // only auto-zero when the rate is small (not being moved by hand)
const int CAL_SAMPLES = 400;             // calibrate_gyro(): average this many readings (2 s)
const uint32_t I2C_HZ = 100000;          // 100 kHz: more tolerant of long or loose wires than 400 kHz
const float GLITCH_DPS = 60.0f;          // a reading this far from its neighbours is counted as a glitch
// ========================================================

TwoWire* imu = nullptr;
int bus = -1;
uint8_t addr = 0x68;
volatile float yaw = 0.0f, gzNow = 0.0f, bias = 0.0f;
volatile bool calReq = false, zeroReq = false;
volatile int cmd[4] = {0, 0, 0, 0};
volatile unsigned long lastCmd = 0, lastNonzero = 0;
unsigned long lastImu = 0, lastSearch = 0, lastPrint = 0;
int failCount = 0;
float hist[5] = {0, 0, 0, 0, 0};         // last 5 raw readings, for the spike filter
int histN = 0;
volatile unsigned long glitches = 0;

float median5(const float* v) {           // middle value of 5: one or two bad readings can't get through
  float a[5];
  for (int i = 0; i < 5; i++) a[i] = v[i];
  for (int i = 1; i < 5; i++) {
    float x = a[i];
    int j = i - 1;
    while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; }
    a[j + 1] = x;
  }
  return a[2];
}

float absf(float x) { return x < 0 ? -x : x; }   // the UNO Q build doesn't link fabs

// ---------------- motors ----------------
void setMotor(const int* m, int speed) {
  speed *= m[2];
  if (speed > 255) speed = 255;
  if (speed < -255) speed = -255;
  if (speed >= 0) {
    digitalWrite(m[1], LOW);
    analogWrite(m[0], speed);           // 0 = both inputs LOW = brake
  } else {
    digitalWrite(m[1], HIGH);
    analogWrite(m[0], 255 + speed);     // reverse uses the inverted duty
  }
}

bool anyCmd() {
  return cmd[0] != 0 || cmd[1] != 0 || cmd[2] != 0 || cmd[3] != 0;
}

void applyAll() {
  for (int i = 0; i < 4; i++) setMotor(MOTORS[i], cmd[i]);
}

void setAll(int fl, int rl, int fr, int rr) {
  cmd[0] = fl; cmd[1] = rl; cmd[2] = fr; cmd[3] = rr;
  lastCmd = millis();
  if (anyCmd()) lastNonzero = lastCmd;
  applyAll();
}

void stopAll() {
  cmd[0] = cmd[1] = cmd[2] = cmd[3] = 0;
  applyAll();
}

// ---------------- LED matrix (8 rows x 13 columns) ----------------
// Text arrives one character per call (matrix_add), then matrix_show starts it: short text (2 letters, like
// "Hi") is shown still and stays up; longer text scrolls MATRIX_LOOPS times and then clears.
// The scroller runs from the top of loop() and never blocks, so the gyro and motors keep their timing.
extern "C" void matrixBegin();
extern "C" void matrixWrite(const uint32_t* buf);

const int MROWS = 8, MCOLS = 13;
const unsigned long SCROLL_MS = 90;      // one column step every 90 ms
const int MAX_TEXT = 48;
const bool MIRROR_X = false;             // flip these if the text shows up backwards or upside down
const bool FLIP_Y = false;

// 5x7 font, ASCII 32-126, one byte per column, bit 0 = top row. Adafruit GFX "classic" font (BSD license).
const uint8_t FONT5X7[95][5] = {
  {0x00, 0x00, 0x00, 0x00, 0x00},  //  
  {0x00, 0x00, 0x5F, 0x00, 0x00},  // !
  {0x00, 0x07, 0x00, 0x07, 0x00},  // "
  {0x14, 0x7F, 0x14, 0x7F, 0x14},  // #
  {0x24, 0x2A, 0x7F, 0x2A, 0x12},  // $
  {0x23, 0x13, 0x08, 0x64, 0x62},  // %
  {0x36, 0x49, 0x56, 0x20, 0x50},  // &
  {0x00, 0x08, 0x07, 0x03, 0x00},  // quote
  {0x00, 0x1C, 0x22, 0x41, 0x00},  // (
  {0x00, 0x41, 0x22, 0x1C, 0x00},  // )
  {0x2A, 0x1C, 0x7F, 0x1C, 0x2A},  // *
  {0x08, 0x08, 0x3E, 0x08, 0x08},  // +
  {0x00, 0x80, 0x70, 0x30, 0x00},  // ,
  {0x08, 0x08, 0x08, 0x08, 0x08},  // -
  {0x00, 0x00, 0x60, 0x60, 0x00},  // .
  {0x20, 0x10, 0x08, 0x04, 0x02},  // /
  {0x3E, 0x51, 0x49, 0x45, 0x3E},  // 0
  {0x00, 0x42, 0x7F, 0x40, 0x00},  // 1
  {0x72, 0x49, 0x49, 0x49, 0x46},  // 2
  {0x21, 0x41, 0x49, 0x4D, 0x33},  // 3
  {0x18, 0x14, 0x12, 0x7F, 0x10},  // 4
  {0x27, 0x45, 0x45, 0x45, 0x39},  // 5
  {0x3C, 0x4A, 0x49, 0x49, 0x31},  // 6
  {0x41, 0x21, 0x11, 0x09, 0x07},  // 7
  {0x36, 0x49, 0x49, 0x49, 0x36},  // 8
  {0x46, 0x49, 0x49, 0x29, 0x1E},  // 9
  {0x00, 0x00, 0x14, 0x00, 0x00},  // :
  {0x00, 0x40, 0x34, 0x00, 0x00},  // ;
  {0x00, 0x08, 0x14, 0x22, 0x41},  // <
  {0x14, 0x14, 0x14, 0x14, 0x14},  // =
  {0x00, 0x41, 0x22, 0x14, 0x08},  // >
  {0x02, 0x01, 0x59, 0x09, 0x06},  // ?
  {0x3E, 0x41, 0x5D, 0x59, 0x4E},  // @
  {0x7C, 0x12, 0x11, 0x12, 0x7C},  // A
  {0x7F, 0x49, 0x49, 0x49, 0x36},  // B
  {0x3E, 0x41, 0x41, 0x41, 0x22},  // C
  {0x7F, 0x41, 0x41, 0x41, 0x3E},  // D
  {0x7F, 0x49, 0x49, 0x49, 0x41},  // E
  {0x7F, 0x09, 0x09, 0x09, 0x01},  // F
  {0x3E, 0x41, 0x41, 0x51, 0x73},  // G
  {0x7F, 0x08, 0x08, 0x08, 0x7F},  // H
  {0x00, 0x41, 0x7F, 0x41, 0x00},  // I
  {0x20, 0x40, 0x41, 0x3F, 0x01},  // J
  {0x7F, 0x08, 0x14, 0x22, 0x41},  // K
  {0x7F, 0x40, 0x40, 0x40, 0x40},  // L
  {0x7F, 0x02, 0x1C, 0x02, 0x7F},  // M
  {0x7F, 0x04, 0x08, 0x10, 0x7F},  // N
  {0x3E, 0x41, 0x41, 0x41, 0x3E},  // O
  {0x7F, 0x09, 0x09, 0x09, 0x06},  // P
  {0x3E, 0x41, 0x51, 0x21, 0x5E},  // Q
  {0x7F, 0x09, 0x19, 0x29, 0x46},  // R
  {0x26, 0x49, 0x49, 0x49, 0x32},  // S
  {0x03, 0x01, 0x7F, 0x01, 0x03},  // T
  {0x3F, 0x40, 0x40, 0x40, 0x3F},  // U
  {0x1F, 0x20, 0x40, 0x20, 0x1F},  // V
  {0x3F, 0x40, 0x38, 0x40, 0x3F},  // W
  {0x63, 0x14, 0x08, 0x14, 0x63},  // X
  {0x03, 0x04, 0x78, 0x04, 0x03},  // Y
  {0x61, 0x59, 0x49, 0x4D, 0x43},  // Z
  {0x00, 0x7F, 0x41, 0x41, 0x41},  // [
  {0x02, 0x04, 0x08, 0x10, 0x20},  // backslash
  {0x00, 0x41, 0x41, 0x41, 0x7F},  // ]
  {0x04, 0x02, 0x01, 0x02, 0x04},  // ^
  {0x40, 0x40, 0x40, 0x40, 0x40},  // _
  {0x00, 0x03, 0x07, 0x08, 0x00},  // `
  {0x20, 0x54, 0x54, 0x78, 0x40},  // a
  {0x7F, 0x28, 0x44, 0x44, 0x38},  // b
  {0x38, 0x44, 0x44, 0x44, 0x28},  // c
  {0x38, 0x44, 0x44, 0x28, 0x7F},  // d
  {0x38, 0x54, 0x54, 0x54, 0x18},  // e
  {0x00, 0x08, 0x7E, 0x09, 0x02},  // f
  {0x18, 0xA4, 0xA4, 0x9C, 0x78},  // g
  {0x7F, 0x08, 0x04, 0x04, 0x78},  // h
  {0x00, 0x44, 0x7D, 0x40, 0x00},  // i
  {0x20, 0x40, 0x40, 0x3D, 0x00},  // j
  {0x7F, 0x10, 0x28, 0x44, 0x00},  // k
  {0x00, 0x41, 0x7F, 0x40, 0x00},  // l
  {0x7C, 0x04, 0x78, 0x04, 0x78},  // m
  {0x7C, 0x08, 0x04, 0x04, 0x78},  // n
  {0x38, 0x44, 0x44, 0x44, 0x38},  // o
  {0xFC, 0x18, 0x24, 0x24, 0x18},  // p
  {0x18, 0x24, 0x24, 0x18, 0xFC},  // q
  {0x7C, 0x08, 0x04, 0x04, 0x08},  // r
  {0x48, 0x54, 0x54, 0x54, 0x24},  // s
  {0x04, 0x04, 0x3F, 0x44, 0x24},  // t
  {0x3C, 0x40, 0x40, 0x20, 0x7C},  // u
  {0x1C, 0x20, 0x40, 0x20, 0x1C},  // v
  {0x3C, 0x40, 0x30, 0x40, 0x3C},  // w
  {0x44, 0x28, 0x10, 0x28, 0x44},  // x
  {0x4C, 0x90, 0x90, 0x90, 0x7C},  // y
  {0x44, 0x64, 0x54, 0x4C, 0x44},  // z
  {0x00, 0x08, 0x36, 0x41, 0x00},  // {
  {0x00, 0x00, 0x77, 0x00, 0x00},  // |
  {0x00, 0x41, 0x36, 0x08, 0x00},  // }
  {0x02, 0x01, 0x02, 0x04, 0x02},  // ~
};

char mtext[MAX_TEXT + 1];
int mlen = 0, mcol = 0, mloops = 0;
bool mscroll = false;
unsigned long mlast = 0;
uint32_t mbuf[4];

uint8_t textColumn(int v) {             // column v of the strip: 13 blank columns, then 6 columns per letter
  if (v < MCOLS) return 0;
  int k = v - MCOLS, ch = k / 6, cx = k % 6;
  if (ch >= mlen || cx == 5) return 0;
  int c = (unsigned char)mtext[ch];
  if (c < 32 || c > 126) c = '?';
  return FONT5X7[c - 32][cx];
}

void setPixel(int x, int y) {
  if (MIRROR_X) x = MCOLS - 1 - x;
  if (FLIP_Y) y = MROWS - 1 - y;
  int idx = y * MCOLS + x;
  mbuf[idx / 32] |= (1UL << (idx % 32));
}

void drawStrip(int start) {               // draw 13 columns of the strip starting at column `start`
  mbuf[0] = mbuf[1] = mbuf[2] = mbuf[3] = 0;
  for (int x = 0; x < MCOLS; x++) {
    uint8_t bits = textColumn(start + x);
    for (int y = 0; y < 7; y++) if (bits & (1 << y)) setPixel(x, y);
  }
  matrixWrite(mbuf);
}

void matrixTick(unsigned long now) {
  if (!mscroll || now - mlast < SCROLL_MS) return;
  mlast = now;
  drawStrip(mcol);
  mcol++;
  if (mcol > MCOLS + mlen * 6) {          // scrolled all the way off
    mcol = 0;
    if (--mloops <= 0) {
      mscroll = false;
      mbuf[0] = mbuf[1] = mbuf[2] = mbuf[3] = 0;
      matrixWrite(mbuf);
    }
  }
}

void matrix_clear() {
  mlen = 0;
  mscroll = false;
  mbuf[0] = mbuf[1] = mbuf[2] = mbuf[3] = 0;
  matrixWrite(mbuf);
}

void matrix_add(int c) {
  if (mlen < MAX_TEXT) { mtext[mlen++] = (char)c; mtext[mlen] = 0; }
}

void matrix_show(int loops) {
  int width = mlen * 6 - 1;
  if (width <= MCOLS) {                   // fits: show it still, centered, and leave it up
    mscroll = false;
    drawStrip(MCOLS - (MCOLS - width) / 2);
  } else {
    mcol = 0;
    mloops = loops < 1 ? 1 : loops;
    mscroll = true;
  }
}

// ---------------- functions Python calls ----------------
void set_motors(int l, int r) { setAll(l, l, r, r); }
void set_four(int fl, int rl, int fr, int rr) { setAll(fl, rl, fr, rr); }
void test_motor(int idx, int speed) {
  int c[4] = {0, 0, 0, 0};
  if (idx >= 0 && idx < 4) c[idx] = speed;
  setAll(c[0], c[1], c[2], c[3]);
}
void zero_yaw() { zeroReq = true; }
void calibrate_gyro() { calReq = true; }
float get_yaw() { return yaw; }
float get_gz() { return gzNow; }
int get_bus() { return bus; }
float get_bias() { return bias; }
int get_glitches() { return (int)glitches; }

// ---------------- IMU ----------------
bool writeReg(uint8_t reg, uint8_t val) {
  imu->beginTransmission(addr);
  imu->write(reg);
  imu->write(val);
  return imu->endTransmission() == 0;
}

int readRegOn(TwoWire* w, uint8_t a, uint8_t reg) {
  w->beginTransmission(a);
  w->write(reg);
  if (w->endTransmission(false) != 0) return -1;
  if (w->requestFrom(a, (uint8_t)1) != 1) return -1;
  return w->read();
}

void setupIMU() {
  writeReg(0x6B, 0x00);   // wake up
  delay(50);
  writeReg(0x1A, 0x03);   // low-pass about 44 Hz
  writeReg(0x1B, 0x08);   // gyro +-500 deg/s
}

bool findIMU() {
  TwoWire* wires[2] = {&Wire, &Wire1};
  uint8_t addrs[2] = {0x68, 0x69};
  for (int b = 0; b < 2; b++) {
    wires[b]->begin();
    wires[b]->setClock(I2C_HZ);
    for (int a = 0; a < 2; a++) {
      int who = readRegOn(wires[b], addrs[a], 0x75);
      if (who > 0 && who != 0xFF) {
        imu = wires[b];
        bus = b;
        addr = addrs[a];
        setupIMU();
        return true;
      }
    }
  }
  imu = nullptr;
  bus = -1;
  return false;
}

bool readGz(float &dps) {
  imu->beginTransmission(addr);
  imu->write(0x47);                     // GYRO_ZOUT_H
  if (imu->endTransmission(false) != 0) return false;
  if (imu->requestFrom(addr, (uint8_t)2) != 2) return false;
  int hi = imu->read();                 // read high and low bytes in order
  int lo = imu->read();
  int16_t raw = (int16_t)((hi << 8) | lo);
  dps = raw / LSB_PER_DPS;
  return true;
}

void calibrate() {
  stopAll();
  delay(300);
  float sum = 0.0f;
  int n = 0;
  for (int i = 0; i < CAL_SAMPLES; i++) {
    float g;
    if (readGz(g)) { sum += g; n++; }
    delay(5);
  }
  if (n > CAL_SAMPLES / 2) bias = sum / n;
  histN = 0;
}

// ---------------- setup / loop ----------------
void setup() {
  Bridge.begin();
  Monitor.begin();
  Bridge.provide("set_motors", set_motors);
  Bridge.provide("set_four", set_four);
  Bridge.provide("test_motor", test_motor);
  Bridge.provide("zero_yaw", zero_yaw);
  Bridge.provide("calibrate_gyro", calibrate_gyro);
  Bridge.provide("get_yaw", get_yaw);
  Bridge.provide("get_gz", get_gz);
  Bridge.provide("get_bus", get_bus);
  Bridge.provide("get_bias", get_bias);
  Bridge.provide("get_glitches", get_glitches);
  Bridge.provide("matrix_clear", matrix_clear);
  Bridge.provide("matrix_add", matrix_add);
  Bridge.provide("matrix_show", matrix_show);
  matrixBegin();
  matrix_clear();
  for (int i = 0; i < 4; i++) {
    pinMode(MOTORS[i][0], OUTPUT);
    pinMode(MOTORS[i][1], OUTPUT);
  }
  stopAll();
  delay(500);
  if (findIMU()) calReq = true;
  lastImu = micros();
}

void loop() {
  unsigned long now = millis();
  matrixTick(now);                      // LED matrix text (never blocks)
  if (anyCmd() && now - lastCmd > WATCHDOG_MS) stopAll();

  if (imu == nullptr) {                 // IMU missing: look for it every 2 s
    if (now - lastSearch > 2000) {
      lastSearch = now;
      if (findIMU()) calReq = true;
    }
    return;
  }
  if (calReq) {
    calibrate();
    calReq = false;
    lastImu = micros();
    return;
  }
  if (zeroReq) {
    yaw = 0.0f;
    zeroReq = false;
  }

  unsigned long us = micros();
  if (us - lastImu < IMU_US) return;
  float dt = (us - lastImu) * 1e-6f;
  lastImu = us;
  if (dt > 0.05f) dt = 0.05f;

  float raw;
  if (!readGz(raw)) {
    if (++failCount > 50) { imu = nullptr; bus = -1; }
    return;
  }
  failCount = 0;

  for (int i = 0; i < 4; i++) hist[i] = hist[i + 1];   // spike filter
  hist[4] = raw;
  if (histN < 5) { histN++; return; }
  float filt = median5(hist);
  if (absf(raw - filt) > GLITCH_DPS) glitches++;

  float g = filt - bias;
  bool still = !anyCmd() && (now - lastNonzero > STILL_MS);
  if (still) {
    if (absf(g) < BIAS_TRUST) bias += BIAS_ALPHA * g;   // follow the resting offset as the chip warms up
    if (absf(g) < STILL_GATE) g = 0.0f;                  // and don't let resting noise add up
  }
  gzNow = g;
  float y = yaw + g * dt;
  if (y > 180.0f) y -= 360.0f;
  if (y < -180.0f) y += 360.0f;
  yaw = y;

  if (now - lastPrint > 1000) {
    lastPrint = now;
    Monitor.print("yaw ");
    Monitor.print(yaw);
    Monitor.print("  bias ");
    Monitor.print(bias);
    Monitor.print(still ? "  (still)" : "  (moving)");
    Monitor.print("  glitches ");
    Monitor.print((int)glitches);
    Monitor.print("\n");
  }
}
