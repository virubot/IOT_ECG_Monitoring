/*

  IoT-Based Intelligent ECG Monitoring System — FINAL PROTOTYPE FIRMWARE

  Board: ESP32-WROOM-32

  ECG: AD8232 OUT=GPIO34, LO+=GPIO18, LO-=GPIO19

  OLED: 1.3" SH1106 SPI 128x64, SCK=14, MOSI=13, RST=16, DC=17, CS=5

  LEDs: green=GPIO27, red=GPIO25; active buzzer=GPIO23; button=GPIO26 to GND

  Battery sense: battery+ -> 100k -> GPIO35 -> 100k -> GND (common ground)

  Install: Adafruit GFX Library, Adafruit SH110X, WiFiManager by tzapu; ESP32
  board package.

  IMPORTANT: Educational prototype only, NOT a diagnostic medical device.

  Never connect a person to a non-isolated mains/USB-connected circuit.

*/

#include <WiFi.h>
#include <WiFiManager.h>

#include <HTTPClient.h>

#include <SPI.h>

#include <Adafruit_GFX.h>

#include <Adafruit_SH110X.h>

#include <math.h>
#include <ESPmDNS.h>

// -------- DASHBOARD SETTINGS --------
// The ESP32 discovers the Mac running Flask via mDNS.
// The Mac's LocalHostName should be ECG-Dashboard and Flask must listen
// on 0.0.0.0:5001. The hotspot must allow local/mDNS traffic.
constexpr char DASHBOARD_HOST[] = "ECG-Dashboard";
constexpr uint16_t DASHBOARD_PORT = 5001;
constexpr char DASHBOARD_PATH[] = "/api/ecg";

IPAddress dashboardIP;
bool dashboardIPResolved = false;
bool dashboardLookupAttempted = false;
uint32_t lastDashboardLookupMs = 0;
constexpr uint32_t DASHBOARD_LOOKUP_INTERVAL_MS = 15000;

bool resolveDashboardHost(bool forceLookup = false) {
  if (WiFi.status() != WL_CONNECTED) {
    dashboardIPResolved = false;
    return false;
  }

  if (dashboardLookupAttempted && !forceLookup &&
      millis() - lastDashboardLookupMs < DASHBOARD_LOOKUP_INTERVAL_MS) {
    return dashboardIPResolved;
  }

  dashboardLookupAttempted = true;
  lastDashboardLookupMs = millis();
  Serial.print("Looking up Mac dashboard host ");
  Serial.print(DASHBOARD_HOST);
  Serial.println(".local ...");

  // ESPmDNS queryHost expects the hostname without the .local suffix.
  IPAddress foundIP = MDNS.queryHost(DASHBOARD_HOST);

  if (foundIP == IPAddress(0, 0, 0, 0) ||
      foundIP == IPAddress(127, 0, 0, 1)) {
    dashboardIPResolved = false;
    Serial.println("Dashboard mDNS lookup failed. Check hotspot mDNS support.");
    return false;
  }

  dashboardIP = foundIP;
  dashboardIPResolved = true;
  Serial.print("Dashboard discovered at: ");
  Serial.println(dashboardIP);
  return true;
}

String dashboardURL() {
  return String("http://") + dashboardIP.toString() + ":" +
         String(DASHBOARD_PORT) + DASHBOARD_PATH;
}

// -------- PINS --------

constexpr int ECG_PIN = 34;

constexpr int LO_PLUS_PIN = 18;

constexpr int LO_MINUS_PIN = 19;

constexpr int BATTERY_PIN = 35;

constexpr int OLED_SCK = 14;

constexpr int OLED_MOSI = 13;

constexpr int OLED_RST = 16;

constexpr int OLED_DC = 17;

constexpr int OLED_CS = 5;

constexpr int BUZZER_PIN = 23;

constexpr int GREEN_LED_PIN = 27;

constexpr int RED_LED_PIN = 25;

constexpr int BUTTON_PIN = 26;

// -------- TIMING / DISPLAY --------

constexpr uint16_t SAMPLE_RATE = 250;

constexpr uint32_t SAMPLE_PERIOD_US = 1000000UL / SAMPLE_RATE;

constexpr uint8_t BATCH_SIZE = 25;

constexpr uint16_t OLED_REFRESH_MS = 100;

constexpr uint16_t MIN_RR_MS = 300;

constexpr uint16_t MAX_RR_MS = 2000;

constexpr int WAVE_X = 0, WAVE_Y = 28, WAVE_W = 128, WAVE_H = 34;

Adafruit_SH1106G display(128, 64, &SPI, OLED_DC, OLED_RST, OLED_CS);
WiFiManager wifiManager;
const char *WIFI_PORTAL_NAME = "ECG-Monitor-Setup";
const char *WIFI_PORTAL_PASSWORD = "ECGsetup123";

int ecgBatch[BATCH_SIZE];

uint8_t batchIndex = 0;

int wave[WAVE_W];

uint8_t waveHead = 0;

bool monitoring = true;

bool wifiConnected = false;

bool leadsOff = true;

bool alarmActive = false;

bool buzzerOn = false;

int latestRaw = 0;

int latestPlot = 512;

int bpm = -1;

float latestVoltage = 0.0f;

float batteryVoltage = 0.0f;

int batteryPercent = 0;

float baseline = 2048.0f;

float envelope = 20.0f;

bool detectorArmed = true;

uint32_t lastBeatMs = 0;

uint32_t lastSampleUs = 0;

uint32_t lastOledMs = 0;

uint32_t lastBatteryMs = 0;

uint32_t lastReconnectMs = 0;

uint32_t lastBuzzerToggleMs = 0;

bool previousButton = HIGH;
bool buttonLatched = false;
uint32_t buttonChangedMs = 0;

// Long press on GPIO26 (3 seconds) opens Wi-Fi setup.
uint32_t buttonPressStartMs = 0;
bool wifiPortalTriggered = false;

char jsonBuf[768];

bool readLeadsOff() {

  return digitalRead(LO_PLUS_PIN) == HIGH || digitalRead(LO_MINUS_PIN) == HIGH;
}

void resetBpmDetector() {

  bpm = -1;

  baseline = 2048.0f;

  envelope = 20.0f;

  detectorArmed = true;

  lastBeatMs = 0;
}

void updateBpm(int sample) {

  // Simple baseline removal + threshold detector. This is not clinical ECG
  // analysis.

  baseline += 0.005f * ((float)sample - baseline);

  int amplitude = abs(sample - (int)baseline);

  envelope += 0.03f * ((float)amplitude - envelope);

  int threshold = max(35, (int)(envelope * 1.8f));

  uint32_t now = millis();

  if (amplitude > threshold && detectorArmed) {

    if (lastBeatMs != 0) {

      uint32_t rr = now - lastBeatMs;

      if (rr >= MIN_RR_MS && rr <= MAX_RR_MS) {

        int measured = (int)(60000UL / rr);

        bpm = (bpm < 0) ? measured : (3 * bpm + measured) / 4;
      }
    }

    lastBeatMs = now;

    detectorArmed = false;

  } else if (amplitude < threshold / 3) {

    detectorArmed = true;
  }

  // Mark the reading stale if no beat has been detected for 3 seconds.

  if (lastBeatMs != 0 && now - lastBeatMs > 3000)
    bpm = -1;
}

int readBatteryPercent() {

  // Requires a 100k/100k divider from battery+ to GPIO35 to GND.

  // analogReadMilliVolts() is an estimate; percentage depends on battery
  // chemistry/load.

  uint32_t pinMilliVolts = analogReadMilliVolts(BATTERY_PIN);

  batteryVoltage = (pinMilliVolts * 2.0f) / 1000.0f;

  int percent =
      (int)roundf((batteryVoltage - 3.30f) * 100.0f / (4.20f - 3.30f));

  return constrain(percent, 0, 100);
}

void updateAlarm() {

  bool bpmAbnormal = (bpm > 0 && (bpm < 50 || bpm > 120));

  alarmActive = monitoring && (leadsOff || bpmAbnormal);

  digitalWrite(GREEN_LED_PIN,
               (monitoring && !leadsOff && !bpmAbnormal) ? HIGH : LOW);

  digitalWrite(RED_LED_PIN, alarmActive ? HIGH : LOW);

  uint32_t now = millis();

  if (alarmActive) {

    uint32_t interval = buzzerOn ? 120 : 400;

    if (now - lastBuzzerToggleMs >= interval) {

      buzzerOn = !buzzerOn;

      digitalWrite(BUZZER_PIN, buzzerOn ? HIGH : LOW);

      lastBuzzerToggleMs = now;
    }

  } else {

    buzzerOn = false;

    digitalWrite(BUZZER_PIN, LOW);
  }
}

void pushWave(int value) {

  wave[waveHead] = constrain(value, 0, 1023);

  waveHead = (waveHead + 1) % WAVE_W;
}

void drawWaveform() {

  display.drawRect(WAVE_X, WAVE_Y, WAVE_W, WAVE_H, SH110X_WHITE);

  int centerY = WAVE_Y + WAVE_H / 2;

  if (!monitoring || leadsOff) {

    display.drawLine(2, centerY, 125, centerY, SH110X_WHITE);

    return;
  }

  // Rolling waveform. Per-window normalization is avoided so noise is not

  // artificially stretched to fill the entire screen.

  for (int x = 1; x < WAVE_W - 2; ++x) {

    int i0 = (waveHead + x - 1) % WAVE_W;

    int i1 = (waveHead + x) % WAVE_W;

    // Map ADC plot values around the middle with a conservative fixed scale.

    int y0 = centerY - (wave[i0] - 512) / 32;

    int y1 = centerY - (wave[i1] - 512) / 32;

    y0 = constrain(y0, WAVE_Y + 2, WAVE_Y + WAVE_H - 3);

    y1 = constrain(y1, WAVE_Y + 2, WAVE_Y + WAVE_H - 3);

    display.drawLine(x, y0, x + 1, y1, SH110X_WHITE);
  }
}

void drawOLED() {

  display.clearDisplay();

  display.setTextColor(SH110X_WHITE);

  display.setTextSize(1);

  display.setCursor(0, 0);

  display.print("ECG MONITOR");

  display.setCursor(76, 0);

  display.print(batteryPercent);

  display.print("%");

  display.setCursor(120, 0);

  display.print(wifiConnected ? "W" : "X");

  display.drawLine(0, 9, 127, 9, SH110X_WHITE);

  display.setCursor(0, 13);

  display.print("BPM:");

  if (bpm > 0 && monitoring && !leadsOff)
    display.print(bpm);

  else
    display.print("--");

  display.setCursor(65, 13);

  if (!monitoring)
    display.print("STOPPED");

  else if (leadsOff)
    display.print("LEADS OFF");

  else if (alarmActive)
    display.print("CHECK BPM");

  else
    display.print("ECG OK");

  drawWaveform();

  display.display();
}

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  wifiManager.setConnectTimeout(20);
  wifiManager.setConfigPortalTimeout(180);

  Serial.println("Connecting to saved Wi-Fi, or opening setup portal...");
  bool connected =
      wifiManager.autoConnect(WIFI_PORTAL_NAME, WIFI_PORTAL_PASSWORD);
  wifiConnected = connected && (WiFi.status() == WL_CONNECTED);

  if (wifiConnected) {
    Serial.print("Connected Wi-Fi. ESP32 IP: ");
    Serial.println(WiFi.localIP());

    // Start the ESP32 mDNS responder and look up the Mac dashboard.
    if (MDNS.begin("esp32-ecg")) {
      Serial.println("ESP32 mDNS responder started: esp32-ecg.local");
    } else {
      Serial.println("ESP32 mDNS responder could not start.");
    }

    if (resolveDashboardHost(true)) {
      Serial.print("Dashboard API: ");
      Serial.println(dashboardURL());
    } else {
      Serial.println("Dashboard not found yet; will retry automatically.");
    }
  } else {
    Serial.println(
        "Wi-Fi setup timed out or connection failed. ECG can run offline.");
    Serial.println("Hold GPIO26 button for 3 seconds to open Wi-Fi setup.");
  }
}

void sendBatchToDashboard() {

  if (WiFi.status() != WL_CONNECTED) {

    wifiConnected = false;

    return;
  }

  wifiConnected = true;

  int pos = snprintf(jsonBuf, sizeof(jsonBuf), "{\"samples\":[");

  for (uint8_t i = 0; i < batchIndex && pos < (int)sizeof(jsonBuf) - 32; ++i) {

    pos += snprintf(jsonBuf + pos, sizeof(jsonBuf) - pos, "%s%d",

                    i ? "," : "", ecgBatch[i]);
  }

  pos += snprintf(jsonBuf + pos, sizeof(jsonBuf) - pos,

                  "],\"bpm\":%d,\"leadsOff\":%s,\"monitoring\":%s,"

                  "\"raw\":%d,\"voltage\":%.3f}",

                  bpm, leadsOff ? "true" : "false",

                  monitoring ? "true" : "false", latestRaw, latestVoltage);

  if (pos <= 0 || pos >= (int)sizeof(jsonBuf)) {

    Serial.println("JSON too large; batch skipped.");

    return;
  }

  // Resolve the Mac hostname automatically; no hard-coded Mac IP is needed.
  if (!dashboardIPResolved ||
      millis() - lastDashboardLookupMs >= DASHBOARD_LOOKUP_INTERVAL_MS) {
    if (!resolveDashboardHost()) {
      return;
    }
  }

  HTTPClient http;
  http.setConnectTimeout(1200);
  http.setTimeout(1500);

  String url = dashboardURL();
  if (http.begin(url)) {
    http.addHeader("Content-Type", "application/json");

    int status = http.POST((uint8_t *)jsonBuf, (size_t)pos);

    if (status < 0) {
      Serial.print("Dashboard POST error: ");
      Serial.println(http.errorToString(status));
      // Force another hostname lookup on the next attempt.
      dashboardIPResolved = false;
    } else if (status < 200 || status >= 300) {
      Serial.print("Dashboard HTTP status: ");
      Serial.println(status);
    }

    http.end();
  } else {
    Serial.println("Could not initialize HTTP connection to dashboard.");
    dashboardIPResolved = false;
  }
}

void sampleECG() {

  latestRaw = analogRead(ECG_PIN);

  latestVoltage = analogReadMilliVolts(ECG_PIN) / 1000.0f;

  leadsOff = readLeadsOff();

  if (!monitoring || leadsOff) {

    resetBpmDetector();

    latestPlot = 512;

  } else {

    latestPlot = map(latestRaw, 0, 4095, 0, 1023);

    updateBpm(latestRaw);
  }

  pushWave(latestPlot);

  ecgBatch[batchIndex++] = latestPlot;

  if (batchIndex >= BATCH_SIZE) {

    sendBatchToDashboard();

    batchIndex = 0;
  }

  updateAlarm();
}

void handleButton() {
  bool reading = digitalRead(BUTTON_PIN);

  if (reading != previousButton) {
    previousButton = reading;
    buttonChangedMs = millis();
  }

  static bool stableButtonState = HIGH;
  if ((millis() - buttonChangedMs) > 40 && reading != stableButtonState) {
    stableButtonState = reading;

    if (stableButtonState == LOW) {
      buttonPressStartMs = millis();
      wifiPortalTriggered = false;
    } else {
      if (!wifiPortalTriggered) {
        monitoring = !monitoring;
        batchIndex = 0;
        if (!monitoring)
          resetBpmDetector();
        Serial.println(monitoring ? "Monitoring STARTED"
                                  : "Monitoring STOPPED");
      }
    }
  }

  if (stableButtonState == LOW && !wifiPortalTriggered &&
      millis() - buttonPressStartMs >= 3000) {
    wifiPortalTriggered = true;
    batchIndex = 0;
    Serial.println("Opening Wi-Fi setup portal: ECG-Monitor-Setup");
    Serial.println("Hotspot password: ECGsetup123");
    Serial.println("Connect your phone to this hotspot and configure Wi-Fi.");

    bool connected =
        wifiManager.startConfigPortal(WIFI_PORTAL_NAME, WIFI_PORTAL_PASSWORD);
    wifiConnected = connected && (WiFi.status() == WL_CONNECTED);

    if (wifiConnected) {
      Serial.print("Wi-Fi configured. ESP32 IP: ");
      Serial.println(WiFi.localIP());
      if (resolveDashboardHost(true)) {
        Serial.print("Dashboard API: ");
        Serial.println(dashboardURL());
      }
    } else {
      Serial.println("Wi-Fi portal closed without a connection.");
    }
  }
}

void setup() {

  Serial.begin(115200);

  delay(300);

  pinMode(LO_PLUS_PIN, INPUT);

  pinMode(LO_MINUS_PIN, INPUT);

  pinMode(BUZZER_PIN, OUTPUT);

  pinMode(GREEN_LED_PIN, OUTPUT);

  pinMode(RED_LED_PIN, OUTPUT);

  pinMode(BUTTON_PIN, INPUT_PULLUP);

  digitalWrite(BUZZER_PIN, LOW);

  digitalWrite(GREEN_LED_PIN, LOW);

  digitalWrite(RED_LED_PIN, LOW);

  analogReadResolution(12);

  analogSetPinAttenuation(ECG_PIN, ADC_11db);

  analogSetPinAttenuation(BATTERY_PIN, ADC_11db);

  for (int i = 0; i < WAVE_W; ++i)
    wave[i] = 512;

  SPI.begin(OLED_SCK, -1, OLED_MOSI, OLED_CS);

  if (!display.begin(0, true)) {

    Serial.println("SH1106 init failed. Check SPI wiring and library.");

  } else {

    display.clearDisplay();

    display.setTextColor(SH110X_WHITE);

    display.setTextSize(1);

    display.setCursor(0, 0);

    display.println("ECG MONITOR");

    display.println("Starting...");

    display.display();
  }

  batteryPercent = readBatteryPercent();

  connectWiFi();

  lastSampleUs = micros();
}

void loop() {

  handleButton();

  if (WiFi.status() != WL_CONNECTED) {

    wifiConnected = false;

    if (millis() - lastReconnectMs >= 5000) {

      lastReconnectMs = millis();

      WiFi.reconnect();
    }

  } else {

    wifiConnected = true;
  }

  uint32_t nowUs = micros();

  if ((uint32_t)(nowUs - lastSampleUs) >= SAMPLE_PERIOD_US) {

    lastSampleUs += SAMPLE_PERIOD_US;

    if (monitoring)
      sampleECG();

    else {

      leadsOff = readLeadsOff();

      latestPlot = 512;

      pushWave(512);

      updateAlarm();
    }
  }

  if (millis() - lastBatteryMs >= 2000) {

    lastBatteryMs = millis();

    batteryPercent = readBatteryPercent();

    Serial.print("Battery voltage=");

    Serial.print(batteryVoltage, 2);

    Serial.print(" V, estimated charge=");

    Serial.print(batteryPercent);

    Serial.println("%");
  }

  if (millis() - lastOledMs >= OLED_REFRESH_MS) {

    lastOledMs = millis();

    drawOLED();
  }

  static uint32_t lastSerialMs = 0;

  if (millis() - lastSerialMs >= 500) {

    lastSerialMs = millis();

    Serial.print("ADC=");
    Serial.print(latestRaw);

    Serial.print(" BPM=");
    Serial.print(bpm);

    Serial.print(" Leads=");
    Serial.print(leadsOff ? "OFF" : "ON");

    Serial.print(" WiFi=");
    Serial.print(wifiConnected ? "ON" : "OFF");

    Serial.print(" Battery=");
    Serial.print(batteryPercent);
    Serial.println("%");
  }

  delay(0);
}
