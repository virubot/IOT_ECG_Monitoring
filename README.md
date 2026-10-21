# IoT-Based Intelligent ECG Monitoring System 🫀⚡

An end-to-end, IoT-enabled intelligent cardiac monitoring and arrhythmia screening prototype. Combines an ESP32 microcontroller with an AD8232 analog front-end, edge OLED display, real-time web telemetry dashboard, beat-centered 1D-CNN deep learning screening, and Groq LLM-powered clinical summaries.

> **Disclaimer:** This project is an academic and educational prototype, **NOT** a certified medical diagnostic device. Never connect a person directly to a non-isolated mains or USB-connected circuit.

---

## 📸 System Overview & Architecture

![System Architecture](Media/system_architecture_diagram.png)

### Key Features
- **Real-Time Telemetry & Streaming:** Ingests live ECG data from the ESP32 via HTTP REST API (`/api/ecg`) with mDNS auto-discovery.
- **Hardware Interface:**
  - **Microcontroller:** ESP32-WROOM-32
  - **ECG Sensor:** AD8232 Single-Lead Heart Rate Monitor
  - **Display:** 1.3" SH1106 SPI OLED (128x64)
  - **Audio/Visual Indicators:** Green/Red status LEDs and active buzzer
  - **Power:** Li-ion battery voltage sensing with low-power alerts
  - **Zero-Config WiFi:** Provisioning via `WiFiManager` captive portal
- **Machine Learning Screening (1D-CNN):**
  - Pretrained beat-centered 1D Convolutional Neural Network trained on the MIT-BIH Arrhythmia Database.
  - Automatically identifies normal vs. abnormal cardiac beat patterns with confidence metrics.
  - Pretrained model included in `models/ecg_model.keras`.
- **AI Clinical Copilot (Groq Cloud API):**
  - Generates patient summaries, anomaly explanations, and lifestyle recommendations using fast inference (e.g. Qwen / Llama 3 models).
- **Interactive Web Dashboard:**
  - Dynamic ECG waveform plotting with pan/zoom.
  - Signal quality assessment (lead-off detection, clipping, SNR estimation).
  - Patient management, session recording, replay, and vitals history stored in SQLite.
- **3D Printable Case:** Includes OpenSCAD models (`Media/case/`) for a wearable handheld monitor.

---

## 🗂️ Project Structure

```
├── dashboard.py                           # Flask web dashboard & REST API backend
├── ecg_ml.py                              # ML inference & ECG signal preprocessing
├── train_ecg_model.py                     # 1D-CNN training pipeline (MIT-BIH dataset)
├── models/
│   ├── ecg_model.keras                    # Pretrained 1D-CNN model (Keras format)
│   └── ecg_model_metadata.json            # Model parameters, classes & train records
├── patient_monitoring_final_corrected/
│   └── patient_monitoring_final_corrected.ino  # ESP32 Arduino firmware
├── Media/                                 # Circuit diagrams, wiring, CAD & PRDs
│   ├── hardware_circuit_diagram.png
│   ├── system_architecture_diagram.png
│   ├── wiring_table.png
│   └── case/                             # OpenSCAD 3D files & renders
├── requirements.txt                       # Python dependencies
├── .env.example                           # Template for environment variables
└── .gitignore                             # Git ignore rules for safety & hygiene
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Environment Setup

Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/virubot/IOT_ECG_Monitoring_System.git
cd IOT_ECG_Monitoring_System

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Open `.env` and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=qwen/qwen3.8-27b
```

*(Get a free API key at [console.groq.com](https://console.groq.com/))*

### 3. Start the Web Dashboard

Run the Flask server:

```bash
python dashboard.py
```

The dashboard will be accessible at `http://localhost:5001`.

---

## 🔌 Hardware Setup & Pin Mapping

| Component | Pin / Signal | ESP32 GPIO | Description |
|---|---|---|---|
| **AD8232 ECG** | `OUTPUT` | `GPIO 34` | Analog ECG raw output (ADC1) |
| **AD8232 ECG** | `LO+` | `GPIO 18` | Lead-Off positive detection |
| **AD8232 ECG** | `LO-` | `GPIO 19` | Lead-Off negative detection |
| **SH1106 OLED** | `SCK` / `D0` | `GPIO 14` | SPI Clock |
| **SH1106 OLED** | `MOSI` / `D1`| `GPIO 13` | SPI MOSI Data |
| **SH1106 OLED** | `RES` / `RST` | `GPIO 16` | Display Reset |
| **SH1106 OLED** | `DC` | `GPIO 17` | Data / Command select |
| **SH1106 OLED** | `CS` | `GPIO 5` | SPI Chip Select |
| **Status LEDs** | Green LED | `GPIO 27` | Heartbeat / Normal indicator |
| **Status LEDs** | Red LED | `GPIO 25` | Alert / Anomaly indicator |
| **Audio** | Active Buzzer | `GPIO 23` | Audible alarm |
| **Button** | Pushbutton | `GPIO 26` | Silence alarm / switch mode (GND pull) |
| **Battery Sense** | Divider | `GPIO 35` | 100k / 100k divider from battery + |

Refer to [Media/hardware_circuit_diagram.png](Media/hardware_circuit_diagram.png) and [Media/wiring_table.png](Media/wiring_table.png) for detailed wiring schematics.

---

## 🧠 Machine Learning & Model Training

A trained model is already provided in `models/ecg_model.keras`. If you wish to retrain from scratch:

1. Download the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) into a directory (e.g., `mitdb/`).
2. Run the training script:
   ```bash
   python train_ecg_model.py --data-dir mitdb --epochs 25
   ```
3. The script evaluates using record-level splitting to prevent data leakage and outputs evaluation metrics into `models/`.

---

## 📄 License & Attribution

- This project is developed for educational and experimental research purposes.
- ECG dataset provided by PhysioNet MIT-BIH Arrhythmia Database.
