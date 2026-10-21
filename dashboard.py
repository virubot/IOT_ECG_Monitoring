"""
IoT-Based Intelligent ECG Monitoring System
Improved Flask dashboard:
- ESP32-WROOM-32 + AD8232 + SH1106
- Real-time ECG waveform
- Patient management
- Session history
- SQLite database with foreign keys + indexes
- Full deletion lifecycle
- CSV export
- Groq AI plain-language report summarizer

Run:
    pip install -r requirements.txt
    export GROQ_API_KEY="your_key"     # macOS/Linux
    python dashboard.py

Then open:
    http://127.0.0.1:5001

ESP32 POST target:
    "http://192.168.0.110:5001/api/ecg"

Educational/prototype software. AI output is a plain-language summary of
recorded prototype data and is NOT a medical diagnosis.
"""

from flask import Flask, request, jsonify, Response, render_template_string
import sqlite3
import threading
import time
import csv
import io
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
load_dotenv(ENV_FILE)

try:
    from groq import Groq
except ImportError:
    Groq = None

try:
    from ecg_ml import predict_session
except ImportError:
    predict_session = None

app = Flask(__name__)

DB_FILE = os.environ.get("ECG_DB_FILE", str(BASE_DIR / "ecg_monitor.db"))
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_API_KEY = (os.environ.get("GROQ_API_KEY") or "").strip()

state_lock = threading.Lock()
latest = {
    "samples": [],
    "bpm": -1,
    "leadsOff": True,
    "monitoring": False,
    "raw": 0,
    "voltage": 0.0,
    "lastUpdate": None,
    "deviceOnline": False,
}
active_session_id = None
session_started = None
session_bpm_values = []
session_sample_count = 0
current_patient_id = None
recording_duration_seconds = 120
recording_locked_until_monitoring_off = False
session_sample_rate_hz = 0
session_sample_index = 0
finalize_lock = threading.Lock()


def db():
    con = sqlite3.connect(DB_FILE, timeout=20)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    con.execute("PRAGMA synchronous = NORMAL")
    con.execute("PRAGMA busy_timeout = 20000")
    return con


def _columns(con, table):
    return {row["name"] for row in con.execute(f"PRAGMA table_info({table})").fetchall()}


def init_db():
    con = db()

    # The uploaded project used an older SQLite schema. Keep its data and
    # add the fields needed by the improved dashboard instead of forcing
    # the user to delete the old database.
    con.executescript("""
    CREATE TABLE IF NOT EXISTS patients (
        patient_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        age INTEGER,
        gender TEXT,
        blood_group TEXT,
        contact TEXT,
        notes TEXT,
        created_at TEXT,
        updated_at TEXT
    );

    CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id TEXT,
        started_at TEXT,
        ended_at TEXT,
        bpm_min INTEGER,
        bpm_max INTEGER,
        bpm_avg REAL,
        sample_count INTEGER NOT NULL DEFAULT 0,
        duration_seconds INTEGER,
        sample_rate_hz REAL,
        signal_quality TEXT,
        signal_quality_detail TEXT,
        lead_off_percent REAL,
        clipped_percent REAL,
        ml_result TEXT,
        ml_confidence REAL,
        ml_windows INTEGER,
        ml_abnormal_windows INTEGER,
        model_version TEXT
    );

    CREATE TABLE IF NOT EXISTS vitals_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER,
        timestamp TEXT,
        patient_id TEXT,
        bpm INTEGER,
        leads_off INTEGER NOT NULL DEFAULT 1,
        monitoring INTEGER NOT NULL DEFAULT 0,
        raw INTEGER,
        voltage REAL
    );

    CREATE TABLE IF NOT EXISTS ecg_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        sample_index INTEGER NOT NULL,
        timestamp TEXT NOT NULL,
        value INTEGER NOT NULL,
        FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS ai_reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER,
        patient_id TEXT,
        model TEXT NOT NULL,
        report_text TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """)

    # Add fields that did not exist in the original dashboard.
    pc = _columns(con, "patients")
    if "created_at" not in pc:
        con.execute("ALTER TABLE patients ADD COLUMN created_at TEXT")
    if "updated_at" not in pc:
        con.execute("ALTER TABLE patients ADD COLUMN updated_at TEXT")

    sc = _columns(con, "sessions")
    for col, definition in [
        ("patient_id", "TEXT"),
        ("started_at", "TEXT"),
        ("ended_at", "TEXT"),
        ("bpm_min", "INTEGER"),
        ("bpm_max", "INTEGER"),
        ("bpm_avg", "REAL"),
        ("sample_count", "INTEGER NOT NULL DEFAULT 0"),
        ("duration_seconds", "INTEGER"),
        ("sample_rate_hz", "REAL"),
        ("signal_quality", "TEXT"),
        ("signal_quality_detail", "TEXT"),
        ("lead_off_percent", "REAL"),
        ("clipped_percent", "REAL"),
        ("ml_result", "TEXT"),
        ("ml_confidence", "REAL"),
        ("ml_windows", "INTEGER"),
        ("ml_abnormal_windows", "INTEGER"),
        ("model_version", "TEXT"),
    ]:
        if col not in sc:
            con.execute(f"ALTER TABLE sessions ADD COLUMN {col} {definition}")

    vc = _columns(con, "vitals_log")
    for col, definition in [
        ("session_id", "INTEGER"),
        ("timestamp", "TEXT"),
        ("patient_id", "TEXT"),
        ("bpm", "INTEGER"),
        ("leads_off", "INTEGER NOT NULL DEFAULT 1"),
        ("monitoring", "INTEGER NOT NULL DEFAULT 0"),
        ("raw", "INTEGER"),
        ("voltage", "REAL"),
    ]:
        if col not in vc:
            con.execute(f"ALTER TABLE vitals_log ADD COLUMN {col} {definition}")

    # Backfill timestamps for old patient rows.
    now = datetime.now(timezone.utc).isoformat()
    con.execute(
        "UPDATE patients SET created_at=COALESCE(created_at, ?), "
        "updated_at=COALESCE(updated_at, ?)",
        (now, now),
    )

    con.executescript("""
    CREATE INDEX IF NOT EXISTS idx_sessions_patient
        ON sessions(patient_id, started_at DESC);
    CREATE INDEX IF NOT EXISTS idx_vitals_session
        ON vitals_log(session_id, timestamp DESC);
    CREATE INDEX IF NOT EXISTS idx_vitals_patient
        ON vitals_log(patient_id, timestamp DESC);
    CREATE INDEX IF NOT EXISTS idx_ecg_samples_session
        ON ecg_samples(session_id, sample_index);
    CREATE INDEX IF NOT EXISTS idx_reports_session
        ON ai_reports(session_id, created_at DESC);
    """)
    con.commit()
    con.close()


init_db()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def safe_int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def get_current_patient():
    global current_patient_id
    if current_patient_id:
        con = db()
        row = con.execute(
            "SELECT * FROM patients WHERE patient_id=?", (current_patient_id,)
        ).fetchone()
        con.close()
        if row:
            return dict(row)
    con = db()
    row = con.execute(
        "SELECT * FROM patients ORDER BY updated_at DESC LIMIT 1"
    ).fetchone()
    con.close()
    if row:
        current_patient_id = row["patient_id"]
        return dict(row)
    return None


def get_session(session_id):
    con = db()
    row = con.execute("""
        SELECT s.*, p.name AS patient_name
        FROM sessions s
        LEFT JOIN patients p ON p.patient_id=s.patient_id
        WHERE s.id=?
    """, (session_id,)).fetchone()
    con.close()
    return dict(row) if row else None


def analyze_signal_quality(con, session_id, vital_rows, sample_count):
    """Estimate recording quality from stored prototype data.

    This is a technical signal-quality check, not a clinical ECG interpretation.
    It separates electrode contact from waveform-quality indicators so that the
    dashboard does not label every connected sensor signal as "Good".
    """
    rows = con.execute(
        "SELECT value FROM ecg_samples WHERE session_id=? ORDER BY sample_index",
        (session_id,),
    ).fetchall()
    values = [int(r["value"]) for r in rows]
    n = len(values)
    if n == 0:
        return {"quality": "No signal", "detail": "No ECG samples stored.", "lead_off_percent": 100.0 if vital_rows else 0.0, "clipped_percent": 0.0}

    lead_off = con.execute(
        "SELECT COALESCE(SUM(leads_off),0) AS off, COUNT(*) AS total FROM vitals_log WHERE session_id=?",
        (session_id,),
    ).fetchone()
    total_vitals = int(lead_off["total"] or 0)
    lead_off_pct = (float(lead_off["off"] or 0) / total_vitals * 100.0) if total_vitals else 0.0

    clipped = sum(1 for x in values if x <= 20 or x >= 4075)
    clipped_pct = clipped / n * 100.0
    lo, hi = min(values), max(values)
    span = hi - lo

    # Consecutive-jump ratio is useful for spotting severe spikes/noise without
    # pretending that it is a medical ECG-quality metric.
    if n > 1:
        jumps = sum(1 for a, b in zip(values, values[1:]) if abs(b - a) > max(120, span * 0.20))
        jump_pct = jumps / (n - 1) * 100.0
    else:
        jump_pct = 0.0

    if lead_off_pct >= 10 or clipped_pct >= 10 or span < 25:
        quality = "Poor"
    elif lead_off_pct >= 2 or clipped_pct >= 3 or span < 60 or jump_pct >= 8:
        quality = "Fair"
    else:
        quality = "Good"

    detail = (
        f"Technical quality: {quality}. Electrode lead-off {lead_off_pct:.1f}%, "
        f"ADC clipping {clipped_pct:.1f}%, signal span {span} ADC counts."
    )
    return {"quality": quality, "detail": detail, "lead_off_percent": lead_off_pct, "clipped_percent": clipped_pct}


def close_active_session_if_needed(now=None, reason="manual"):
    global active_session_id, session_started, session_bpm_values, session_sample_count
    global recording_locked_until_monitoring_off, session_sample_rate_hz, session_sample_index
    with finalize_lock:
        if active_session_id is None:
            return None
        session_id = active_session_id
        now = now or utc_now()
        con = db()
        try:
            if session_bpm_values:
                bmin = min(session_bpm_values)
                bmax = max(session_bpm_values)
                bavg = sum(session_bpm_values) / len(session_bpm_values)
            else:
                bmin = bmax = bavg = None

            started_dt = None
            try:
                started_dt = datetime.fromisoformat(session_started) if session_started else None
            except (TypeError, ValueError):
                pass
            duration = max(0, int((datetime.now(timezone.utc) - started_dt).total_seconds())) if started_dt else None
            if not session_sample_rate_hz and started_dt and session_sample_count > 1:
                elapsed_exact = max((datetime.now(timezone.utc) - started_dt).total_seconds(), 1.0)
                session_sample_rate_hz = session_sample_count / elapsed_exact

            quality_info = analyze_signal_quality(con, session_id, 0, session_sample_count)
            quality = quality_info["quality"]
            quality_detail = quality_info["detail"]
            lead_off_percent = quality_info["lead_off_percent"]
            clipped_percent = quality_info["clipped_percent"]
            ml_result = None
            ml_confidence = None
            model_version = None
            ml_windows = 0
            abnormal_windows = 0

            if session_sample_count > 0 and predict_session is not None:
                try:
                    sample_rows = con.execute(
                        "SELECT value FROM ecg_samples WHERE session_id=? ORDER BY sample_index",
                        (session_id,)
                    ).fetchall()
                    ml = predict_session([r["value"] for r in sample_rows], session_sample_rate_hz)
                    ml_result = ml.get("result")
                    ml_confidence = ml.get("confidence")
                    ml_windows = ml.get("windows", 0)
                    abnormal_windows = ml.get("abnormal_windows", 0)
                    if ml_result and not any(x in ml_result.lower() for x in ("not installed", "unavailable", "failed")):
                        model_version = "ecg_model.keras"
                except Exception as exc:
                    ml_result = "ML inference failed"
                    ml_confidence = None
                    model_version = None

            con.execute("""
                UPDATE sessions
                SET ended_at=?, bpm_min=?, bpm_max=?, bpm_avg=?, sample_count=?,
                    duration_seconds=?, sample_rate_hz=?, signal_quality=?, signal_quality_detail=?,
                    lead_off_percent=?, clipped_percent=?, ml_result=?, ml_confidence=?,
                    ml_windows=?, ml_abnormal_windows=?, model_version=?
                WHERE id=?
            """, (now, bmin, bmax, bavg, session_sample_count, duration,
                   session_sample_rate_hz or None, quality, quality_detail, lead_off_percent, clipped_percent,
                   ml_result, ml_confidence, ml_windows, abnormal_windows, model_version, session_id))
            con.commit()
            result = {
                "sessionId": session_id, "durationSeconds": duration,
                "sampleCount": session_sample_count, "reason": reason,
                "mlResult": ml_result, "mlConfidence": ml_confidence,
                "mlWindows": ml_windows, "abnormalWindows": abnormal_windows,
            }
        finally:
            con.close()

        active_session_id = None
        session_started = None
        session_bpm_values = []
        session_sample_count = 0
        session_sample_rate_hz = 0
        session_sample_index = 0
        recording_locked_until_monitoring_off = True
        return result


def recording_watchdog():
    while True:
        try:
            if active_session_id is not None and session_started:
                elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(session_started)).total_seconds()
                if elapsed >= recording_duration_seconds:
                    close_active_session_if_needed(reason="duration_elapsed")
        except Exception as exc:
            print("[recording watchdog]", exc)
        time.sleep(0.5)


HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CardioSense — Intelligent ECG Monitor</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
:root{
 --bg:#eef4f8;
 --bg2:#f7fbfd;
 --panel:rgba(255,255,255,.88);
 --panel-solid:#fff;
 --ink:#102033;
 --muted:#6b7d90;
 --primary:#0b8f87;
 --primary-dark:#08746e;
 --primary-soft:#dff7f4;
 --blue:#3b82f6;
 --blue-soft:#e8f1ff;
 --purple:#7657e8;
 --purple-soft:#eeeaff;
 --green:#18a66b;
 --green-soft:#e4f8ef;
 --red:#e54b4b;
 --red-soft:#fff0f0;
 --amber:#e9a23b;
 --amber-soft:#fff6e7;
 --cyan:#11a9c2;
 --line:#dce7ee;
 --dark:#071923;
 --dark2:#0b2631;
 --shadow:0 12px 38px rgba(20,55,72,.08);
 --shadow-lg:0 22px 60px rgba(20,55,72,.12);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
 margin:0;
 font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
 background:
   radial-gradient(circle at 80% 0%,rgba(17,169,194,.10),transparent 27rem),
   radial-gradient(circle at 25% 15%,rgba(11,143,135,.07),transparent 25rem),
   linear-gradient(145deg,var(--bg),var(--bg2));
 color:var(--ink);
 min-height:100vh;
}
body:before{
 content:"";
 position:fixed;inset:0;pointer-events:none;opacity:.22;
 background-image:linear-gradient(rgba(16,32,51,.025) 1px,transparent 1px),
                  linear-gradient(90deg,rgba(16,32,51,.025) 1px,transparent 1px);
 background-size:34px 34px;
}
.app{display:flex;min-height:100vh;position:relative}
.sidebar{
 width:258px;
 background:
   radial-gradient(circle at 15% 5%,rgba(42,207,191,.18),transparent 15rem),
   linear-gradient(180deg,#071923,#0b202b 58%,#09202a);
 color:#dcecf1;
 padding:20px 14px;
 position:sticky;top:0;height:100vh;
 border-right:1px solid rgba(255,255,255,.07);
 box-shadow:12px 0 40px rgba(4,25,35,.12);
 z-index:5;
}
.logo{
 display:flex;align-items:center;gap:9px;
 font-size:19px;font-weight:950;color:#fff;
 padding:10px 12px 22px;border-bottom:1px solid rgba(255,255,255,.09);
 letter-spacing:-.3px
}
.logo-heart{
 width:30px;height:30px;border-radius:10px;
 display:grid;place-items:center;
 background:linear-gradient(135deg,#16b8ad,#4e91ff);
 box-shadow:0 8px 20px rgba(22,184,173,.25);
}
.logo span{color:#42d5c9}
.nav{margin-top:18px}
.nav-label{
 color:#718b98;text-transform:uppercase;letter-spacing:1.1px;
 font-size:10px;font-weight:900;padding:0 12px 8px
}
.nav button{
 width:100%;border:1px solid transparent;background:transparent;
 color:#9fb5bf;text-align:left;padding:12px 13px;border-radius:13px;
 margin:3px 0;font-weight:800;cursor:pointer;display:flex;align-items:center;
 gap:10px;transition:.18s ease;
}
.nav button:hover{background:rgba(255,255,255,.06);color:#fff;transform:translateX(2px)}
.nav button.active{
 background:linear-gradient(100deg,#0e9d94,#197fc7);
 color:#fff;
 box-shadow:0 9px 25px rgba(15,157,148,.25);
}
.side-note{
 position:absolute;bottom:20px;left:18px;right:18px;
 font-size:10.5px;color:#6f8995;line-height:1.55;
 border-top:1px solid rgba(255,255,255,.07);padding-top:14px
}
.main{flex:1;padding:26px;overflow:auto;min-width:0}
.topbar{
 display:flex;justify-content:space-between;align-items:center;gap:16px;
 margin-bottom:22px;position:relative
}
.topbar:after{
 content:"";position:absolute;left:0;right:0;bottom:-12px;height:1px;
 background:linear-gradient(90deg,transparent,var(--line),transparent)
}
.eyebrow{
 color:var(--primary);font-size:11px;font-weight:950;text-transform:uppercase;
 letter-spacing:1.2px;margin-bottom:5px
}
h1{margin:0;font-size:29px;letter-spacing:-.9px}
h2{margin:0 0 5px;font-size:19px;letter-spacing:-.3px}
.sub{color:var(--muted);font-size:13px;margin-top:5px}
.connection{
 display:flex;align-items:center;gap:9px;background:rgba(255,255,255,.82);
 padding:10px 14px;border:1px solid var(--line);border-radius:999px;
 font-weight:850;font-size:12px;box-shadow:0 5px 18px rgba(20,55,72,.06)
}
.dot{width:9px;height:9px;border-radius:50%;background:#e54b4b}
.dot.on{background:#20b779;box-shadow:0 0 0 5px #ddf7eb}
.page{display:none}.page.active{display:block;animation:fadeIn .2s ease}
@keyframes fadeIn{from{opacity:.35;transform:translateY(4px)}to{opacity:1;transform:none}}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.card{
 background:var(--panel);backdrop-filter:blur(16px);
 border:1px solid rgba(220,231,238,.9);border-radius:20px;padding:18px;
 box-shadow:var(--shadow)
}
.metric{
 position:relative;overflow:hidden;min-height:136px;
 transition:.18s ease
}
.metric:hover{transform:translateY(-2px);box-shadow:var(--shadow-lg)}
.metric:before{
 content:"";position:absolute;left:0;top:0;bottom:0;width:4px;
 background:linear-gradient(180deg,var(--primary),#48cfc5)
}
.metric:after{
 content:"";position:absolute;right:-28px;top:-34px;width:105px;height:105px;
 border-radius:50%;background:var(--primary-soft);opacity:.7
}
.metric .label{font-size:10px;text-transform:uppercase;font-weight:950;color:var(--muted);letter-spacing:1px}
.metric .value{font-size:31px;font-weight:950;margin-top:10px;letter-spacing:-1.2px;position:relative;z-index:1}
.metric .mini{font-size:11px;color:var(--muted);margin-top:5px;position:relative;z-index:1}
.ecg-card{margin-top:15px;padding:15px}
.ecg-head{display:flex;justify-content:space-between;align-items:center;padding:3px 5px 13px}
.ecg-title{display:flex;align-items:center;gap:10px}
.ecg-icon{
 width:34px;height:34px;border-radius:11px;background:#e5f8f6;color:var(--primary);
 display:grid;place-items:center;font-weight:950
}
.badge{
 padding:6px 10px;border-radius:999px;font-size:10px;font-weight:950;
 letter-spacing:.5px;background:var(--blue-soft);color:#245ec2;border:1px solid #d6e5ff
}
.wave-wrap{
 background:
   radial-gradient(circle at 75% 30%,rgba(17,169,194,.08),transparent 20rem),
   #06131d;
 border-radius:16px;padding:9px;height:380px;
 box-shadow:inset 0 0 0 1px rgba(255,255,255,.04),0 10px 28px rgba(2,15,25,.16)
}
#ecgCanvas{width:100%;height:100%}
.two{display:grid;grid-template-columns:1.2fr .8fr;gap:14px;margin-top:14px}
.alert{
 padding:14px 16px;border-radius:15px;font-weight:750;border:1px solid transparent;
 display:flex;align-items:flex-start;gap:10px;line-height:1.45
}
.good{background:var(--green-soft);color:#17784e;border-color:#c7efdd}
.warn{background:var(--amber-soft);color:#95651e;border-color:#f5dfb5}
.bad{background:var(--red-soft);color:#a83a3a;border-color:#f5c9c9}
.info{background:#edf6ff;color:#255b99;border-color:#cfe5fa}
.patient-chip{display:flex;align-items:center;gap:13px}
.avatar{
 width:46px;height:46px;border-radius:14px;
 background:linear-gradient(135deg,#0b9d93,#5b74e8);color:#fff;
 display:grid;place-items:center;font-weight:950;box-shadow:0 8px 20px rgba(24,130,150,.2)
}
.btn{
 border:1px solid transparent;border-radius:11px;padding:10px 14px;
 font-weight:850;cursor:pointer;transition:.16s ease;font-size:12px
}
.btn:hover{transform:translateY(-1px);box-shadow:0 7px 16px rgba(20,55,72,.10)}
.btn:active{transform:translateY(0)}
.primary{background:linear-gradient(100deg,#0b9188,#197fc7);color:#fff}
.secondary{background:#edf8f7;color:#08746e;border-color:#cfeae7}
.danger{background:#fff0f0;color:#a83a3a;border-color:#f3cece}
.neutral{background:#f2f6f8;color:#435667;border-color:#dfe8ed}
.btn:disabled{opacity:.5;cursor:not-allowed;transform:none;box-shadow:none}
.actions{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.form{display:grid;grid-template-columns:repeat(2,1fr);gap:13px}
.field label{display:block;font-size:11px;font-weight:850;color:#506477;margin:0 0 6px}
input,textarea,select{
 width:100%;padding:11px 12px;border:1px solid #d2e0e7;border-radius:11px;
 font:inherit;background:rgba(255,255,255,.85);outline:none;color:var(--ink)
}
input::placeholder,textarea::placeholder{color:#9aaab6}
input:focus,textarea:focus,select:focus{
 border-color:#49bdb5;box-shadow:0 0 0 3px rgba(73,189,181,.13)
}
textarea{min-height:100px;resize:vertical}.full{grid-column:1/-1}
.toolbar{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:14px;flex-wrap:wrap}
.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:14px;background:#fff}
table{width:100%;border-collapse:collapse;background:rgba(255,255,255,.9);min-width:700px}
th,td{padding:11px 12px;border-bottom:1px solid #edf2f5;text-align:left;font-size:12px;white-space:nowrap}
th{background:#f5f9fb;color:#587082;font-size:10px;text-transform:uppercase;letter-spacing:.7px}
tr:hover td{background:#fbfdfe}
tr:last-child td{border-bottom:0}
.empty{padding:35px;text-align:center;color:var(--muted)}
.report{
 white-space:pre-wrap;line-height:1.72;background:#f8fbfc;
 border:1px solid var(--line);border-radius:15px;padding:18px;color:#263c4b
}
.report-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:14px}
.ai-pill{
 background:var(--purple-soft);color:#6545c7;padding:6px 10px;border-radius:999px;
 font-size:10px;font-weight:950;letter-spacing:.5px;border:1px solid #dfd7ff
}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:14px 0}
.kpi{background:#fff;border:1px solid var(--line);border-radius:13px;padding:12px}
.kpi b{font-size:20px;display:block;color:#172d3d}
.small{font-size:11px;color:var(--muted)}
.chatbot-card{
 position:fixed;
 right:28px;
 bottom:88px;
 width:min(420px,calc(100vw - 32px));
 height:min(650px,calc(100vh - 125px));
 margin:0 !important;
 z-index:50;
 overflow:hidden;
 display:none;
 flex-direction:column;
 background:
   linear-gradient(135deg,rgba(255,255,255,.98),rgba(245,252,252,.98));
 border:1px solid #cfe7e5;
 box-shadow:0 28px 80px rgba(7,35,46,.24);
 animation:assistantIn .22s ease;
 border-radius:16px;
}
.chatbot-card.open{display:flex}
@keyframes assistantIn{
 from{opacity:0;transform:translateY(14px) scale(.97)}
 to{opacity:1;transform:translateY(0) scale(1)}
}
.assistant-fab{
 position:fixed;
 right:28px;
 bottom:24px;
 width:58px;
 height:58px;
 border:0;
 border-radius:50%;
 z-index:55;
 cursor:pointer;
 display:grid;
 place-items:center;
 color:#fff;
 font-size:24px;
 background:linear-gradient(135deg,#0b9188,#197fc7);
 box-shadow:0 13px 32px rgba(11,145,136,.32);
 transition:.18s ease;
}
.assistant-fab:hover{transform:translateY(-3px) scale(1.04);box-shadow:0 17px 38px rgba(11,145,136,.40)}
.assistant-fab.open{background:linear-gradient(135deg,#102a36,#173f4d)}
.assistant-fab .fab-icon{line-height:1}
.assistant-fab .fab-label{
 position:absolute;
 right:68px;
 white-space:nowrap;
 background:#09202a;
 color:#fff;
 padding:7px 10px;
 border-radius:9px;
 font-size:10px;
 font-weight:850;
 opacity:0;
 pointer-events:none;
 transform:translateX(5px);
 transition:.16s ease;
}
.assistant-fab:hover .fab-label{opacity:1;transform:none}
.chatbot-header{
 display:flex;
 align-items:center;
 gap:11px;
 padding:16px 16px 13px;
 background:linear-gradient(135deg,#09242e,#0d3942);
 color:#fff;
 flex:0 0 auto;
}
.chatbot-avatar{
 width:40px;height:40px;border-radius:13px;
 display:grid;place-items:center;
 background:linear-gradient(135deg,#17b9aa,#4d8cf4);
 font-size:20px;
 box-shadow:0 8px 20px rgba(23,185,170,.22)
}
.chatbot-header h3{margin:0;font-size:15px}
.chatbot-header .status{font-size:10px;color:#a9d7d4;margin-top:2px}
.chatbot-close{
 margin-left:auto;border:0;background:rgba(255,255,255,.09);
 color:#fff;width:32px;height:32px;border-radius:10px;cursor:pointer;font-size:18px
}
.chatbot-close:hover{background:rgba(255,255,255,.16)}
.chatbot-tabs{
 display:flex;gap:6px;padding:10px 12px;
 border-bottom:1px solid var(--line);background:#fff;overflow:auto;flex:0 0 auto
}
.chatbot-tab{
 border:0;background:#f1f5f7;color:#687b8a;padding:7px 11px;
 border-radius:999px;font-size:10px;font-weight:850;white-space:nowrap;cursor:pointer
}
.chatbot-tab.active{background:#dff7f4;color:#08746e}
.chatbot-body{display:flex;flex-direction:column;min-height:0;flex:1;padding:0}

.chatbot-card .report-head{padding-bottom:3px}
.chat-messages{
 height:245px;overflow:auto;background:
 radial-gradient(circle at 80% 0%,rgba(11,143,135,.08),transparent 15rem),
 #f6fafb;border:1px solid var(--line);border-radius:15px;padding:12px;
 display:flex;flex-direction:column;gap:9px
}
.chat-msg{
 max-width:84%;padding:10px 12px;border-radius:14px;font-size:12px;line-height:1.55;
 box-shadow:0 3px 10px rgba(20,55,72,.04)
}
.chat-msg.bot{background:#fff;border:1px solid var(--line);align-self:flex-start}
.chat-msg.user{background:linear-gradient(100deg,#0b9188,#197fc7);color:#fff;align-self:flex-end}
.chat-location-row{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
.chat-input-row{display:flex;gap:8px}
.chat-input-row input{flex:1}
.chat-link{display:inline-block;margin-top:7px;text-decoration:none;font-weight:850;color:#08746e}
.toast{
 position:fixed;right:22px;bottom:22px;background:#09202a;color:#fff;padding:12px 16px;
 border-radius:13px;display:none;z-index:20;box-shadow:0 15px 35px rgba(3,20,28,.25);
 font-size:12px;font-weight:750
}
@media(max-width:1050px){
 .grid4{grid-template-columns:1fr 1fr}.two{grid-template-columns:1fr}
}
@media(max-width:760px){
 .app{display:block}.sidebar{width:100%;height:auto;position:relative}
 .side-note{display:none}.main{padding:14px}.topbar{align-items:flex-start}
 .form{grid-template-columns:1fr}.full{grid-column:auto}
 .grid4{grid-template-columns:1fr 1fr}.wave-wrap{height:300px}
}
@media(max-width:500px){
 .grid4{grid-template-columns:1fr}.kpis{grid-template-columns:1fr}
 .connection{font-size:11px}.main{padding:11px}
 h1{font-size:24px}
 .assistant-fab{right:18px;bottom:18px;width:56px;height:56px}
 .assistant-fab .fab-label{display:none}
 .chatbot-card{right:12px;bottom:84px;width:calc(100vw - 24px);height:min(620px,calc(100vh - 105px))}
 .chat-location-row .btn{padding:8px 9px;font-size:10px}
}

/* Saved ECG history viewer modal */
.history-overlay{
 position:fixed;inset:0;z-index:80;padding:24px;
 background:rgba(3,18,28,.78);backdrop-filter:blur(10px);
 -webkit-backdrop-filter:blur(10px);
 overflow-y:auto;display:none;
}
.history-dialog{
 width:min(980px,100%);max-height:calc(100vh - 48px);
 margin:auto;background:#f7fbfd;border:1px solid rgba(255,255,255,.7);
 border-radius:22px;box-shadow:0 30px 80px rgba(2,16,26,.4);
 overflow:hidden;display:flex;flex-direction:column;
 animation:modalPopIn .22s cubic-bezier(0.16, 1, 0.3, 1);
}
@keyframes modalPopIn{
 from{opacity:0;transform:scale(0.97) translateY(6px)}
 to{opacity:1;transform:scale(1) translateY(0)}
}
.history-header{
 flex:0 0 auto;display:flex;align-items:flex-start;justify-content:space-between;gap:16px;
 padding:18px 24px 16px;border-bottom:1px solid var(--line);
 background:#ffffff;
}
.history-heading{min-width:0;flex:1}
.history-title-row{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:4px}
.history-title-row h2{font-size:20px;font-weight:950;margin:0;color:#102033;letter-spacing:-.4px}
.history-patient-pill{
 background:var(--primary-soft);color:var(--primary-dark);
 border:1px solid #c7efdd;padding:3px 10px;border-radius:999px;
 font-size:11px;font-weight:850;letter-spacing:.3px;
}
.history-meta{
 font-size:12px;color:var(--muted);margin-top:4px;
 display:flex;align-items:center;gap:8px;flex-wrap:wrap;
 line-height:1.4;
}
.history-meta-dot{display:inline-block;width:3px;height:3px;border-radius:50%;background:#a1b4c4}
.history-close{
 width:36px;height:36px;border:1px solid var(--line);background:#f8fafc;color:#5a6e80;
 border-radius:10px;font-size:20px;line-height:1;cursor:pointer;flex:0 0 auto;
 display:grid;place-items:center;transition:.15s ease;
}
.history-close:hover{background:#edf2f7;color:#102033;transform:scale(1.05)}
.history-content{
 padding:18px 24px 22px;overflow-y:auto;display:flex;flex-direction:column;gap:14px;
}
.history-wave-card{
 background:#fff;border:1px solid var(--line);border-radius:16px;
 padding:12px;box-shadow:0 6px 20px rgba(20,55,72,.05);
}
.history-wave-head{
 display:flex;align-items:center;justify-content:space-between;gap:12px;
 padding:2px 4px 10px;
}
.history-wave-head-left{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
.history-wave-head b{font-size:13px;font-weight:950;color:#193142;letter-spacing:.4px}
.history-wave-sub{font-size:11px;color:var(--muted)}
.history-live-dot{
 display:inline-flex!important;align-items:center;gap:6px;
 background:var(--green-soft);color:#17784e!important;
 border:1px solid #c7efdd;border-radius:999px;padding:4px 9px;
 font-size:9.5px!important;font-weight:950;letter-spacing:.5px;white-space:nowrap;
}
.history-live-dot i{width:6px;height:6px;border-radius:50%;background:#18a66b;display:block}
.history-wave-wrap{
 position:relative;width:100%;height:250px;border-radius:12px;overflow:hidden;
 background:#051420;border:1px solid #0f2c3d;
 box-shadow:inset 0 2px 8px rgba(0,0,0,.4);
}
#historyCanvas{width:100%;height:100%;display:block}
.history-kpis{
 display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;
}
.history-kpi{
 background:#fff;border:1px solid var(--line);border-radius:14px;
 padding:12px 16px;min-width:0;box-shadow:0 4px 14px rgba(20,55,72,.04);
}
.history-kpi span{
 display:block;font-size:9.5px;text-transform:uppercase;letter-spacing:.8px;
 color:var(--muted);font-weight:900;margin-bottom:4px;
}
.history-kpi strong{
 display:block;font-size:20px;font-weight:950;color:#122a3b;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis;line-height:1.2;
}
.history-kpi small{display:block;font-size:11px;color:var(--muted);margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.history-ml-card{
 background:linear-gradient(135deg,#ffffff 0%,#f4f9fd 100%);
 border:1px solid #d4e4ed;border-radius:16px;padding:14px 18px;
 box-shadow:0 6px 20px rgba(20,55,72,.04);
}
.history-ml-head{
 display:flex;align-items:center;justify-content:space-between;gap:12px;
 margin-bottom:12px;
}
.history-ml-title-wrap{display:flex;align-items:center;gap:10px}
.history-ml-badge-title{
 font-size:10px;font-weight:950;letter-spacing:1px;color:var(--primary);
 text-transform:uppercase;background:var(--primary-soft);
 border:1px solid #bcece4;padding:3px 8px;border-radius:6px;
}
.history-ml-head b{font-size:14px;font-weight:900;color:#193142}
.history-status{
 padding:5px 11px;border-radius:999px;font-size:10px;font-weight:950;
 letter-spacing:.4px;white-space:nowrap;border:1px solid var(--line);
 background:#f5f8fa;color:#607485;display:inline-flex;align-items:center;gap:5px;
}
.history-status.good{background:var(--green-soft);border-color:#b9ebd3;color:#127c4f}
.history-status.warn{background:var(--amber-soft);border-color:#f8dfb6;color:#9b6517}
.history-status.bad{background:var(--red-soft);border-color:#f9cccc;color:#a83a3a}
.history-ml-grid{
 display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;
 margin-bottom:10px;
}
.history-ml-grid>div{
 background:#ffffff;border:1px solid #e1ecf2;border-radius:11px;
 padding:10px 12px;min-width:0;
}
.history-ml-grid span{
 display:block;font-size:9px;color:var(--muted);text-transform:uppercase;
 letter-spacing:.7px;font-weight:900;margin-bottom:4px;
}
.history-ml-grid strong{
 display:block;font-size:13px;font-weight:900;color:#172e3f;
 overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
}
.history-ml-sub{
 font-size:11px;color:var(--muted);line-height:1.45;
 border-top:1px dashed #dce7ee;padding-top:9px;margin-top:2px;
}
.history-actions-row{
 display:flex;align-items:center;justify-content:flex-end;gap:12px;
 margin-top:2px;
}
.history-actions-row .btn{
 padding:11px 20px;font-size:12px;font-weight:900;letter-spacing:.4px;
 display:inline-flex;align-items:center;gap:7px;
}
@media(max-width:760px){
 .history-overlay{padding:10px}
 .history-dialog{max-height:calc(100vh - 20px);border-radius:18px}
 .history-header{padding:14px 16px}
 .history-content{padding:14px 16px 18px}
 .history-kpis{grid-template-columns:1fr}
 .history-ml-grid{grid-template-columns:1fr 1fr}
 .history-wave-wrap{height:210px}
 .history-actions-row{flex-direction:column;align-items:stretch}
}
/* Live ECG Canvas Container & Overlays */
.wave-wrap{
  position:relative;border-radius:16px;padding:0;height:380px;overflow:hidden;
  background:#040d14;
  box-shadow:inset 0 0 0 1px rgba(255,255,255,.05), 0 14px 34px rgba(2,15,25,.18);
}

.wave-overlay-top{
  position:absolute;top:10px;left:14px;right:14px;display:flex;justify-content:space-between;align-items:center;
  pointer-events:none;z-index:3;
}
.wave-cal-mark{
  font-family:monospace;font-size:11px;font-weight:900;letter-spacing:.8px;
  padding:4px 8px;border-radius:6px;background:rgba(4,13,20,.6);backdrop-filter:blur(6px);color:#42d5c9;
}
.live-heart-badge{
  display:inline-flex;align-items:center;gap:7px;padding:5px 11px;border-radius:999px;
  background:rgba(4,13,20,.65);backdrop-filter:blur(8px);color:#fff;font-size:12px;font-weight:900;border:1px solid rgba(255,255,255,.1);
}
.live-heart-icon{color:#f43f5e;font-size:14px;display:inline-block;animation:heartbeat 1.1s infinite cubic-bezier(.21, .61, .35, 1)}
@keyframes heartbeat{
  0%{transform:scale(1)}
  14%{transform:scale(1.35)}
  28%{transform:scale(1)}
  42%{transform:scale(1.22)}
  70%{transform:scale(1)}
}
.wave-overlay-warn{
  position:absolute;inset:0;display:none;place-items:center;background:rgba(180,25,25,.3);backdrop-filter:blur(3px);z-index:4;
}
.wave-overlay-warn.show{display:grid}
.wave-warn-pill{
  background:#dc2626;color:#fff;padding:12px 22px;border-radius:12px;font-size:13px;font-weight:950;
  letter-spacing:.5px;box-shadow:0 8px 30px rgba(220,38,38,.5);animation:alertBlink 1.4s infinite;
}
@keyframes alertBlink{0%,100%{opacity:1}50%{opacity:.75}}

.wave-overlay-bottom{
  position:absolute;bottom:8px;left:14px;right:14px;display:flex;justify-content:space-between;align-items:center;
  font-family:monospace;font-size:11px;color:rgba(255,255,255,.75);pointer-events:none;z-index:3;
}
.wave-wrap.grid-medical .wave-overlay-bottom{color:#64748b}
.wave-telemetry-tag{
  background:rgba(4,13,20,.6);backdrop-filter:blur(6px);padding:3px 8px;border-radius:6px;
}
.wave-wrap.grid-medical .wave-telemetry-tag{background:rgba(255,255,255,.8);color:#475569;border:1px solid #fed7aa}

/* Live Heart Rate Trend Mini-Chart */
.bpm-trend-card{
  margin-top:12px;background:#fff;border:1px solid var(--line);border-radius:16px;padding:12px 16px;
}
.bpm-trend-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}
.bpm-trend-title{display:flex;align-items:center;gap:8px;font-size:12px;font-weight:900;color:var(--ink)}
.bpm-trend-pills{display:flex;gap:6px}
.bpm-trend-pill{
  font-size:10px;font-weight:900;padding:3px 8px;border-radius:6px;background:#f1f5f8;color:#506477;
}
.bpm-trend-wrap{position:relative;width:100%;height:85px}
#bpmTrendCanvas{width:100%;height:100%;display:block}

/* Clinical AI Report Card & Status Banners */
.report-result-card{
  margin-top:16px;background:#fff;border:1px solid var(--line);border-radius:20px;
  overflow:hidden;box-shadow:0 10px 30px rgba(20,55,72,.06);
}
.report-status-banner{
  padding:16px 20px;display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;border-bottom:1px solid transparent;
}
.report-status-banner.banner-good{background:linear-gradient(135deg,#ecfdf5,#d1fae5);color:#065f46;border-color:#a7f3d0}
.report-status-banner.banner-warn{background:linear-gradient(135deg,#fffbeb,#fef3c7);color:#92400e;border-color:#fde68a}
.report-status-banner.banner-bad{background:linear-gradient(135deg,#fef2f2,#fee2e2);color:#991b1b;border-color:#fecaca}
.report-status-banner.banner-info{background:linear-gradient(135deg,#eff6ff,#dbeafe);color:#1e40af;border-color:#bfdbfe}
.report-status-left{display:flex;align-items:center;gap:12px}
.report-status-icon{
  width:42px;height:42px;border-radius:12px;display:grid;place-items:center;font-size:22px;background:#fff;
  box-shadow:0 4px 12px rgba(0,0,0,.06);flex:0 0 auto;
}
.report-status-title{font-size:16px;font-weight:950;letter-spacing:-.3px;margin:0}
.report-status-sub{font-size:12px;opacity:.88;margin-top:2px}

.report-scorecard-grid{
  display:grid;grid-template-columns:repeat(4,1fr);gap:10px;padding:16px 20px 12px;background:#fbfdfe;border-bottom:1px solid #edf2f5;
}
.report-scorecard-item{
  background:#fff;border:1px solid #e3edf2;border-radius:12px;padding:10px 12px;box-shadow:0 2px 6px rgba(0,0,0,.02);
}
.report-scorecard-item span{
  display:block;font-size:9.5px;font-weight:900;text-transform:uppercase;color:var(--muted);letter-spacing:.7px;margin-bottom:3px;
}
.report-scorecard-item strong{
  display:block;font-size:15px;font-weight:950;color:#102033;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.report-scorecard-item small{
  display:block;font-size:10.5px;color:var(--muted);margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}

.report-actions-strip{
  display:flex;align-items:center;justify-content:space-between;padding:12px 20px;border-bottom:1px solid #edf2f5;flex-wrap:wrap;gap:8px;
}
.report-actions-left, .report-actions-right{display:flex;align-items:center;gap:8px}
.report-speech-wave{
  display:none;align-items:center;gap:2px;height:14px;padding:0 4px;
}
.report-speech-wave.active{display:inline-flex}
.report-speech-wave i{width:3px;height:100%;background:#0b8f87;border-radius:2px;animation:soundWave .8s infinite ease-in-out alternate}
.report-speech-wave i:nth-child(2){animation-delay:.2s}
.report-speech-wave i:nth-child(3){animation-delay:.4s}
@keyframes soundWave{0%{height:25%}100%{height:100%}}

.report-content-body{
  padding:20px;line-height:1.75;font-size:13px;color:#1e293b;
}
.report-content-body h3{
  margin:18px 0 8px;font-size:14.5px;font-weight:950;color:#0f172a;letter-spacing:-.2px;display:flex;align-items:center;gap:8px;
}
.report-content-body h3:first-child{margin-top:0}
.report-content-body p, .report-content-body ul{margin:0 0 12px}
.report-content-body ul{padding-left:20px}
.report-content-body li{margin-bottom:6px}
.report-content-body hr{border:0;border-top:1px solid #e2e8f0;margin:18px 0}

/* Patient & Sessions History Improvements */
.patient-filter-banner{
  background:linear-gradient(135deg,#e0f2fe,#bae6fd);border:1px solid #7dd3fc;color:#0369a1;
  padding:10px 16px;border-radius:12px;margin-bottom:14px;display:none;align-items:center;justify-content:space-between;gap:10px;font-size:12px;font-weight:850;
}
.patient-filter-banner.show{display:flex}
.patient-lifetime-card{
  background:#fff;border:1px solid var(--line);border-radius:16px;padding:14px 18px;margin-bottom:14px;display:none;
}
.patient-lifetime-card.show{display:block}
.patient-lifetime-grid{
  display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:10px;
}
.patient-lifetime-grid>div{background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:10px 12px}
.patient-lifetime-grid span{display:block;font-size:9.5px;font-weight:900;text-transform:uppercase;color:var(--muted);letter-spacing:.6px}
.patient-lifetime-grid strong{display:block;font-size:16px;font-weight:950;color:#0f172a;margin-top:2px}

.status-pill{
  display:inline-flex;align-items:center;gap:5px;padding:4px 9px;border-radius:999px;
  font-size:10px;font-weight:950;letter-spacing:.3px;border:1px solid transparent;white-space:nowrap;
}
.status-pill.good{background:var(--green-soft);color:#166534;border-color:#bbf7d0}
.status-pill.warn{background:var(--amber-soft);color:#92400e;border-color:#fde68a}
.status-pill.bad{background:var(--red-soft);color:#991b1b;border-color:#fecaca}
.status-pill.info{background:#edf6ff;color:#1e40af;border-color:#bfdbfe}
.status-pill i{width:5px;height:5px;border-radius:50%;background:currentColor}

/* Scrubber & Modal Tabs */
.modal-tabs{display:flex;gap:6px;padding:0 24px;background:#fff;border-bottom:1px solid var(--line)}
.modal-tab-btn{
  border:0;background:transparent;color:#64748b;padding:12px 14px;font-size:12px;font-weight:850;cursor:pointer;
  border-bottom:2px solid transparent;transition:.15s ease;
}
.modal-tab-btn:hover{color:#0f172a}
.modal-tab-btn.active{color:var(--primary);border-bottom-color:var(--primary)}
.history-scrubber-bar{
  display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;
  background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:8px 12px;margin-top:10px;
}
.history-scrubber-bar input[type="range"]{flex:1;min-width:140px;cursor:pointer}
@media(max-width:900px){
  .report-scorecard-grid{grid-template-columns:1fr 1fr}
  .patient-lifetime-grid{grid-template-columns:1fr 1fr}
}
@media(max-width:600px){
  .report-scorecard-grid{grid-template-columns:1fr}
  .patient-lifetime-grid{grid-template-columns:1fr}
}
</style>
</head>
<body>
<div class="app">
<aside class="sidebar">
  <div class="logo"><div class="logo-heart">♥</div><div><span>Cardio</span>Sense</div></div>
  <div class="nav">
    <div class="nav-label">Workspace</div>
    <button class="active" onclick="showPage('dashboard',this)">⌁ Live Monitor</button>
    <button onclick="showPage('patient',this)">◉ Patients</button>
    <button onclick="showPage('sessions',this)">◷ Sessions & History</button>
    <button onclick="showPage('reports',this)">✦ AI Report</button>
    <button onclick="showPage('data',this)">▤ Data & Export</button>
  </div>
  <div class="side-note">ESP32-WROOM-32 · AD8232<br>Educational ECG prototype not a medical device</div>
</aside>

<main class="main">
<div class="topbar">
  <div><div class="eyebrow">Intelligent ECG Monitoring</div><h1 id="title">Live ECG Monitor</h1><div class="sub">Real-time ECG telemetry with technical signal-quality checks and prototype ML screening</div></div>
  <div class="connection"><span id="dot" class="dot"></span><span id="conn">Device Offline</span></div>
</div>

<section id="dashboard" class="page active">
  <div class="grid4">
    <div class="card metric"><div class="label">Heart Rate</div><div id="bpm" class="value">--</div><div class="mini">beats per minute</div></div>
    <div class="card metric"><div class="label">Lead Contact</div><div id="lead" class="value" style="font-size:23px">OFF</div><div class="mini">electrode status</div></div>
    <div class="card metric"><div class="label">ECG ADC</div><div id="raw" class="value">--</div><div class="mini">ESP32 12-bit sample</div></div>
    <div class="card metric"><div class="label">Signal Voltage</div><div id="voltage" class="value" style="font-size:25px">--</div><div class="mini">prototype reading</div></div>
  </div>
  <div class="card ecg-card">
    <div class="ecg-head">
      <div class="ecg-title">
        <div class="ecg-icon">⌁</div>
        <div>
          <b>Live ECG Monitor</b>
          <div class="small">Real-time Lead II cardiac telemetry from ESP32 AD8232 sensor</div>
        </div>
      </div>
      <div>
        <span class="badge" id="monitorBadge">WAITING</span>
      </div>
    </div>

    <!-- Recording Control Row -->
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:0 5px 10px">
      <label class="small" style="font-weight:850">Duration:</label>
      <select id="recordDuration" style="width:auto;min-width:120px">
        <option value="30">30 seconds</option>
        <option value="60">1 minute</option>
        <option value="120" selected>2 minutes</option>
        <option value="300">5 minutes</option>
      </select>
      <button class="btn primary" id="startRecordBtn" onclick="startRecording()">▶ Start Recording</button>
      <button class="btn danger" id="stopRecordBtn" onclick="stopRecording()" disabled>■ Stop Recording</button>
      <span id="recordTimer" class="badge">READY</span>
      <span id="recordStateText" class="small">Live preview active. Click Start to record session.</span>
    </div>

    <!-- Waveform Container with Medical Overlays -->
    <div class="wave-wrap" id="waveWrap">
      <div class="wave-overlay-top">
        <div class="wave-cal-mark" id="waveCalMark">1.0 mV · 25 mm/s · Lead II</div>
        <div class="live-heart-badge">
          <span class="live-heart-icon">♥</span>
          <span id="canvasBpmBadge">-- BPM</span>
        </div>
      </div>
      <div class="wave-overlay-warn" id="canvasWarnOverlay">
        <div class="wave-warn-pill">⚡ ELECTRODES DETACHED — CHECK RA, LA & RL PADS</div>
      </div>
      <canvas id="ecgCanvas"></canvas>
      <div class="wave-overlay-bottom">
        <div class="wave-telemetry-tag" id="canvasRateTag">Sampling: -- Hz</div>
        <div class="wave-telemetry-tag" id="canvasRawTag">ADC: -- (0.000 V)</div>
        <div class="wave-telemetry-tag" id="canvasStatusTag">Status: Standby</div>
      </div>
    </div>

    <!-- Real-Time Heart Rate Trend Mini-Chart -->
    <div class="bpm-trend-card">
      <div class="bpm-trend-head">
        <div class="bpm-trend-title">
          <span>💓 Real-Time Heart Rate Trend (Last 60s)</span>
          <span class="small" style="font-weight:normal">(Healthy resting zone: 60–100 BPM)</span>
        </div>
        <div class="bpm-trend-pills">
          <span class="bpm-trend-pill" id="trendMinPill">Min: --</span>
          <span class="bpm-trend-pill" id="trendAvgPill" style="background:#e0f2fe;color:#0369a1">Avg: --</span>
          <span class="bpm-trend-pill" id="trendMaxPill">Max: --</span>
        </div>
      </div>
      <div class="bpm-trend-wrap">
        <canvas id="bpmTrendCanvas"></canvas>
      </div>
    </div>
  </div>

  <div class="two">
    <div id="mainAlert" class="alert info">Waiting for ECG data…</div>
    <div class="card">
      <div class="label">Active Patient</div>
      <div class="patient-chip" style="margin-top:10px">
        <div class="avatar" id="avatar">?</div>
        <div><b id="patientName">No patient selected</b><div class="small" id="patientId">Patient ID: --</div></div>
      </div>
    </div>
  </div>

  <div id="chatbotCard" class="chatbot-card" aria-hidden="true">
    <div class="chatbot-header">
      <div class="chatbot-avatar">⌁</div>
      <div>
        <h3>CardioSense Assistant</h3>
        <div class="status">Groq AI · Usually replies instantly</div>
      </div>
      <button class="chatbot-close" onclick="toggleAssistant(false)" aria-label="Close assistant">×</button>
    </div>

    <div class="chatbot-tabs">
      <button class="chatbot-tab active" onclick="chatQuick('What does BPM mean?')">BPM</button>
      <button class="chatbot-tab" onclick="chatQuick('What is an ECG?')">ECG</button>
      <button class="chatbot-tab" onclick="chatQuick('Why are ECG leads off?')">Leads</button>
      <button class="chatbot-tab" onclick="chatQuick('How should I understand signal quality?')">Signal</button>
    </div>

    <div class="chatbot-body">
      <div id="chatMessages" class="chat-messages" style="flex:1;height:auto;border:0;border-radius:0;background:transparent">
        <div class="chat-msg bot">
          <b>CardioSense Assistant</b><br>
          Hi! 👋 I can answer basic ECG and monitoring questions in simple language. I can also help you find a doctor or hospital nearby. I don't diagnose medical conditions.
        </div>
      </div>

      <div style="padding:0 12px 10px">
        <div class="chat-location-row" style="margin:0">
          <button class="btn secondary" onclick="findNearby('doctor')">⌖ Doctor Near Me</button>
          <button class="btn secondary" onclick="findNearby('hospital')">✚ Hospital Near Me</button>
          <button class="btn danger" onclick="findNearby('emergency hospital')">🚨 Emergency</button>
        </div>
      </div>

      <div style="padding:0 12px 12px;border-top:1px solid var(--line);background:#fff">
        <div class="chat-input-row" style="padding-top:10px">
          <input id="chatInput" autocomplete="off" placeholder="Ask a question…" onkeydown="if(event.key==='Enter')sendChat()">
          <button class="btn primary" id="chatSendBtn" onclick="sendChat()" aria-label="Send message">➤</button>
        </div>
        <div class="small" style="margin-top:7px">
          General information only. Nearby searches may request browser location.
        </div>
      </div>
    </div>
  </div>
</section>

<button id="assistantFab" class="assistant-fab" onclick="toggleAssistant()" aria-label="Open CardioSense Assistant">
  <span class="fab-icon">💬</span>
  <span class="fab-label">CardioSense Assistant</span>
</button>

<section id="patient" class="page">
  <div class="card">
    <div class="toolbar"><div><h2>Patient Management</h2><div class="sub">Create, update, select and delete local patient records.</div></div><button class="btn neutral" onclick="newPatient()">+ New Patient</button></div>
    <div class="form">
      <div class="field"><label>Patient ID *</label><input id="p_id" placeholder="e.g. P001"></div>
      <div class="field"><label>Name *</label><input id="p_name" placeholder="Patient name"></div>
      <div class="field"><label>Age</label><input id="p_age" type="number" min="0" max="120"></div>
      <div class="field"><label>Gender</label><select id="p_gender"><option value="">Select</option><option>Male</option><option>Female</option><option>Other</option></select></div>
      <div class="field"><label>Blood Group</label><input id="p_blood" placeholder="e.g. O+"></div>
      <div class="field"><label>Contact</label><input id="p_contact" placeholder="Optional"></div>
      <div class="field full"><label>Notes</label><textarea id="p_notes" placeholder="Optional notes"></textarea></div>
    </div>
    <div class="actions"><button class="btn primary" onclick="savePatient()">Save / Update</button><button class="btn danger" onclick="deleteCurrentPatient()">Delete Patient & Data</button><span id="saveMsg" class="small"></span></div>
  </div>
  <div class="card" style="margin-top:14px">
    <div class="toolbar"><div><h2>Patient List</h2><div class="sub">Select a patient to make them active.</div></div><button class="btn neutral" onclick="loadPatients()">Refresh</button></div>
    <div class="table-wrap"><table><thead><tr><th>ID</th><th>Name</th><th>Age</th><th>Gender</th><th>Updated</th><th>Action</th></tr></thead><tbody id="patientsBody"></tbody></table></div>
  </div>
</section>

<section id="sessions" class="page">
  <!-- Patient Filter Active Banner -->
  <div id="patientFilterBanner" class="patient-filter-banner">
    <div style="display:flex;align-items:center;gap:8px">
      <span>Filtering history for:</span>
      <strong id="patientFilterName" style="font-size:13px">--</strong>
    </div>
    <button class="btn secondary" onclick="clearPatientFilter()" style="padding:4px 10px;font-size:11px">✕ Clear Filter</button>
  </div>

  <!-- Patient Lifetime Stats Card -->
  <div id="patientLifetimeCard" class="patient-lifetime-card">
    <div style="display:flex;justify-content:space-between;align-items:center">
      <b>Patient Lifetime Monitoring Overview</b>
      <span class="small" id="patientLifetimeId">--</span>
    </div>
    <div class="patient-lifetime-grid">
      <div><span>Total Recorded Sessions</span><strong id="pStatSessions">0</strong></div>
      <div><span>Lifetime Avg Heart Rate</span><strong id="pStatAvgBpm">--</strong></div>
      <div><span>Arrhythmia-Flagged Tests</span><strong id="pStatFlags" style="color:#dc2626">0</strong></div>
      <div><span>Total Monitored Time</span><strong id="pStatDuration">--</strong></div>
    </div>
  </div>

  <div class="card">
    <div class="toolbar">
      <div>
        <h2>Monitoring Sessions & History</h2>
        <div class="sub">Browse, filter, and inspect saved ECG recordings with clinical AI evaluations.</div>
      </div>
      <button class="btn neutral" onclick="loadSessions()">Refresh</button>
    </div>

    <!-- Filter and Search Row -->
    <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:14px">
      <input id="sessionSearchInput" placeholder="🔍 Search patient name or ID…" style="max-width:260px;padding:9px 12px;font-size:12px" oninput="filterSessionsTable()">
      <select id="sessionStatusFilter" style="max-width:220px;padding:9px 12px;font-size:12px" onchange="filterSessionsTable()">
        <option value="ALL">All Clinical Findings</option>
        <option value="NORMAL">🟢 Normal Sinus Rhythm</option>
        <option value="ARRHYTHMIA">🔴 Flagged Arrhythmia</option>
        <option value="BRADYCARDIA">🟡 Low Rate (Bradycardia)</option>
        <option value="TACHYCARDIA">🟠 High Rate (Tachycardia)</option>
        <option value="NOISY">⚪ Noise / Artifact</option>
      </select>
      <span class="small" id="sessionCountLabel" style="margin-left:auto;font-weight:900">Showing -- sessions</span>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Patient</th>
            <th>Clinical Finding</th>
            <th>Started</th>
            <th>Avg BPM</th>
            <th>BPM Range</th>
            <th>Samples</th>
            <th>Duration</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody id="sessionsBody"></tbody>
      </table>
    </div>
  </div>
</section>

<section id="reports" class="page">
  <div class="card">
    <div class="report-head">
      <div>
        <h2>AI ECG Report</h2>
        <div class="sub">Patient: <span id="reportPatientName" style="font-weight:700">--</span> (<span id="reportPatientId">--</span>) · Session: <span id="reportSession" style="font-weight:700">--</span></div>
      </div>
      <span class="ai-pill" id="reportPageModelPill">AI SUMMARIZER</span>
    </div>

    <!-- 4 KPI Cards: Average BPM, Recording Duration, ML Result, Signal Quality -->
    <div class="kpis" style="grid-template-columns:repeat(4,1fr)">
      <div class="kpi">
        <span class="small">Average BPM</span>
        <b id="reportBpm">--</b>
        <small id="reportBpmRange" class="small">Range: --</small>
      </div>
      <div class="kpi">
        <span class="small">Recording Duration</span>
        <b id="reportDuration">--</b>
        <small id="reportSamples" class="small">-- samples</small>
      </div>
      <div class="kpi">
        <span class="small">ML Result</span>
        <b id="reportMlResult" style="font-size:15px">--</b>
        <small id="reportMlConfidence" class="small">Pattern scan</small>
      </div>
      <div class="kpi">
        <span class="small">Signal Quality</span>
        <b id="reportQuality" style="font-size:15px">--</b>
        <small id="reportLeadoff" class="small">-- lead-off</small>
      </div>
    </div>
    <span id="reportModel" style="display:none">--</span>

    <div class="actions">
      <button class="btn primary" id="generateBtn" onclick="generateReport()">✦ Generate AI Report</button>
      <button class="btn neutral" onclick="loadLatestReport()">Load Latest Report</button>
      <button class="btn secondary" id="btnPageSpeakReport" onclick="togglePageSpeakReport()" style="display:inline-flex;align-items:center;gap:6px">
        <span id="pageSpeakIcon">🔊</span> <span id="pageSpeakText">Read Aloud</span>
        <span class="report-speech-wave" id="pageSpeechWave"><i></i><i></i><i></i></span>
      </button>
      <button class="btn secondary" onclick="copyPageReport()">📋 Copy</button>
      <button class="btn secondary" onclick="printPageReport()">🖨 Print</button>
    </div>

    <div id="reportStatus" class="alert info" style="margin-top:14px">Select a session below, then click “Generate AI Report”.</div>

    <div id="reportText" class="report" style="margin-top:14px;display:none">No AI report generated yet.</div>
  </div>

  <div class="card" style="margin-top:14px">
    <h2>Choose a session</h2>
    <div class="sub">Click “Select” to view or generate the AI report for any stored session.</div><br>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Patient</th>
            <th>Started</th>
            <th>ML Result</th>
            <th>Avg BPM</th>
            <th>Duration</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody id="reportSessionsBody"></tbody>
      </table>
    </div>
  </div>
</section>

<section id="data" class="page">
  <!-- Interactive Historical Vitals Trend Graph -->
  <div class="card" style="margin-bottom:14px">
    <div class="toolbar">
      <div>
        <h2>Historical Vitals Trajectory</h2>
        <div class="sub">Continuous Heart Rate (BPM) trajectory and sensor telemetry recorded across sessions.</div>
      </div>
      <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">
        <label style="display:flex;align-items:center;gap:6px;font-size:12px;font-weight:850;cursor:pointer">
          <input type="checkbox" id="chkAlertsOnly" style="width:auto" onchange="loadVitals()"> Show Alerts Only (&lt;50 or &gt;120 BPM)
        </label>
        <button class="btn secondary" onclick="location.href='/api/export.csv'">Export CSV</button>
        <button class="btn danger" onclick="deleteAllVitals()">Delete Logs</button>
      </div>
    </div>
    <div style="position:relative;height:240px;width:100%">
      <canvas id="vitalsChart"></canvas>
    </div>
  </div>

  <div class="card">
    <div class="toolbar">
      <div>
        <h2>Raw Vitals Telemetry Log</h2>
        <div class="sub">Detailed telemetry records stored from the ESP32.</div>
      </div>
      <span class="small" id="vitalsCountLabel" style="font-weight:900">Showing -- rows</span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Time</th>
            <th>Patient</th>
            <th>Session</th>
            <th>BPM</th>
            <th>Leads</th>
            <th>ADC</th>
            <th>Voltage</th>
          </tr>
        </thead>
        <tbody id="vitalsBody"></tbody>
      </table>
    </div>
  </div>
</section>
</main>
</div>

<!-- Saved ECG History Viewer & Clinical Report Modal -->
<div id="historyModal" class="history-overlay" style="display:none" aria-hidden="true" onclick="handleHistoryOverlayClick(event)">
  <div class="history-dialog" role="dialog" aria-modal="true" aria-labelledby="historyTitle" onclick="event.stopPropagation()">
    <div class="history-header">
      <div class="history-heading">
        <div class="history-title-row">
          <h2 id="historyTitle">ECG RECORDING #--</h2>
          <span id="historyPatientBadge" class="history-patient-pill">--</span>
        </div>
        <div class="history-meta" id="historyMeta">--</div>
      </div>
      <button class="history-close" onclick="closeHistoryViewer()" aria-label="Close ECG viewer">×</button>
    </div>

    <!-- Modal Tabs: Waveform vs AI Clinical Report -->
    <div class="modal-tabs">
      <button class="modal-tab-btn active" id="tabBtnWave" onclick="switchModalTab('wave')">📈 ECG Waveform</button>
      <button class="modal-tab-btn" id="tabBtnReport" onclick="switchModalTab('report')">✦ AI Clinical Report</button>
    </div>

    <div class="history-content">
      <!-- Tab 1: Waveform View -->
      <div id="modalTabWaveContent">
        <div class="history-wave-card">
          <div class="history-wave-head">
            <div class="history-wave-head-left">
              <b>RECORDED WAVEFORM</b>
              <span class="history-wave-sub" id="historyWaveSub">High-resolution ECG signal</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px">
              <span class="small" style="font-weight:900">ZOOM:</span>
              <div class="ecg-pill-group">
                <button class="ecg-pill-btn active" id="histZoom1" onclick="setHistoryZoom(1)">1x</button>
                <button class="ecg-pill-btn" id="histZoom2" onclick="setHistoryZoom(2)">2x</button>
                <button class="ecg-pill-btn" id="histZoom4" onclick="setHistoryZoom(4)">4x</button>
              </div>
            </div>
          </div>
          <div class="history-wave-wrap">
            <canvas id="historyCanvas"></canvas>
          </div>

          <!-- Time Window Scrubber Bar -->
          <div class="history-scrubber-bar">
            <div style="display:flex;align-items:center;gap:6px">
              <button class="btn neutral" onclick="stepHistoryWindow(-1)" style="padding:6px 10px;font-size:11px">◀ Prev 5s</button>
              <button class="btn neutral" onclick="stepHistoryWindow(1)" style="padding:6px 10px;font-size:11px">Next 5s ▶</button>
              <button class="btn neutral" id="btnHistoryFull" onclick="toggleHistoryFullWave()" style="padding:6px 10px;font-size:11px">Full Session</button>
            </div>
            <input type="range" id="historyRangeSlider" min="0" max="100" value="0" oninput="onHistorySlider(this.value)">
            <span class="small" id="historyWindowLabel" style="font-family:monospace;font-weight:900;min-width:110px;text-align:right">0.0s - 5.0s</span>
          </div>
        </div>

        <div class="history-kpis" id="historyKpis" style="margin-top:14px">
          <div class="history-kpi">
            <span>AVG BPM</span>
            <strong id="historyKpiBpm">--</strong>
            <small id="historyKpiBpmSub">Heart rate</small>
          </div>
          <div class="history-kpi">
            <span>SIGNAL QUALITY</span>
            <strong id="historyKpiQuality">--</strong>
            <small id="historyKpiQualitySub">Recorded session</small>
          </div>
          <div class="history-kpi">
            <span>SAMPLES</span>
            <strong id="historyKpiSamples">--</strong>
            <small id="historyKpiSampleRate">--</small>
          </div>
        </div>

        <div class="history-ml-card" style="margin-top:14px">
          <div class="history-ml-head">
            <div class="history-ml-title-wrap">
              <span class="history-ml-badge-title">ML SCREENING</span>
              <b>Session Analysis</b>
            </div>
            <span id="historyModelBadge" class="history-status good">✓ Model loaded</span>
          </div>
          <div class="history-ml-grid">
            <div><span>Model Name</span><strong id="historyMlModel">--</strong></div>
            <div><span>ML Result</span><strong id="historyMlResult">--</strong></div>
            <div><span>Model Score</span><strong id="historyMlConfidence">--</strong></div>
            <div><span>Sampling Rate</span><strong id="historyMlRate">--</strong></div>
          </div>
          <div class="history-ml-sub">
            The trained prototype model analyzes the recorded waveform for learned pattern differences. The result and score are not a clinical diagnosis or disease probability.
          </div>
        </div>
      </div>

      <!-- Tab 2: Embedded AI Clinical Report View -->
      <div id="modalTabReportContent" style="display:none">
        <div id="modalAiReportCard" class="report-result-card" style="margin:0">
          <div class="report-status-banner banner-good" id="modalReportStatusBanner">
            <div class="report-status-left">
              <div class="report-status-icon" id="modalReportStatusIcon">🟢</div>
              <div>
                <h3 class="report-status-title" id="modalReportStatusTitle">NORMAL HEART RATE & REGULAR RHYTHM</h3>
                <div class="report-status-sub" id="modalReportStatusSub">Session analysis summary</div>
              </div>
            </div>
            <div style="font-size:11px;font-weight:900;opacity:.8" id="modalReportTimeTag">--</div>
          </div>

          <div class="report-scorecard-grid">
            <div class="report-scorecard-item">
              <span>Heart Rate Status</span>
              <strong id="modalCardBpmVal">-- BPM</strong>
              <small id="modalCardBpmSub">Normal Resting (60-100)</small>
            </div>
            <div class="report-scorecard-item">
              <span>Rhythm Stability</span>
              <strong id="modalCardRhythmVal">Steady & Regular</strong>
              <small id="modalCardRhythmSub">Consistent beat interval</small>
            </div>
            <div class="report-scorecard-item">
              <span>AI Pattern Scan</span>
              <strong id="modalCardMlVal">Normal Pattern</strong>
              <small id="modalCardMlSub">MIT-BIH Neural Net</small>
            </div>
            <div class="report-scorecard-item">
              <span>Signal Reliability</span>
              <strong id="modalCardSignalVal">Good (100%)</strong>
              <small id="modalCardSignalSub">Electrode contact</small>
            </div>
          </div>

          <div class="report-actions-strip">
            <div class="report-actions-left">
              <button class="btn secondary" id="btnModalSpeakReport" onclick="toggleModalSpeakReport()" style="display:inline-flex;align-items:center;gap:6px">
                <span id="modalSpeakIcon">🔊</span> <span id="modalSpeakText">Read Aloud</span>
                <span class="report-speech-wave" id="modalSpeechWave"><i></i><i></i><i></i></span>
              </button>
              <button class="btn secondary" onclick="copyModalReport()" style="display:inline-flex;align-items:center;gap:6px">
                <span>📋</span> Copy Report
              </button>
              <button class="btn secondary" onclick="printModalReport()" style="display:inline-flex;align-items:center;gap:6px">
                <span>🖨</span> Print / PDF
              </button>
            </div>
            <div class="report-actions-right">
              <button class="btn primary" onclick="generateReportForCurrentModal()" style="padding:8px 12px;font-size:11px">
                ↻ Re-Analyze
              </button>
            </div>
          </div>

          <div id="modalReportText" class="report-content-body">Loading AI clinical report…</div>
        </div>
      </div>

      <div class="history-actions-row" style="margin-top:14px">
        <button class="btn secondary" id="historyDownloadBtn" onclick="downloadECGSession()">
          <span>⬇</span> DOWNLOAD ECG CSV
        </button>
      </div>
    </div>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
const canvas = document.getElementById("ecgCanvas"), ctx = canvas.getContext("2d");
const trendCanvas = document.getElementById("bpmTrendCanvas"), trendCtx = trendCanvas ? trendCanvas.getContext("2d") : null;
let trace = [], selectedSessionId = null, pollBusy = false, recordingEndsAt = null;
let historyChart = null, vitalsChartInstance = null, lastActiveSessionId = null;

// Graph State (Single Clean Standard Mode)
let liveBpmHistory = [];    // [{time, bpm}] last 60s
let lastLiveReportData = null;
let lastPageReportData = null;
let lastModalReportData = null;

// Patient & Sessions State
let activePatientFilter = null;
let allSessionsCache = [];
let currentHistorySession = null;
let historyZoom = 1;
let historyWindowStart = 0;       // in seconds
let historyWindowDuration = 5.0;  // 5 seconds window
let historyShowFull = false;

function toast(msg){
  const t = document.getElementById("toast");
  if (!t) return;
  t.textContent = msg;
  t.style.display = "block";
  setTimeout(() => t.style.display = "none", 2800);
}

function showPage(id, btn){
  document.querySelectorAll(".page").forEach(x => x.classList.remove("active"));
  const p = document.getElementById(id);
  if (p) p.classList.add("active");
  document.querySelectorAll(".nav button").forEach(x => x.classList.remove("active"));
  if (btn) btn.classList.add("active");

  const titles = {
    dashboard: "Live ECG Monitor",
    patient: "Patient Management",
    sessions: "Session History & Clinical Records",
    reports: "AI Clinical Report Summarizer",
    data: "Data & Telemetry Export"
  };
  document.getElementById("title").textContent = titles[id] || "Dashboard";

  if (id === "patient") loadPatients();
  if (id === "sessions") loadSessions();
  if (id === "reports") loadReportSessions();
  if (id === "data") loadVitals();
  if (id === "dashboard") { resizeCanvas(); resizeBpmTrend(); }
}

function resizeCanvas(){
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const r = canvas.getBoundingClientRect();
  if (r.width === 0 || r.height === 0) return;
  canvas.width = Math.round(r.width * dpr);
  canvas.height = Math.round(r.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawECG();
}

function resizeBpmTrend(){
  if (!trendCanvas || !trendCtx) return;
  const dpr = window.devicePixelRatio || 1;
  const r = trendCanvas.getBoundingClientRect();
  if (r.width === 0 || r.height === 0) return;
  trendCanvas.width = Math.round(r.width * dpr);
  trendCanvas.height = Math.round(r.height * dpr);
  trendCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawBpmTrend();
}
window.addEventListener("resize", () => { resizeCanvas(); resizeBpmTrend(); });

// Standard continuous ECG drawing: high-contrast dark ICU grid with smooth cyan waveform
function drawECG(){
  if (!canvas || !ctx) return;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (w === 0 || h === 0) return;
  ctx.clearRect(0, 0, w, h);

  // 1. Draw Clean Medical Grid
  ctx.strokeStyle = "rgba(14, 116, 144, 0.22)";
  ctx.lineWidth = 1;
  for (let x = 0; x <= w; x += 28) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  for (let y = 0; y <= h; y += 28) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
  ctx.strokeStyle = "rgba(34, 211, 238, 0.35)";
  ctx.lineWidth = 1.3;
  for (let x = 0; x <= w; x += 140) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  for (let y = 0; y <= h; y += 140) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

  // 2. Draw 1.0 mV Calibration Reference Pulse on Left Margin
  ctx.save();
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 1.8;
  const calBaseY = h * 0.75;
  const calHeight = Math.min(55, h * 0.4);
  ctx.beginPath();
  ctx.moveTo(12, calBaseY);
  ctx.lineTo(20, calBaseY);
  ctx.lineTo(20, calBaseY - calHeight);
  ctx.lineTo(34, calBaseY - calHeight);
  ctx.lineTo(34, calBaseY);
  ctx.lineTo(42, calBaseY);
  ctx.stroke();
  ctx.restore();

  if (!trace || trace.length < 2) return;

  // 3. Render Smooth Continuous ECG Waveform with Soft Neon Glow
  ctx.save();
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 2.2;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.shadowColor = "rgba(34, 211, 238, 0.45)";
  ctx.shadowBlur = 6;

  const mn = Math.min(...trace), mx = Math.max(...trace);
  const range = Math.max(1, mx - mn);
  const midY = h * 0.5;
  const usableHeight = h * 0.72;

  const n = trace.length;
  const offsetX = 48; // Leave margin for calibration pulse
  const plotWidth = w - offsetX - 10;

  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = offsetX + (i / (n - 1)) * plotWidth;
    const norm = (trace[i] - mn) / range;
    const y = midY - (norm - 0.5) * usableHeight;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();
}

// Draw 60s BPM Trend Mini-Chart
function drawBpmTrend(){
  if (!trendCanvas || !trendCtx) return;
  const w = trendCanvas.clientWidth, h = trendCanvas.clientHeight;
  if (w === 0 || h === 0) return;
  trendCtx.clearRect(0, 0, w, h);

  const now = Date.now();
  const windowMs = 60000; // 60 seconds
  liveBpmHistory = liveBpmHistory.filter(pt => now - pt.time <= windowMs);

  // Background Normal Zone (60 - 100 BPM) Shading
  const bpmMinY = 40, bpmMaxY = 140;
  const normY1 = h - ((100 - bpmMinY) / (bpmMaxY - bpmMinY)) * h;
  const normY2 = h - ((60 - bpmMinY) / (bpmMaxY - bpmMinY)) * h;

  trendCtx.fillStyle = "rgba(34, 197, 94, 0.08)";
  trendCtx.fillRect(0, normY1, w, normY2 - normY1);

  // Reference lines
  trendCtx.strokeStyle = "rgba(100, 116, 139, 0.16)";
  trendCtx.lineWidth = 1;
  [60, 100].forEach(bpm => {
    const y = h - ((bpm - bpmMinY) / (bpmMaxY - bpmMinY)) * h;
    trendCtx.beginPath();
    trendCtx.moveTo(0, y);
    trendCtx.lineTo(w, y);
    trendCtx.stroke();
  });

  if (liveBpmHistory.length === 0) {
    trendCtx.fillStyle = "#94a3b8";
    trendCtx.font = "11px Inter, sans-serif";
    trendCtx.textAlign = "center";
    trendCtx.fillText("Waiting for live heart rate stream…", w / 2, h / 2 + 4);
    return;
  }

  const bpms = liveBpmHistory.map(p => p.bpm);
  const minB = Math.min(...bpms);
  const maxB = Math.max(...bpms);
  const avgB = (bpms.reduce((a, b) => a + b, 0) / bpms.length).toFixed(1);

  document.getElementById("trendMinPill").textContent = `Min: ${minB}`;
  document.getElementById("trendAvgPill").textContent = `Avg: ${avgB}`;
  document.getElementById("trendMaxPill").textContent = `Max: ${maxB}`;

  // Draw Heart Rate Trend Curve
  trendCtx.strokeStyle = "#0b8f87";
  trendCtx.lineWidth = 2.2;
  trendCtx.beginPath();

  liveBpmHistory.forEach((pt, idx) => {
    const x = ((pt.time - (now - windowMs)) / windowMs) * w;
    const clampedBpm = Math.max(bpmMinY, Math.min(bpmMaxY, pt.bpm));
    const y = h - ((clampedBpm - bpmMinY) / (bpmMaxY - bpmMinY)) * h;
    if (idx === 0) trendCtx.moveTo(x, y); else trendCtx.lineTo(x, y);
  });
  trendCtx.stroke();

  // Glow marker on latest point
  const lastPt = liveBpmHistory[liveBpmHistory.length - 1];
  const lastX = ((lastPt.time - (now - windowMs)) / windowMs) * w;
  const lastY = h - ((Math.max(bpmMinY, Math.min(bpmMaxY, lastPt.bpm)) - bpmMinY) / (bpmMaxY - bpmMinY)) * h;
  trendCtx.fillStyle = "#0b8f87";
  trendCtx.beginPath();
  trendCtx.arc(lastX, lastY, 4, 0, Math.PI * 2);
  trendCtx.fill();
}

// -------------------------------------------------------------
// LIVE POLLING LOOP
// -------------------------------------------------------------
async function poll(){
  if (pollBusy) return;
  pollBusy = true;
  try {
    const d = await (await fetch("/api/live", { cache: "no-store" })).json();
    const online = d.deviceOnline;

    document.getElementById("dot").className = "dot " + (online ? "on" : "");
    document.getElementById("conn").textContent = online ? "ESP32 Online" : "Device Offline";
    document.getElementById("bpm").textContent = d.bpm > 0 ? d.bpm + " BPM" : "--";
    document.getElementById("lead").textContent = d.leadsOff ? "OFF" : "ON";
    document.getElementById("lead").style.color = d.leadsOff ? "#dc2626" : "#16a34a";
    document.getElementById("raw").textContent = d.raw ?? "--";
    document.getElementById("voltage").textContent = Number(d.voltage || 0).toFixed(3) + " V";

    document.getElementById("monitorBadge").textContent = d.activeSessionId
      ? (d.monitoring ? "RECORDING" : "ARMED / WAITING")
      : "LIVE PREVIEW";

    if (d.activeSessionId && d.sessionEndsAt) {
      recordingEndsAt = new Date(d.sessionEndsAt).getTime();
    } else {
      recordingEndsAt = null;
    }
    updateRecordingTimer(d);

    // Canvas Overlays
    const canvasBpm = document.getElementById("canvasBpmBadge");
    if (canvasBpm) canvasBpm.textContent = d.bpm > 0 ? `${d.bpm} BPM` : "-- BPM";
    const canvasRate = document.getElementById("canvasRateTag");
    if (canvasRate) canvasRate.textContent = `Sampling: ${(d.sampleRateHz || 240).toFixed(0)} Hz`;
    const canvasRaw = document.getElementById("canvasRawTag");
    if (canvasRaw) canvasRaw.textContent = `ADC: ${d.raw ?? 0} (${Number(d.voltage || 0).toFixed(3)} V)`;
    const canvasStatus = document.getElementById("canvasStatusTag");
    if (canvasStatus) canvasStatus.textContent = d.activeSessionId ? "Session: Recording" : "Status: Live Preview";

    // Show/hide Lead-Off Warning Overlay
    const warnOverlay = document.getElementById("canvasWarnOverlay");
    if (warnOverlay) warnOverlay.classList.toggle("show", !!d.leadsOff);

    // Controls Enable/Disable
    const startBtn = document.getElementById("startRecordBtn"), stopBtn = document.getElementById("stopRecordBtn"), duration = document.getElementById("recordDuration");
    if (startBtn) startBtn.disabled = !!d.activeSessionId;
    if (stopBtn) stopBtn.disabled = !d.activeSessionId;
    if (duration) duration.disabled = !!d.activeSessionId;

    const stateText = document.getElementById("recordStateText");
    if (stateText) {
      stateText.textContent = d.activeSessionId
        ? (d.monitoring ? "Recording ECG data into database…" : "Session started. Waiting for telemetry…")
        : "Live preview streaming. Click Start Recording to save session.";
    }

    if (d.activeSessionId !== lastActiveSessionId) {
      if (d.activeSessionId) trace = [];
      lastActiveSessionId = d.activeSessionId || null;
    }

    // Always push incoming samples so live monitor works in preview!
    if (d.samples?.length) {
      trace.push(...d.samples);
      if (trace.length > 2000) trace = trace.slice(-2000);
      drawECG();
    }

    // Update real-time BPM history
    if (d.bpm > 0 && !d.leadsOff) {
      liveBpmHistory.push({ time: Date.now(), bpm: d.bpm });
      drawBpmTrend();
    }

    updateAlert(d);
  } catch(e) {
    document.getElementById("conn").textContent = "Dashboard Error";
  } finally {
    pollBusy = false;
  }
}
setInterval(poll, 150);
poll();

function updateRecordingTimer(d){
  const el = document.getElementById("recordTimer");
  if (!d.activeSessionId) { el.textContent = "READY"; el.style.background = "var(--blue-soft)"; return; }
  if (!recordingEndsAt) { el.textContent = "RECORDING"; return; }
  const sec = Math.max(0, Math.ceil((recordingEndsAt - Date.now()) / 1000));
  el.textContent = sec > 0 ? `REC ${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}` : `SAVING…`;
  el.style.background = sec <= 10 ? "var(--amber-soft)" : "var(--green-soft)";
}
setInterval(() => { if (recordingEndsAt) updateRecordingTimer({ activeSessionId: recordingEndsAt > Date.now() }); }, 500);

async function startRecording(){
  const r = await fetch("/api/recording/start", { method: "POST", headers: { "Content-Type": "application/json" } });
  const d = await r.json();
  if (!r.ok) { toast(d.error || "Could not start recording"); return; }
  trace = []; lastActiveSessionId = d.sessionId;
  toast(`Recording #${d.sessionId} started`);
  await poll();
}

async function stopRecording(){
  if (!confirm("Stop current ECG recording and run automatic clinical screening?")) return;
  const btn = document.getElementById("stopRecordBtn"); btn.disabled = true; btn.textContent = "Processing…";
  try {
    const r = await fetch("/api/recording/stop", { method: "POST" });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "Could not stop recording");
    recordingEndsAt = null; lastActiveSessionId = null;
    toast(`Session #${d.sessionId} saved with AI evaluation`);
    loadSessions(); loadReportSessions();
    // Auto-generate report for the newly completed session
    setTimeout(() => generateCurrentPatientReport(), 400);
  } catch(e) {
    toast(e.message || "Stop failed");
  } finally {
    btn.textContent = "■ Stop Recording";
    await poll();
  }
}

async function loadRecordingConfig(){
  try {
    const d = await (await fetch("/api/recording/config")).json();
    document.getElementById("recordDuration").value = String(d.durationSeconds || 120);
  } catch(e){}
}
document.getElementById("recordDuration")?.addEventListener("change", async e => {
  const seconds = Number(e.target.value);
  const r = await fetch("/api/recording/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ durationSeconds: seconds }) });
  const d = await r.json();
  if (r.ok) toast(`Recording duration set to ${seconds} seconds`); else toast(d.error || "Could not change duration");
});

// -------------------------------------------------------------
// AI REPORT SECTION (Actual Results & Simple Language)
// -------------------------------------------------------------
function renderReportCard(d, prefix = "report") {
  const c = d.classification || {};
  const banner = document.getElementById(prefix === "live" ? "reportStatusBanner" : prefix === "page" ? "pageReportStatusBanner" : "modalReportStatusBanner");
  const icon = document.getElementById(prefix === "live" ? "reportStatusIcon" : prefix === "page" ? "pageReportStatusIcon" : "modalReportStatusIcon");
  const title = document.getElementById(prefix === "live" ? "reportStatusTitle" : prefix === "page" ? "pageReportStatusTitle" : "modalReportStatusTitle");
  const sub = document.getElementById(prefix === "live" ? "reportStatusSub" : prefix === "page" ? "pageReportStatusSub" : "modalReportStatusSub");
  const timeTag = document.getElementById(prefix === "live" ? "reportTimeTag" : prefix === "page" ? "pageReportTimeTag" : "modalReportTimeTag");

  const cardBpmVal = document.getElementById(prefix === "live" ? "cardBpmVal" : prefix === "page" ? "pageCardBpmVal" : "modalCardBpmVal");
  const cardBpmSub = document.getElementById(prefix === "live" ? "cardBpmSub" : prefix === "page" ? "pageCardBpmSub" : "modalCardBpmSub");
  const cardRhythmVal = document.getElementById(prefix === "live" ? "cardRhythmVal" : prefix === "page" ? "pageCardRhythmVal" : "modalCardRhythmVal");
  const cardRhythmSub = document.getElementById(prefix === "live" ? "cardRhythmSub" : prefix === "page" ? "pageCardRhythmSub" : "modalCardRhythmSub");
  const cardMlVal = document.getElementById(prefix === "live" ? "cardMlVal" : prefix === "page" ? "pageCardMlVal" : "modalCardMlVal");
  const cardMlSub = document.getElementById(prefix === "live" ? "cardMlSub" : prefix === "page" ? "pageCardMlSub" : "modalCardMlSub");
  const cardSignalVal = document.getElementById(prefix === "live" ? "cardSignalVal" : prefix === "page" ? "pageCardSignalVal" : "modalCardSignalVal");
  const cardSignalSub = document.getElementById(prefix === "live" ? "cardSignalSub" : prefix === "page" ? "pageCardSignalSub" : "modalCardSignalSub");

  const bodyEl = document.getElementById(prefix === "live" ? "liveAiReport" : prefix === "page" ? "reportText" : "modalReportText");
  const cardEl = document.getElementById(prefix === "live" ? "liveAiReportCard" : prefix === "page" ? "pageAiReportCard" : "modalAiReportCard");

  // Determine Banner Class & Icon
  const badgeClass = c.badge_class || "good";
  let bannerClass = "banner-good";
  let iconEmoji = "🟢";
  if (badgeClass === "bad") { bannerClass = "banner-bad"; iconEmoji = "🔴"; }
  else if (badgeClass === "warn") { bannerClass = "banner-warn"; iconEmoji = "🟡"; }
  else if (badgeClass === "info") { bannerClass = "banner-info"; iconEmoji = "ℹ️"; }

  if (banner) banner.className = `report-status-banner ${bannerClass}`;
  if (icon) icon.textContent = iconEmoji;
  if (title) title.textContent = c.badge_text || "CLINICAL EVALUATION COMPLETE";
  if (sub) sub.textContent = c.summary_one_liner || "Structured prototype session analysis";
  if (timeTag) timeTag.textContent = new Date().toLocaleTimeString();

  // Populate Scorecard
  if (cardBpmVal) cardBpmVal.textContent = c.bpm_avg != null ? `${c.bpm_avg} BPM` : "--";
  if (cardBpmSub) cardBpmSub.textContent = c.bpm_status_label || "Average heart rate";
  if (cardRhythmVal) cardRhythmVal.textContent = c.category === "NORMAL_SINUS" ? "Steady & Regular" : (c.category === "ARRHYTHMIA_FLAGGED" ? "Irregular Patterns" : "Variable Rhythm");
  if (cardRhythmSub) cardRhythmSub.textContent = c.rhythm_status_label || "Rhythm stability";
  if (cardMlVal) cardMlVal.textContent = c.ml_result || "Standard Pattern";
  if (cardMlSub) cardMlSub.textContent = c.ml_confidence != null ? `${(Number(c.ml_confidence) * 100).toFixed(1)}% match` : "MIT-BIH screening";
  if (cardSignalVal) cardSignalVal.textContent = c.signal_quality || "Good";
  if (cardSignalSub) cardSignalSub.textContent = `Lead-off: ${Number(c.lead_off_percent || 0).toFixed(1)}%`;

  // Render Formatted Markdown
  if (bodyEl) bodyEl.innerHTML = formatChatResponse(d.report);
  if (cardEl) cardEl.style.display = "block";
}

async function generateCurrentPatientReport(){
  const btn = document.getElementById("liveAiBtn");
  const status = document.getElementById("liveAiStatus");
  if (btn) { btn.disabled = true; btn.textContent = "Analyzing…"; }
  if (status) {
    status.className = "alert info";
    status.textContent = "AI engine is reading current monitoring data and preparing a clear plain-language report…";
  }

  try {
    const r = await fetch("/api/ai/current-report", { method: "POST", headers: { "Content-Type": "application/json" } });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "Report generation failed");

    lastLiveReportData = d;
    renderReportCard(d, "live");
    if (status) {
      status.className = "alert good";
      status.textContent = `Report generated using ${d.model}. Factual and simple-language findings ready below.`;
    }
    const modelPill = document.getElementById("liveReportModelPill");
    if (modelPill) modelPill.textContent = d.model || "AI ENGINE";
    toast("Clinical report generated successfully");
  } catch(e) {
    if (status) {
      status.className = "alert bad";
      status.textContent = e.message;
    }
    toast("Report generation failed");
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "✦ AI Clinical Report"; }
  }
}

// Speech Synthesis (Audio Read-Aloud)
let currentSpeechUtterance = null;
function toggleSpeech(text, btnId, iconId, waveId, textId){
  if (!("speechSynthesis" in window)) return toast("Speech synthesis is not supported in this browser.");
  if (window.speechSynthesis.speaking) {
    window.speechSynthesis.cancel();
    document.getElementById(iconId).textContent = "🔊";
    document.getElementById(textId).textContent = "Read Aloud";
    document.getElementById(waveId)?.classList.remove("active");
    toast("Audio read-aloud stopped.");
    return;
  }
  // Strip markdown symbols for clean natural speech
  const cleanText = text.replace(/[#*_\-\`]/g, " ").replace(/\s+/g, " ").trim();
  const utter = new SpeechSynthesisUtterance(cleanText);
  utter.rate = 0.95;
  utter.pitch = 1.0;

  utter.onstart = () => {
    document.getElementById(iconId).textContent = "⏹";
    document.getElementById(textId).textContent = "Stop Audio";
    document.getElementById(waveId)?.classList.add("active");
  };
  utter.onend = utter.onerror = () => {
    document.getElementById(iconId).textContent = "🔊";
    document.getElementById(textId).textContent = "Read Aloud";
    document.getElementById(waveId)?.classList.remove("active");
  };

  window.speechSynthesis.speak(utter);
}

function toggleSpeakReport(){
  if (!lastLiveReportData?.report) return toast("Generate a report first");
  toggleSpeech(lastLiveReportData.report, "btnSpeakReport", "speakIcon", "speechWave", "speakText");
}
function togglePageSpeakReport(){
  if (!lastPageReportData?.report) return toast("Select and generate a report first");
  toggleSpeech(lastPageReportData.report, "btnPageSpeakReport", "pageSpeakIcon", "pageSpeechWave", "pageSpeakText");
}
function toggleModalSpeakReport(){
  if (!lastModalReportData?.report) return toast("Report loading…");
  toggleSpeech(lastModalReportData.report, "btnModalSpeakReport", "modalSpeakIcon", "modalSpeechWave", "modalSpeakText");
}

function copyLiveReport(){
  if (!lastLiveReportData?.report) return toast("No report to copy");
  navigator.clipboard.writeText(lastLiveReportData.report);
  toast("Report copied to clipboard");
}
function copyPageReport(){
  if (!lastPageReportData?.report) return toast("No report to copy");
  navigator.clipboard.writeText(lastPageReportData.report);
  toast("Report copied to clipboard");
}
function copyModalReport(){
  if (!lastModalReportData?.report) return toast("No report to copy");
  navigator.clipboard.writeText(lastModalReportData.report);
  toast("Report copied to clipboard");
}

function printReportWindow(reportObj){
  const w = window.open("", "_blank");
  const html = `
    <!doctype html><html><head><title>CardioSense ECG Clinical Report</title>
    <style>body{font-family:system-ui,sans-serif;padding:30px;color:#102033;line-height:1.6}h2{color:#0b8f87}hr{border:0;border-top:1px solid #ddd;margin:20px 0}.banner{padding:14px;border-radius:8px;background:#f0fdf4;border:1px solid #bbf7d0;font-weight:bold;margin-bottom:20px}</style>
    </head><body>
    <h2>CardioSense ECG Patient Report</h2>
    <div class="banner">RESULT: ${reportObj?.classification?.badge_text || "ECG MONITORING REPORT"}</div>
    ${formatChatResponse(reportObj?.report || "")}
    <hr><small>Report generated by CardioSense Prototype Platform · ${new Date().toLocaleString()}</small>
    <script>window.print();<\/script>
    </body></html>`;
  w.document.write(html);
  w.document.close();
}
function printLiveReport(){ if(lastLiveReportData) printReportWindow(lastLiveReportData); }
function printPageReport(){ if(lastPageReportData) printReportWindow(lastPageReportData); }
function printModalReport(){ if(lastModalReportData) printReportWindow(lastModalReportData); }

// -------------------------------------------------------------
// PATIENT HISTORY & DATA HISTORY ENHANCEMENTS
// -------------------------------------------------------------
async function openPatientHistory(patientId){
  activePatientFilter = patientId;
  const pBanner = document.getElementById("patientFilterBanner");
  const pNameEl = document.getElementById("patientFilterName");
  const pCard = document.getElementById("patientLifetimeCard");

  if (pBanner) pBanner.classList.add("show");
  if (pNameEl) pNameEl.textContent = `Patient ID: ${patientId}`;

  // Fetch patient summary
  try {
    const r = await fetch(`/api/patient/${encodeURIComponent(patientId)}/summary`);
    const d = await r.json();
    if (r.ok && d.ok) {
      if (pNameEl) pNameEl.textContent = `${d.patient.name} (${d.patient.patient_id})`;
      document.getElementById("patientLifetimeId").textContent = `ID: ${d.patient.patient_id} · Age: ${d.patient.age || "--"}`;
      document.getElementById("pStatSessions").textContent = d.stats.total_sessions || 0;
      document.getElementById("pStatAvgBpm").textContent = d.stats.overall_bpm_avg ? `${Number(d.stats.overall_bpm_avg).toFixed(1)} BPM` : "--";
      document.getElementById("pStatFlags").textContent = d.stats.flagged_count || 0;
      const totalSec = Number(d.stats.total_duration_seconds || 0);
      document.getElementById("pStatDuration").textContent = totalSec >= 60 ? `${(totalSec / 60).toFixed(1)} min` : `${totalSec}s`;
      if (pCard) pCard.classList.add("show");
    }
  } catch(e){}

  showPage("sessions", document.querySelectorAll(".nav button")[2]);
}

function clearPatientFilter(){
  activePatientFilter = null;
  document.getElementById("patientFilterBanner")?.classList.remove("show");
  document.getElementById("patientLifetimeCard")?.classList.remove("show");
  loadSessions();
  toast("Patient filter cleared. Showing all recordings.");
}

async function loadSessions(){
  const url = activePatientFilter ? `/api/history?patientId=${encodeURIComponent(activePatientFilter)}` : "/api/history";
  const rows = await (await fetch(url)).json();
  allSessionsCache = rows;
  filterSessionsTable();
}

function filterSessionsTable(){
  const search = (document.getElementById("sessionSearchInput")?.value || "").toLowerCase().trim();
  const statusFilter = document.getElementById("sessionStatusFilter")?.value || "ALL";

  let filtered = allSessionsCache.filter(x => {
    const pName = (x.patient_name || "").toLowerCase();
    const pId = (x.patient_id || "").toLowerCase();
    const sId = String(x.id);
    const matchesSearch = !search || pName.includes(search) || pId.includes(search) || sId.includes(search);

    const cat = x.classification?.category || "NORMAL_SINUS";
    let matchesStatus = true;
    if (statusFilter === "NORMAL") matchesStatus = cat === "NORMAL_SINUS";
    else if (statusFilter === "ARRHYTHMIA") matchesStatus = cat === "ARRHYTHMIA_FLAGGED";
    else if (statusFilter === "BRADYCARDIA") matchesStatus = cat === "BRADYCARDIA";
    else if (statusFilter === "TACHYCARDIA") matchesStatus = cat === "TACHYCARDIA";
    else if (statusFilter === "NOISY") matchesStatus = cat === "POOR_SIGNAL" || cat === "NOISY_SIGNAL";

    return matchesSearch && matchesStatus;
  });

  const countLabel = document.getElementById("sessionCountLabel");
  if (countLabel) countLabel.textContent = `Showing ${filtered.length} of ${allSessionsCache.length} sessions`;

  const body = document.getElementById("sessionsBody");
  if (!body) return;

  body.innerHTML = filtered.map(x => {
    const c = x.classification || {};
    const bClass = c.badge_class || "good";
    const bText = c.badge_text || "NORMAL";
    const bpmAvg = x.bpm_avg != null ? Number(x.bpm_avg).toFixed(1) : "--";
    const bpmRange = (x.bpm_min != null && x.bpm_max != null) ? `${x.bpm_min} - ${x.bpm_max}` : "--";

    return `<tr>
      <td><b>#${x.id}</b></td>
      <td><span style="font-weight:850">${esc(x.patient_name || "--")}</span> <span class="small">(${esc(x.patient_id || "--")})</span></td>
      <td><span class="status-pill ${bClass}"><i></i> ${esc(bText)}</span></td>
      <td>${fmt(x.started_at)}</td>
      <td><b>${bpmAvg}</b> BPM</td>
      <td>${bpmRange}</td>
      <td>${x.sample_count?.toLocaleString() || 0}</td>
      <td>${x.duration_seconds ?? "--"}s</td>
      <td>
        <button class="btn secondary" onclick="viewECG(${x.id})" style="padding:6px 10px;font-size:11px">👁 View</button>
        <button class="btn secondary" onclick="chooseReport(${x.id})" style="padding:6px 10px;font-size:11px">✦ Report</button>
        <button class="btn danger" onclick="deleteSession(${x.id})" style="padding:6px 10px;font-size:11px">Delete</button>
      </td>
    </tr>`;
  }).join("") || '<tr><td colspan="9" class="empty">No matching sessions found.</td></tr>';
}

async function loadVitals(){
  const rows = await (await fetch("/api/vitals")).json();
  const alertsOnly = document.getElementById("chkAlertsOnly")?.checked;
  const filtered = alertsOnly ? rows.filter(r => r.leads_off || r.bpm < 50 || r.bpm > 120) : rows;

  const countLabel = document.getElementById("vitalsCountLabel");
  if (countLabel) countLabel.textContent = `Showing ${filtered.length} of ${rows.length} records`;

  const body = document.getElementById("vitalsBody");
  if (body) {
    body.innerHTML = filtered.slice(0, 300).map(x => {
      const isAlert = x.leads_off || (x.bpm > 0 && (x.bpm < 50 || x.bpm > 120));
      return `<tr style="${isAlert ? 'background:#fff8f8' : ''}">
        <td>${fmt(x.timestamp)}</td>
        <td>${esc(x.patient_id || "--")}</td>
        <td>${x.session_id ? ("#" + x.session_id) : "--"}</td>
        <td style="${(x.bpm > 0 && (x.bpm < 50 || x.bpm > 120)) ? 'color:#dc2626;font-weight:900' : ''}"><b>${x.bpm > 0 ? x.bpm : "--"}</b></td>
        <td><span class="status-pill ${x.leads_off ? 'bad' : 'good'}">${x.leads_off ? 'OFF' : 'ON'}</span></td>
        <td>${x.raw ?? "--"}</td>
        <td>${Number(x.voltage || 0).toFixed(3)} V</td>
      </tr>`;
    }).join("") || '<tr><td colspan="7" class="empty">No vital logs recorded yet.</td></tr>';
  }

  // Interactive Chart.js Rendering
  renderVitalsChart(rows.slice(0, 100).reverse());
}

function renderVitalsChart(data){
  const chartEl = document.getElementById("vitalsChart");
  if (!chartEl || typeof Chart === "undefined") return;

  if (vitalsChartInstance) vitalsChartInstance.destroy();

  const labels = data.map(r => new Date(r.timestamp).toLocaleTimeString());
  const bpmData = data.map(r => r.bpm > 0 ? r.bpm : null);
  const voltData = data.map(r => Number(r.voltage || 0));

  vitalsChartInstance = new Chart(chartEl, {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Heart Rate (BPM)",
          data: bpmData,
          borderColor: "#0b8f87",
          backgroundColor: "rgba(11, 143, 135, 0.08)",
          borderWidth: 2.2,
          pointRadius: 2,
          yAxisID: "yBpm",
          fill: true,
          tension: 0.3
        },
        {
          label: "Signal Voltage (V)",
          data: voltData,
          borderColor: "#3b82f6",
          borderWidth: 1.5,
          borderDash: [4, 4],
          pointRadius: 0,
          yAxisID: "yVolt",
          fill: false,
          tension: 0.2
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { grid: { display: false }, ticks: { maxTicksLimit: 10, font: { size: 10 } } },
        yBpm: {
          type: "linear",
          position: "left",
          min: 40,
          max: 140,
          title: { display: true, text: "BPM", font: { size: 11, weight: "bold" } },
          grid: { color: "rgba(0,0,0,0.05)" }
        },
        yVolt: {
          type: "linear",
          position: "right",
          min: 0,
          max: 3.3,
          title: { display: true, text: "Voltage (V)", font: { size: 11 } },
          grid: { display: false }
        }
      },
      plugins: {
        legend: { position: "top", labels: { boxWidth: 12, font: { size: 11, weight: "bold" } } }
      }
    }
  });
}

// -------------------------------------------------------------
// HISTORY MODAL & WAVEFORM SCRUBBER
// -------------------------------------------------------------
function switchModalTab(tab){
  const tabWave = document.getElementById("tabBtnWave");
  const tabReport = document.getElementById("tabBtnReport");
  const contentWave = document.getElementById("modalTabWaveContent");
  const contentReport = document.getElementById("modalTabReportContent");

  if (tab === "wave") {
    tabWave?.classList.add("active");
    tabReport?.classList.remove("active");
    if (contentWave) contentWave.style.display = "block";
    if (contentReport) contentReport.style.display = "none";
    requestAnimationFrame(() => renderHistoryScrubberView());
  } else {
    tabWave?.classList.remove("active");
    tabReport?.classList.add("active");
    if (contentWave) contentWave.style.display = "none";
    if (contentReport) contentReport.style.display = "block";
    if (selectedSessionId && !lastModalReportData) {
      loadModalReport(selectedSessionId);
    }
  }
}

async function loadModalReport(id){
  const textEl = document.getElementById("modalReportText");
  if (textEl) textEl.textContent = "Loading clinical evaluation…";
  try {
    const s = await (await fetch(`/api/session/${id}`)).json();
    if (s.latest_report) {
      lastModalReportData = { report: s.latest_report.report_text, model: s.latest_report.model, classification: s.classification };
      renderReportCard(lastModalReportData, "modal");
    } else {
      const r = await (await fetch("/api/ai/report", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ sessionId: id }) })).json();
      lastModalReportData = r;
      renderReportCard(r, "modal");
    }
  } catch(e) {
    if (textEl) textEl.textContent = "Could not load report.";
  }
}

function generateReportForCurrentModal(){
  if (selectedSessionId) loadModalReport(selectedSessionId);
}

function formatSessionDuration(d) {
  const duration = Number(d.durationSeconds);
  const sampleRate = Number(d.sampleRateHz) || 0;
  const sampleCount = Number(d.sampleCount) || (d.samples ? d.samples.length : 0);
  if (!isNaN(duration) && duration > 0) {
    return duration >= 60 ? `${(duration / 60).toFixed(1)} min` : `${duration}s`;
  }
  if (sampleRate > 0 && sampleCount > 0) {
    const sec = sampleCount / sampleRate;
    return sec >= 60 ? `${(sec / 60).toFixed(1)} min` : `${sec.toFixed(1)}s`;
  }
  return "Not recorded";
}

function setHistoryZoom(z){
  historyZoom = z;
  document.getElementById("histZoom1")?.classList.toggle("active", z === 1);
  document.getElementById("histZoom2")?.classList.toggle("active", z === 2);
  document.getElementById("histZoom4")?.classList.toggle("active", z === 4);
  historyWindowDuration = 5.0 / z;
  historyShowFull = false;
  document.getElementById("btnHistoryFull")?.classList.remove("active");
  renderHistoryScrubberView();
}

function toggleHistoryFullWave(){
  historyShowFull = !historyShowFull;
  document.getElementById("btnHistoryFull")?.classList.toggle("active", historyShowFull);
  renderHistoryScrubberView();
}

function stepHistoryWindow(dir){
  historyShowFull = false;
  document.getElementById("btnHistoryFull")?.classList.remove("active");
  const totalSec = currentHistorySession?.durationSeconds || ((currentHistorySession?.samples?.length || 0) / (currentHistorySession?.sampleRateHz || 240));
  historyWindowStart = Math.max(0, Math.min(totalSec - historyWindowDuration, historyWindowStart + dir * (historyWindowDuration * 0.75)));

  const slider = document.getElementById("historyRangeSlider");
  if (slider && totalSec > 0) slider.value = String((historyWindowStart / totalSec) * 100);
  renderHistoryScrubberView();
}

function onHistorySlider(val){
  historyShowFull = false;
  document.getElementById("btnHistoryFull")?.classList.remove("active");
  const totalSec = currentHistorySession?.durationSeconds || ((currentHistorySession?.samples?.length || 0) / (currentHistorySession?.sampleRateHz || 240));
  historyWindowStart = (Number(val) / 100) * Math.max(0, totalSec - historyWindowDuration);
  renderHistoryScrubberView();
}

function renderHistoryScrubberView(){
  if (!currentHistorySession || !currentHistorySession.samples) return;
  const samples = currentHistorySession.samples;
  const fs = currentHistorySession.sampleRateHz || 240;
  const totalSec = samples.length / fs;

  if (historyShowFull || samples.length <= 500) {
    document.getElementById("historyWindowLabel").textContent = `0.0s - ${totalSec.toFixed(1)}s (Full)`;
    document.getElementById("historyWaveSub").textContent = `Showing full recording (${samples.length.toLocaleString()} samples)`;
    drawHistoryECG(samples);
  } else {
    const startIdx = Math.max(0, Math.floor(historyWindowStart * fs));
    const endIdx = Math.min(samples.length, Math.floor((historyWindowStart + historyWindowDuration) * fs));
    const slice = samples.slice(startIdx, endIdx);

    const actualStart = (startIdx / fs).toFixed(1);
    const actualEnd = (endIdx / fs).toFixed(1);
    document.getElementById("historyWindowLabel").textContent = `${actualStart}s - ${actualEnd}s`;
    document.getElementById("historyWaveSub").textContent = `Showing high-detail window (${slice.length} samples · ${historyZoom}x zoom)`;
    drawHistoryECG(slice);
  }
}

function drawHistoryECG(values){
  const c = document.getElementById("historyCanvas");
  if (!c) return;
  const cctx = c.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const r = c.getBoundingClientRect();
  if (r.width === 0 || r.height === 0) return;

  c.width = Math.round(r.width * dpr);
  c.height = Math.round(r.height * dpr);
  cctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const w = r.width, h = r.height;
  cctx.clearRect(0, 0, w, h);

  // Background Grid
  cctx.strokeStyle = "rgba(34, 211, 238, 0.08)";
  cctx.lineWidth = 1;
  for (let x = 0; x <= w; x += 20) { cctx.beginPath(); cctx.moveTo(x, 0); cctx.lineTo(x, h); cctx.stroke(); }
  for (let y = 0; y <= h; y += 20) { cctx.beginPath(); cctx.moveTo(0, y); cctx.lineTo(w, y); cctx.stroke(); }
  cctx.strokeStyle = "rgba(34, 211, 238, 0.2)";
  cctx.lineWidth = 1.2;
  for (let x = 0; x <= w; x += 100) { cctx.beginPath(); cctx.moveTo(x, 0); cctx.lineTo(x, h); cctx.stroke(); }
  for (let y = 0; y <= h; y += 100) { cctx.beginPath(); cctx.moveTo(0, y); cctx.lineTo(w, y); cctx.stroke(); }

  if (!values || values.length === 0) {
    cctx.fillStyle = "rgba(155, 185, 205, 0.7)";
    cctx.font = "13px Inter, sans-serif";
    cctx.textAlign = "center";
    cctx.fillText("No ECG samples stored for this session", w / 2, h / 2);
    return;
  }

  let mn = Math.min(...values), mx = Math.max(...values);
  const range = Math.max(1, mx - mn);
  const verticalPad = h * 0.10;
  const usableHeight = h - 2 * verticalPad;

  cctx.save();
  cctx.strokeStyle = "#22d3ee";
  cctx.lineWidth = 2.2;
  cctx.lineJoin = "round";
  cctx.lineCap = "round";
  cctx.shadowColor = "rgba(34, 211, 238, 0.4)";
  cctx.shadowBlur = 5;

  cctx.beginPath();
  const n = values.length;
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * w;
    const norm = (values[i] - mn) / range;
    const y = h - verticalPad - norm * usableHeight;
    if (i === 0) cctx.moveTo(x, y); else cctx.lineTo(x, y);
  }
  cctx.stroke();
  cctx.restore();
}

async function viewECG(id){
  selectedSessionId = id;
  lastModalReportData = null;
  historyWindowStart = 0;
  historyShowFull = false;

  const r = await fetch(`/api/session/${id}/ecg`);
  const d = await r.json();
  if (!r.ok) return toast(d.error || "Could not load session ECG");

  currentHistorySession = d;
  const durationText = formatSessionDuration(d);
  const sampleRate = Number(d.sampleRateHz) || 240;
  const sampleCount = Number(d.sampleCount || (d.samples ? d.samples.length : 0));

  document.getElementById("historyTitle").textContent = `ECG RECORDING #${id}`;
  document.getElementById("historyPatientBadge").textContent = d.patientName || d.patientId || "Patient";
  document.getElementById("historyMeta").innerHTML = `
    <span>${fmt(d.startedAt)}</span>
    <span class="history-meta-dot"></span>
    <span><b>${durationText}</b></span>
    <span class="history-meta-dot"></span>
    <span><b>${sampleCount.toLocaleString()}</b> samples</span>
    <span class="history-meta-dot"></span>
    <span><b>${sampleRate.toFixed(0)} Hz</b></span>
  `;

  document.getElementById("historyKpiBpm").textContent = d.bpmAvg != null ? `${Number(d.bpmAvg).toFixed(1)} BPM` : "--";
  document.getElementById("historyKpiBpmSub").textContent = (d.bpmMin != null && d.bpmMax != null) ? `Min: ${d.bpmMin} · Max: ${d.bpmMax}` : "Average BPM";
  document.getElementById("historyKpiQuality").textContent = d.signalQuality || "Good";
  document.getElementById("historyKpiQualitySub").textContent = d.signalQualityDetail || "Signal check";
  document.getElementById("historyKpiSamples").textContent = sampleCount.toLocaleString();
  document.getElementById("historyKpiSampleRate").textContent = `${sampleRate.toFixed(0)} Hz sampling`;

  // ML section
  const mlRes = String(d.mlResult || "Standard Pattern");
  document.getElementById("historyMlModel").textContent = d.modelVersion || "ecg_model.keras";
  document.getElementById("historyMlResult").textContent = mlRes;
  document.getElementById("historyMlConfidence").textContent = d.mlConfidence != null ? `${(Number(d.mlConfidence) * 100).toFixed(1)}% match` : "--";
  document.getElementById("historyMlRate").textContent = `${sampleRate.toFixed(0)} Hz`;

  // Modal open
  const modal = document.getElementById("historyModal");
  modal.style.display = "flex";
  modal.setAttribute("aria-hidden", "false");
  document.body.style.overflow = "hidden";

  switchModalTab("wave");
}

function closeHistoryViewer(){
  const modal = document.getElementById("historyModal");
  if (modal) modal.style.display = "none";
  document.body.style.overflow = "";
}

function handleHistoryOverlayClick(e){
  if (e.target.id === "historyModal") closeHistoryViewer();
}

document.addEventListener("keydown", e => {
  if (e.key === "Escape" && document.getElementById("historyModal")?.style.display !== "none") {
    closeHistoryViewer();
  }
});

function downloadECGSession(){
  if (!selectedSessionId) return;
  window.location.href = `/api/session/${selectedSessionId}/export.csv`;
}

// -------------------------------------------------------------
// PATIENTS & CHAT ASSISTANT
// -------------------------------------------------------------
function updateAlert(d){
  const box = document.getElementById("mainAlert");
  if (!box) return;
  let msg = "", cls = "good";
  if (!d.deviceOnline) { msg = "ESP32 is offline. Check Wi-Fi and the dashboard target URL."; cls = "warn"; }
  else if (d.leadsOff) { msg = "Electrode contact is not detected. Please verify RA, LA, and RL electrode placement."; cls = "warn"; }
  else if (d.bpm > 0 && (d.bpm < 50 || d.bpm > 120)) { msg = `Notice: Heart rate (${d.bpm} BPM) is outside normal resting thresholds.`; cls = "warn"; }
  else { msg = "ECG telemetry is streaming normally with solid electrode contact."; cls = "good"; }
  box.className = "alert " + cls;
  box.textContent = msg;
}

function toggleAssistant(force){
  const card = document.getElementById("chatbotCard");
  const fab = document.getElementById("assistantFab");
  const shouldOpen = typeof force === "boolean" ? force : !card.classList.contains("open");
  card.classList.toggle("open", shouldOpen);
  fab.classList.toggle("open", shouldOpen);
  card.setAttribute("aria-hidden", String(!shouldOpen));
  fab.querySelector(".fab-icon").textContent = shouldOpen ? "×" : "💬";
  if (shouldOpen) setTimeout(() => document.getElementById("chatInput")?.focus(), 180);
}

function chatQuick(q){ document.getElementById("chatInput").value = q; sendChat(); }

function addChatMessage(role, html){
  const box = document.getElementById("chatMessages");
  const div = document.createElement("div");
  div.className = "chat-msg " + role;
  div.innerHTML = html;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

function escapeChat(t){ return String(t ?? "").replace(/[&<>"']/g, m => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m])); }

function formatChatResponse(t){
  let h = escapeChat(t);
  h = h.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
  h = h.replace(/### (.*?)(<br>|$|\n)/g, "<h3>$1</h3>");
  h = h.replace(/---\s*(<br>|$|\n)/g, "<hr>");
  h = h.replace(/\r?\n/g, "<br>");
  return h;
}

function mapsUrl(q, lat, lon){
  if (typeof lat === "number" && typeof lon === "number") return `https://www.google.com/maps/search/${encodeURIComponent(q)}/@${lat},${lon},14z`;
  return `https://www.google.com/maps/search/${encodeURIComponent(q)}`;
}
function openMapSearch(q, lat = null, lon = null){ window.open(mapsUrl(q, lat, lon), "_blank", "noopener,noreferrer"); }

function findNearby(kind){
  const q = kind === "doctor" ? "cardiologists and doctors near me" : (kind === "hospital" ? "hospitals near me" : "emergency hospital near me");
  if (!navigator.geolocation) { openMapSearch(q); return; }
  navigator.geolocation.getCurrentPosition(
    pos => {
      const lat = pos.coords.latitude, lon = pos.coords.longitude;
      addChatMessage("bot", `Nearby ${escapeChat(kind)} search based on your browser location:<br><a class="chat-link" target="_blank" rel="noopener noreferrer" href="${mapsUrl(q, lat, lon)}">Open in Google Maps ↗</a>`);
      openMapSearch(q, lat, lon);
    },
    () => {
      addChatMessage("bot", `Location permission unavailable. You can search manually:<br><a class="chat-link" target="_blank" rel="noopener noreferrer" href="${mapsUrl(q)}">Search ${escapeChat(kind)} on Google Maps ↗</a>`);
    },
    { enableHighAccuracy: false, timeout: 8000, maximumAge: 300000 }
  );
}

async function sendChat(){
  const input = document.getElementById("chatInput");
  const btn = document.getElementById("chatSendBtn");
  const message = input.value.trim();
  if (!message) return;

  addChatMessage("user", escapeChat(message));
  input.value = "";
  btn.disabled = true; btn.textContent = "…";

  const lower = message.toLowerCase();
  const asksDoctor = /doctor|physician|clinic|cardiologist|specialist/.test(lower);
  const asksHospital = /hospital|emergency|er\b|urgent care/.test(lower);
  const asksNearby = /near me|nearby|close to me|closest|nearest/.test(lower);

  if (asksNearby && (asksDoctor || asksHospital)) {
    btn.disabled = false; btn.textContent = "➤";
    findNearby(asksHospital ? "hospital" : "doctor");
    return;
  }

  try {
    const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message }) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "Assistant request failed");
    addChatMessage("bot", formatChatResponse(d.reply));
  } catch(e) {
    addChatMessage("bot", `I couldn't answer that right now. ${escapeChat(e.message)}`);
  } finally {
    btn.disabled = false; btn.textContent = "➤";
  }
}

async function loadPatient(){
  const d = await (await fetch("/api/patient/current")).json();
  const has = d?.patient_id;
  document.getElementById("patientName").textContent = has ? d.name : "No patient selected";
  document.getElementById("patientId").textContent = "Patient ID: " + (has ? d.patient_id : "--");
  document.getElementById("avatar").textContent = has ? (d.name || "?").trim().charAt(0).toUpperCase() : "?";
  if (has) {
    p_id.value = d.patient_id || ""; p_name.value = d.name || ""; p_age.value = d.age ?? "";
    p_gender.value = d.gender || ""; p_blood.value = d.blood_group || ""; p_contact.value = d.contact || ""; p_notes.value = d.notes || "";
  }
}

async function loadPatients(){
  const rows = await (await fetch("/api/patients")).json();
  const body = document.getElementById("patientsBody");
  if (!body) return;
  body.innerHTML = rows.map(p => `<tr>
    <td><b>${esc(p.patient_id)}</b></td>
    <td>${esc(p.name)}</td>
    <td>${p.age ?? "--"}</td>
    <td>${esc(p.gender || "--")}</td>
    <td>${fmt(p.updated_at)}</td>
    <td>
      <button class="btn secondary" onclick="selectPatient('${js(p.patient_id)}')">Select</button>
      <button class="btn secondary" onclick="openPatientHistory('${js(p.patient_id)}')">History</button>
    </td>
  </tr>`).join("") || '<tr><td colspan="6" class="empty">No patients added yet.</td></tr>';
}

async function selectPatient(id){
  const r = await fetch("/api/patient/select", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ patientId: id }) });
  if (r.ok) {
    await loadPatient();
    loadRecordingConfig();
    toast("Active patient selected");
    // Attempt to load latest report if available
    generateCurrentPatientReport();
  }
}

function newPatient(){
  ["p_id", "p_name", "p_age", "p_blood", "p_contact", "p_notes"].forEach(id => document.getElementById(id).value = "");
  p_gender.value = ""; document.getElementById("saveMsg").textContent = "";
}

async function savePatient(){
  if (!p_id.value.trim() || !p_name.value.trim()) return toast("Patient ID and name are required");
  const payload = { patientId: p_id.value.trim(), name: p_name.value.trim(), age: p_age.value, gender: p_gender.value, bloodGroup: p_blood.value, contact: p_contact.value, notes: p_notes.value };
  const d = await (await fetch("/api/patient", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })).json();
  document.getElementById("saveMsg").textContent = d.ok ? "Saved successfully" : "Save failed";
  await loadPatient(); await loadPatients(); toast(d.ok ? "Patient saved" : "Save failed");
}

async function deleteCurrentPatient(){
  if (!p_id.value.trim()) return toast("Select a patient first");
  if (!confirm("Delete this patient and all linked sessions, vitals and AI reports? This cannot be undone.")) return;
  const r = await fetch("/api/patient/" + encodeURIComponent(p_id.value.trim()), { method: "DELETE" });
  const d = await r.json();
  if (d.ok) { newPatient(); await loadPatient(); await loadPatients(); toast("Patient and linked data deleted"); }
  else toast(d.error || "Delete failed");
}

async function deleteSession(id){
  if (!confirm("Delete this session, its vitals and its AI reports?")) return;
  const r = await fetch("/api/session/" + id, { method: "DELETE" });
  if (r.ok) { toast("Session deleted"); loadSessions(); loadReportSessions(); loadVitals(); }
  else toast("Delete failed");
}

async function loadReportSessions(){
  const rows = await (await fetch("/api/history")).json();
  const body = document.getElementById("reportSessionsBody");
  if (!body) return;
  body.innerHTML = rows.map(x => {
    const c = x.classification || {};
    const mlLabel = x.ml_result || (c.category === "ARRHYTHMIA_FLAGGED" ? "Abnormal" : "Normal");
    const dur = x.duration_seconds != null ? `${x.duration_seconds}s` : "--";
    return `<tr>
      <td><b>#${x.id}</b></td>
      <td><span style="font-weight:700">${esc(x.patient_name || "--")}</span> <span class="small">(${esc(x.patient_id || "--")})</span></td>
      <td>${fmt(x.started_at)}</td>
      <td><span class="status-pill ${c.badge_class || 'good'}"><i></i> ${esc(mlLabel)}</span></td>
      <td><b>${x.bpm_avg == null ? "--" : Number(x.bpm_avg).toFixed(1)}</b> BPM</td>
      <td>${dur}</td>
      <td><button class="btn primary" onclick="chooseReport(${x.id})" style="padding:6px 12px;font-size:11px">Select</button></td>
    </tr>`;
  }).join("") || '<tr><td colspan="7" class="empty">No sessions recorded yet.</td></tr>';
}

async function chooseReport(id){
  selectedSessionId = id;
  showPage("reports", document.querySelectorAll(".nav button")[3]);
  const s = await (await fetch("/api/session/" + id)).json();
  const c = s.classification || {};

  // Header Subtitle Info
  const pName = s.patient_name || "--";
  const pId = s.patient_id || "--";
  if (document.getElementById("reportPatientName")) document.getElementById("reportPatientName").textContent = pName;
  if (document.getElementById("reportPatientId")) document.getElementById("reportPatientId").textContent = pId;
  if (document.getElementById("reportSession")) document.getElementById("reportSession").textContent = "#" + id;
  if (document.getElementById("reportPageModelPill")) document.getElementById("reportPageModelPill").textContent = s.latest_report?.model || "AI SUMMARIZER";
  if (document.getElementById("reportModel")) document.getElementById("reportModel").textContent = s.latest_report?.model || "AI SUMMARIZER";

  // 4 KPI Cards: Average BPM, Recording Duration, ML Result, Signal Quality
  const bpmAvg = s.bpm_avg != null ? `${Number(s.bpm_avg).toFixed(1)} BPM` : "-- BPM";
  const bpmRange = (s.bpm_min != null && s.bpm_max != null) ? `Range: ${s.bpm_min} - ${s.bpm_max} BPM` : "Range: Not captured";
  if (document.getElementById("reportBpm")) document.getElementById("reportBpm").textContent = bpmAvg;
  if (document.getElementById("reportBpmRange")) document.getElementById("reportBpmRange").textContent = bpmRange;

  const durationSec = s.duration_seconds != null ? `${s.duration_seconds}s` : "--";
  const sampleCount = (s.sample_count || 0).toLocaleString();
  if (document.getElementById("reportDuration")) document.getElementById("reportDuration").textContent = durationSec;
  if (document.getElementById("reportSamples")) document.getElementById("reportSamples").textContent = `${sampleCount} samples`;

  const mlRes = s.ml_result || (c.category === "ARRHYTHMIA_FLAGGED" ? "Abnormal Pattern" : "Normal Pattern");
  const mlConf = s.ml_confidence != null ? `${(Number(s.ml_confidence)*100).toFixed(1)}% match` : "Pattern scan";
  if (document.getElementById("reportMlResult")) document.getElementById("reportMlResult").textContent = mlRes;
  if (document.getElementById("reportMlConfidence")) document.getElementById("reportMlConfidence").textContent = mlConf;

  const quality = s.signal_quality || "Good";
  const leadOffPct = `Lead-off: ${Number(s.lead_off_percent || 0).toFixed(1)}%`;
  if (document.getElementById("reportQuality")) document.getElementById("reportQuality").textContent = quality;
  if (document.getElementById("reportLeadoff")) document.getElementById("reportLeadoff").textContent = leadOffPct;

  const textEl = document.getElementById("reportText");
  if (s.latest_report) {
    lastPageReportData = { report: s.latest_report.report_text, model: s.latest_report.model, classification: s.classification };
    if (textEl) {
      textEl.innerHTML = formatChatResponse(s.latest_report.report_text);
      textEl.style.display = "block";
    }
    document.getElementById("reportStatus").className = "alert good";
    document.getElementById("reportStatus").textContent = `Saved AI report loaded (${s.latest_report.model}).`;
  } else {
    if (textEl) textEl.style.display = "none";
    document.getElementById("reportStatus").className = "alert info";
    document.getElementById("reportStatus").textContent = `Ready to generate AI report for Session #${id}.`;
    generateReport();
  }
}

async function generateReport(){
  if (!selectedSessionId) return toast("Select a session first");
  const btn = document.getElementById("generateBtn");
  btn.disabled = true; btn.textContent = "Analyzing…";
  document.getElementById("reportStatus").className = "alert info";
  document.getElementById("reportStatus").textContent = "AI engine is generating a simple-language report…";
  try {
    const r = await fetch("/api/ai/report", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ sessionId: selectedSessionId }) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "AI report failed");
    lastPageReportData = d;
    const textEl = document.getElementById("reportText");
    if (textEl) {
      textEl.innerHTML = formatChatResponse(d.report);
      textEl.style.display = "block";
    }
    if (document.getElementById("reportPageModelPill")) document.getElementById("reportPageModelPill").textContent = d.model || "AI SUMMARIZER";
    if (document.getElementById("reportModel")) document.getElementById("reportModel").textContent = d.model || "AI SUMMARIZER";
    document.getElementById("reportStatus").className = "alert good";
    document.getElementById("reportStatus").textContent = `AI report generated using ${d.model}.`;
    toast("AI report generated successfully");
  } catch(e) {
    document.getElementById("reportStatus").className = "alert bad";
    document.getElementById("reportStatus").textContent = e.message;
  } finally {
    btn.disabled = false; btn.textContent = "✦ Generate AI Report";
  }
}

async function loadLatestReport(){
  if (!selectedSessionId) {
    const rows = await (await fetch("/api/history")).json();
    if (rows.length > 0) chooseReport(rows[0].id);
    else toast("No recorded sessions found");
    return;
  }
  chooseReport(selectedSessionId);
}

async function deleteAllVitals(){
  if (!confirm("Delete all stored vital logs? Patient sessions and recordings will remain intact.")) return;
  const r = await fetch("/api/vitals", { method: "DELETE" });
  if (r.ok) { toast("Vital logs deleted"); loadVitals(); }
  else toast("Delete failed");
}

function fmt(x){ return x ? new Date(x).toLocaleString() : "--"; }
function esc(x){ return String(x ?? "").replace(/[&<>"']/g, m => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m])); }
function js(x){ return String(x).replace(/\\/g, "\\\\").replace(/'/g, "\\'"); }

// Initialize
loadPatient();
loadRecordingConfig();
setTimeout(resizeCanvas, 100);
setTimeout(resizeBpmTrend, 150);
</script>

</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(HTML)


@app.post("/api/ecg")
def receive_ecg():
    global latest, active_session_id, session_started
    global session_bpm_values, session_sample_count
    global recording_locked_until_monitoring_off, session_sample_rate_hz, session_sample_index

    data = request.get_json(silent=True) or {}
    samples = data.get("samples", [])
    if not isinstance(samples, list):
        return jsonify({"ok": False, "error": "samples must be a list"}), 400

    now = utc_now()
    incoming_bpm = safe_int(data.get("bpm"), -1)
    incoming_monitoring = bool(data.get("monitoring", False))
    incoming_leads_off = bool(data.get("leadsOff", True))
    source_rate = float(data.get("sampleRateHz", 0) or 0)
    clean_samples = [max(0, min(4095, safe_int(x, 0))) for x in samples[:5000]]

    with state_lock:
        latest = {
            "samples": clean_samples,
            "bpm": incoming_bpm,
            "leadsOff": incoming_leads_off,
            "monitoring": incoming_monitoring,
            "raw": safe_int(data.get("raw"), 0),
            "voltage": float(data.get("voltage", 0) or 0),
            "lastUpdate": time.time(),
            "deviceOnline": True,
        }

    # Backward compatibility: if the ESP32 itself starts monitoring, create a
    # session when the dashboard has not already started one.
    if incoming_monitoring and active_session_id is None and not recording_locked_until_monitoring_off:
        p = get_current_patient()
        if not p:
            return jsonify({"ok": False, "error": "Select a patient before starting ECG monitoring."}), 400
        con = db()
        cur = con.execute("""
            INSERT INTO sessions(patient_id, started_at, sample_count, duration_seconds, sample_rate_hz)
            VALUES (?, ?, 0, ?, ?)
        """, (p["patient_id"], now, recording_duration_seconds, source_rate or None))
        con.commit(); con.close()
        active_session_id = cur.lastrowid
        session_started = now
        session_bpm_values = []
        session_sample_count = 0
        session_sample_rate_hz = source_rate
        session_sample_index = 0

    if active_session_id is not None:
        con = db()
        try:
            if source_rate > 0:
                session_sample_rate_hz = source_rate
            session_sample_count += len(clean_samples)
            if incoming_bpm > 0:
                session_bpm_values.append(incoming_bpm)
            if session_bpm_values:
                bmin = min(session_bpm_values); bmax = max(session_bpm_values)
                bavg = sum(session_bpm_values) / len(session_bpm_values)
            else:
                bmin = bmax = bavg = None

            session_row = con.execute("SELECT patient_id FROM sessions WHERE id=?", (active_session_id,)).fetchone()
            patient_id = session_row["patient_id"] if session_row else None
            con.execute("""
                UPDATE sessions SET bpm_min=?, bpm_max=?, bpm_avg=?, sample_count=?, sample_rate_hz=? WHERE id=?
            """, (bmin, bmax, bavg, session_sample_count, session_sample_rate_hz or None, active_session_id))

            # Log vitals only when a packet is received; waveform samples are
            # persisted independently of the ESP32 monitoring flag so the
            # dashboard Start button remains the source of session control.
            con.execute("""
                INSERT INTO vitals_log
                (session_id,timestamp,patient_id,bpm,leads_off,monitoring,raw,voltage)
                VALUES (?,?,?,?,?,?,?,?)
            """, (active_session_id, now, patient_id, incoming_bpm, int(incoming_leads_off),
                  int(incoming_monitoring), safe_int(data.get("raw"), 0), float(data.get("voltage", 0) or 0)))

            if clean_samples:
                base_index = session_sample_index
                con.executemany(
                    "INSERT INTO ecg_samples(session_id,sample_index,timestamp,value) VALUES (?,?,?,?)",
                    [(active_session_id, base_index+i, now, value) for i, value in enumerate(clean_samples)]
                )
                session_sample_index += len(clean_samples)
            con.commit()
        finally:
            con.close()

    return jsonify({
        "ok": True,
        "sessionId": active_session_id,
        "receivedSamples": len(clean_samples),
        "totalSessionSamples": session_sample_count,
        "sampleRateHz": session_sample_rate_hz or None,
    })


@app.get("/api/live")
def live():
    with state_lock:
        d = dict(latest)
        d["samples"] = list(latest["samples"])
        d["activeSessionId"] = active_session_id
        d["sessionEndsAt"] = (datetime.fromisoformat(session_started) + timedelta(seconds=recording_duration_seconds)).isoformat() if active_session_id and session_started else None
        d["recordingDurationSeconds"] = recording_duration_seconds
        d["recordingActive"] = active_session_id is not None
        patient = get_current_patient()
        d["patientId"] = patient.get("patient_id") if patient else None
        if d["lastUpdate"] is None or time.time() - d["lastUpdate"] > 3:
            d["deviceOnline"] = False
    return jsonify(d)


@app.post("/api/recording/start")
def start_recording():
    global active_session_id, session_started, session_bpm_values, session_sample_count
    global recording_locked_until_monitoring_off, session_sample_rate_hz, session_sample_index
    if active_session_id is not None:
        return jsonify({"ok": False, "error": "A recording is already active.", "sessionId": active_session_id}), 409
    patient = get_current_patient()
    if not patient:
        return jsonify({"ok": False, "error": "Select or create a patient before starting a recording."}), 400
    now = utc_now()
    con = db()
    cur = con.execute("""
        INSERT INTO sessions(patient_id, started_at, sample_count, duration_seconds)
        VALUES (?, ?, 0, ?)
    """, (patient["patient_id"], now, recording_duration_seconds))
    con.commit(); con.close()
    active_session_id = cur.lastrowid
    session_started = now
    session_bpm_values = []
    session_sample_count = 0
    session_sample_rate_hz = 0
    session_sample_index = 0
    recording_locked_until_monitoring_off = False
    return jsonify({"ok": True, "sessionId": active_session_id, "patientId": patient["patient_id"], "startedAt": now, "durationSeconds": recording_duration_seconds})


@app.post("/api/recording/stop")
def stop_recording():
    if active_session_id is None:
        return jsonify({"ok": False, "error": "No active recording."}), 409
    result = close_active_session_if_needed(reason="manual_stop")
    return jsonify({"ok": True, **(result or {})})


@app.get("/api/recording/config")
def recording_config():
    return jsonify({"durationSeconds": recording_duration_seconds})


@app.post("/api/recording/config")
def set_recording_config():
    global recording_duration_seconds
    data = request.get_json(silent=True) or {}
    seconds = safe_int(data.get("durationSeconds"), 120)
    if seconds not in (30, 60, 120, 300):
        return jsonify({"ok": False, "error": "Duration must be 30, 60, 120 or 300 seconds."}), 400
    if active_session_id is not None:
        return jsonify({"ok": False, "error": "Cannot change duration during an active recording."}), 409
    recording_duration_seconds = seconds
    return jsonify({"ok": True, "durationSeconds": seconds})


@app.get("/api/session/<int:session_id>/ecg")
def session_ecg(session_id):
    con = db()
    session = con.execute("""
        SELECT s.*, p.name AS patient_name
        FROM sessions s LEFT JOIN patients p ON p.patient_id=s.patient_id
        WHERE s.id=?
    """, (session_id,)).fetchone()
    if not session:
        con.close()
        return jsonify({"error": "Session not found"}), 404
    rows = con.execute("""
        SELECT sample_index,value FROM ecg_samples
        WHERE session_id=? ORDER BY sample_index
    """, (session_id,)).fetchall()
    con.close()
    return jsonify({
        "sessionId": session_id,
        "patientId": session["patient_id"],
        "patientName": session["patient_name"],
        "startedAt": session["started_at"],
        "endedAt": session["ended_at"],
        "durationSeconds": session["duration_seconds"],
        "sampleRateHz": session["sample_rate_hz"],
        "sampleCount": session["sample_count"],
        "bpmMin": session["bpm_min"],
        "bpmAvg": session["bpm_avg"],
        "bpmMax": session["bpm_max"],
        "signalQuality": session["signal_quality"],
        "signalQualityDetail": session["signal_quality_detail"],
        "leadOffPercent": session["lead_off_percent"],
        "clippedPercent": session["clipped_percent"],
        "mlResult": session["ml_result"],
        "mlConfidence": session["ml_confidence"],
        "mlWindows": session["ml_windows"],
        "mlAbnormalWindows": session["ml_abnormal_windows"],
        "modelVersion": session["model_version"],
        "samples": [r["value"] for r in rows]
    })


@app.get("/api/ai/status")
def ai_status():
    return jsonify({
        "configured": bool(GROQ_API_KEY),
        "dotenv_file": str(ENV_FILE),
        "dotenv_exists": ENV_FILE.exists(),
        "model": GROQ_MODEL,
        "groq_package": Groq is not None,
    })


@app.get("/api/patient/current")
def current_patient():
    return jsonify(get_current_patient() or {})


@app.post("/api/patient/select")
def select_patient():
    global current_patient_id
    if active_session_id is not None:
        return jsonify({"ok": False, "error": "Patient cannot be changed during an active recording."}), 409
    data = request.get_json(silent=True) or {}
    pid = str(data.get("patientId", "")).strip()
    con = db()
    exists = con.execute("SELECT patient_id FROM patients WHERE patient_id=?", (pid,)).fetchone()
    con.close()
    if not exists:
        return jsonify({"ok": False, "error": "Patient not found"}), 404
    current_patient_id = pid
    return jsonify({"ok": True})


@app.get("/api/patients")
def patients():
    con = db()
    rows = con.execute(
        "SELECT * FROM patients ORDER BY updated_at DESC"
    ).fetchall()
    con.close()
    return jsonify([dict(r) for r in rows])


@app.post("/api/patient")
def set_patient():
    global current_patient_id
    if active_session_id is not None:
        return jsonify({"ok": False, "error": "Patient records cannot be changed during an active recording."}), 409
    data = request.get_json(silent=True) or {}
    pid = str(data.get("patientId", "")).strip()
    name = str(data.get("name", "")).strip()
    if not pid or not name:
        return jsonify({"ok": False, "error": "Patient ID and name are required"}), 400

    now = utc_now()
    con = db()
    con.execute("""
        INSERT INTO patients
        (patient_id,name,age,gender,blood_group,contact,notes,created_at,updated_at)
        VALUES (?,?,?,?,?,?,?,?,?)
        ON CONFLICT(patient_id) DO UPDATE SET
          name=excluded.name, age=excluded.age, gender=excluded.gender,
          blood_group=excluded.blood_group, contact=excluded.contact,
          notes=excluded.notes, updated_at=excluded.updated_at
    """, (
        pid, name, safe_int(data.get("age")), str(data.get("gender", "")),
        str(data.get("bloodGroup", "")), str(data.get("contact", "")),
        str(data.get("notes", "")), now, now
    ))
    con.commit()
    con.close()
    current_patient_id = pid
    return jsonify({"ok": True})


@app.delete("/api/patient/<path:patient_id>")
def delete_patient(patient_id):
    global current_patient_id
    if active_session_id is not None:
        active = get_session(active_session_id)
        if active and active.get("patient_id") == patient_id:
            return jsonify({"ok": False, "error": "Stop the active recording before deleting its patient."}), 409
    # Explicit child deletion keeps this safe even when the database was
    # created by the original dashboard without foreign-key constraints.
    con = db()
    con.execute("DELETE FROM ai_reports WHERE patient_id=?", (patient_id,))
    con.execute("DELETE FROM vitals_log WHERE patient_id=?", (patient_id,))
    con.execute("DELETE FROM ecg_samples WHERE session_id IN (SELECT id FROM sessions WHERE patient_id=?)", (patient_id,))
    con.execute("DELETE FROM sessions WHERE patient_id=?", (patient_id,))
    cur = con.execute("DELETE FROM patients WHERE patient_id=?", (patient_id,))
    con.commit()
    con.close()
    if current_patient_id == patient_id:
        current_patient_id = None
    return jsonify({"ok": True, "deleted": cur.rowcount > 0})


@app.get("/api/history")
def history():
    patient_id = request.args.get("patientId", "").strip()
    con = db()
    if patient_id:
        rows = con.execute("""
            SELECT s.*, p.name AS patient_name
            FROM sessions s
            LEFT JOIN patients p ON p.patient_id=s.patient_id
            WHERE s.patient_id=?
            ORDER BY s.id DESC LIMIT 200
        """, (patient_id,)).fetchall()
    else:
        rows = con.execute("""
            SELECT s.*, p.name AS patient_name
            FROM sessions s
            LEFT JOIN patients p ON p.patient_id=s.patient_id
            ORDER BY s.id DESC LIMIT 200
        """).fetchall()
    con.close()
    session_list = []
    for r in rows:
        d = dict(r)
        d["classification"] = evaluate_session_clinical_findings(d)
        session_list.append(d)
    return jsonify(session_list)


@app.get("/api/session/<int:session_id>")
def session_detail(session_id):
    con = db()
    row = con.execute("""
        SELECT s.*, p.name AS patient_name
        FROM sessions s LEFT JOIN patients p ON p.patient_id=s.patient_id
        WHERE s.id=?
    """, (session_id,)).fetchone()
    report = con.execute("""
        SELECT model,report_text,created_at FROM ai_reports
        WHERE session_id=? ORDER BY id DESC LIMIT 1
    """, (session_id,)).fetchone()
    con.close()
    if not row:
        return jsonify({"error": "Session not found"}), 404
    result = dict(row)
    result["latest_report"] = dict(report) if report else None
    result["classification"] = evaluate_session_clinical_findings(result)
    return jsonify(result)


@app.get("/api/patient/<path:patient_id>/summary")
def patient_summary(patient_id):
    con = db()
    patient = con.execute("SELECT * FROM patients WHERE patient_id=?", (patient_id,)).fetchone()
    if not patient:
        con.close()
        return jsonify({"error": "Patient not found"}), 404
    stats = con.execute("""
        SELECT COUNT(*) AS total_sessions,
               AVG(bpm_avg) AS overall_bpm_avg,
               MIN(bpm_min) AS overall_bpm_min,
               MAX(bpm_max) AS overall_bpm_max,
               SUM(CASE WHEN ml_result LIKE '%Abnormal%' THEN 1 ELSE 0 END) AS flagged_count,
               COALESCE(SUM(duration_seconds), 0) AS total_duration_seconds
        FROM sessions WHERE patient_id=?
    """, (patient_id,)).fetchone()
    con.close()
    return jsonify({
        "ok": True,
        "patient": dict(patient),
        "stats": dict(stats) if stats else {}
    })


@app.delete("/api/session/<int:session_id>")
def delete_session(session_id):
    global active_session_id
    if active_session_id == session_id:
        close_active_session_if_needed()
    con = db()
    # Explicitly remove dependent data for compatibility with old databases.
    con.execute("DELETE FROM ai_reports WHERE session_id=?", (session_id,))
    con.execute("DELETE FROM vitals_log WHERE session_id=?", (session_id,))
    con.execute("DELETE FROM ecg_samples WHERE session_id=?", (session_id,))
    cur = con.execute("DELETE FROM sessions WHERE id=?", (session_id,))
    con.commit()
    con.close()
    return jsonify({"ok": cur.rowcount > 0})


@app.get("/api/vitals")
def vitals():
    con = db()
    rows = con.execute("""
        SELECT timestamp,patient_id,session_id,bpm,leads_off,monitoring,raw,voltage
        FROM vitals_log ORDER BY id DESC LIMIT 500
    """).fetchall()
    con.close()
    return jsonify([dict(r) for r in rows])


@app.delete("/api/vitals")
def delete_vitals():
    con = db()
    con.execute("DELETE FROM vitals_log")
    con.commit()
    con.close()
    return jsonify({"ok": True})


@app.get("/api/export.csv")
def export_csv():
    con = db()
    rows = con.execute("""
        SELECT timestamp,patient_id,session_id,bpm,leads_off,
               monitoring,raw,voltage
        FROM vitals_log ORDER BY id DESC LIMIT 10000
    """).fetchall()
    con.close()

    s = io.StringIO()
    w = csv.writer(s)
    w.writerow([
        "Timestamp","Patient ID","Session ID","BPM","Leads Off",
        "Monitoring","Raw ADC","Voltage"
    ])
    for r in rows:
        w.writerow(list(r))

    return Response(
        s.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=ecg_vitals_log.csv"}
    )


@app.get("/api/session/<int:session_id>/export.csv")
def export_session_ecg_csv(session_id):
    con = db()
    session = con.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
    if not session:
        con.close()
        return jsonify({"error": "Session not found"}), 404
    rows = con.execute("""
        SELECT sample_index, timestamp, value FROM ecg_samples
        WHERE session_id=? ORDER BY sample_index
    """, (session_id,)).fetchall()
    con.close()

    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(["Sample Index", "Timestamp", "ADC Value", "Voltage (V)"])
    for r in rows:
        volt = round((r["value"] / 4095.0) * 3.3, 4) if r["value"] is not None else 0.0
        w.writerow([r["sample_index"], r["timestamp"], r["value"], volt])

    return Response(
        s.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=ecg_session_{session_id}.csv"}
    )


def evaluate_session_clinical_findings(session, stats=None):
    if stats is None:
        stats = {}

    bpm_avg = session.get("bpm_avg")
    bpm_min = session.get("bpm_min")
    bpm_max = session.get("bpm_max")
    lead_off_pct = session.get("lead_off_percent") or 0.0
    clipped_pct = session.get("clipped_percent") or 0.0
    quality = session.get("signal_quality") or "Good"
    ml_result = str(session.get("ml_result") or "Not run").strip()
    ml_conf = session.get("ml_confidence")
    ml_windows = session.get("ml_windows") or 0
    ml_abnormal = session.get("ml_abnormal_windows") or 0
    duration = session.get("duration_seconds")
    sample_count = session.get("sample_count") or 0

    try:
        bpm_avg_val = round(float(bpm_avg), 1) if bpm_avg is not None else None
    except (ValueError, TypeError):
        bpm_avg_val = None

    try:
        bpm_min_val = int(bpm_min) if bpm_min is not None else None
    except (ValueError, TypeError):
        bpm_min_val = None

    try:
        bpm_max_val = int(bpm_max) if bpm_max is not None else None
    except (ValueError, TypeError):
        bpm_max_val = None

    bpm_spread = (bpm_max_val - bpm_min_val) if (bpm_min_val is not None and bpm_max_val is not None) else 0
    abnormal_ratio = (ml_abnormal / ml_windows) if ml_windows > 0 else 0.0
    is_ml_abnormal = ("abnormal" in ml_result.lower()) or (ml_windows >= 4 and abnormal_ratio >= 0.35)

    if sample_count == 0 or quality == "No signal" or float(lead_off_pct) >= 35.0:
        category = "POOR_SIGNAL"
        badge_text = "POOR SIGNAL / SENSOR DETACHED"
        badge_class = "bad"
        bpm_status_label = "Unreliable due to lead disconnection"
        rhythm_status_label = "Electrode contact lost"
        summary_one_liner = "The ECG electrodes became detached or experienced signal loss during monitoring. Re-attach the RA, LA, and RL pads securely and record again."
    elif float(lead_off_pct) >= 15.0 or float(clipped_pct) >= 25.0:
        category = "NOISY_SIGNAL"
        badge_text = "HIGH NOISE / LOOSE CONTACT"
        badge_class = "warn"
        bpm_status_label = f"Recorded average: {bpm_avg_val} BPM (noisy)" if bpm_avg_val else "Recorded average: Signal too noisy to calculate"
        rhythm_status_label = "Signal distorted by movement or electrode motion"
        summary_one_liner = "Recording completed, but significant muscle movement or electrode motion caused signal distortion. Re-test while resting quietly."
    elif is_ml_abnormal:
        category = "ARRHYTHMIA_FLAGGED"
        badge_text = "IRREGULAR RHYTHM / SUSPECTED ARRHYTHMIA"
        badge_class = "bad"
        bpm_status_label = f"Average: {bpm_avg_val} BPM (Irregular windows detected)" if bpm_avg_val else "Irregular windows detected"
        rhythm_status_label = f"Irregular wave pattern flagged in {ml_abnormal} of {ml_windows} segments"
        summary_one_liner = f"The automated pattern scanner flagged irregular ECG segments ({ml_abnormal} of {ml_windows} windows). While average heart rate was {f'{bpm_avg_val} BPM' if bpm_avg_val else 'recorded'}, the electrical rhythm varied from standard normal sinus patterns."
    elif bpm_avg_val is not None and bpm_avg_val < 60:
        category = "BRADYCARDIA"
        badge_text = "LOW HEART RATE (BRADYCARDIA)"
        badge_class = "warn"
        bpm_status_label = f"Low resting rate: {bpm_avg_val} BPM (Normal: 60-100 BPM)"
        rhythm_status_label = "Steady but slow resting pulse"
        summary_one_liner = f"Your recorded average heart rate of {bpm_avg_val} BPM is below the typical 60–100 BPM resting range. This is often normal in athletes or during deep rest, but should be monitored if accompanied by fatigue or dizziness."
    elif bpm_avg_val is not None and bpm_avg_val > 100:
        category = "TACHYCARDIA"
        badge_text = "ELEVATED HEART RATE (TACHYCARDIA)"
        badge_class = "warn"
        bpm_status_label = f"Elevated resting rate: {bpm_avg_val} BPM (Normal: 60-100 BPM)"
        rhythm_status_label = "Rapid cardiac rhythm"
        summary_one_liner = f"Your recorded average heart rate of {bpm_avg_val} BPM is above the typical resting range (60–100 BPM). Stress, caffeine, physical activity, or dehydration can elevate resting heart rate."
    elif bpm_spread >= 40 and (bpm_min_val is not None and bpm_min_val < 50 or bpm_max_val is not None and bpm_max_val > 120):
        category = "HIGH_VARIABILITY"
        badge_text = "NOTABLE RHYTHM VARIATION"
        badge_class = "warn"
        bpm_status_label = f"Average: {bpm_avg_val or '--'} BPM (Wide variation: {bpm_min_val} to {bpm_max_val} BPM)"
        rhythm_status_label = f"High variance ({bpm_spread} BPM swing)"
        summary_one_liner = f"Your heart rate fluctuated significantly from {bpm_min_val} to {bpm_max_val} BPM across the recording session."
    else:
        category = "NORMAL_SINUS"
        badge_text = "NORMAL HEART RATE & REGULAR RHYTHM"
        badge_class = "good"
        bpm_status_label = f"Healthy resting rate: {bpm_avg_val} BPM (Normal: 60-100 BPM)" if bpm_avg_val else "Stable rhythm within normal physiological limits"
        rhythm_status_label = "Steady, regular rhythm within normal physiological limits"
        summary_one_liner = f"Your heart was beating at a healthy average of {bpm_avg_val} BPM with consistent rhythm. The automated pattern scanner detected standard normal sinus patterns." if bpm_avg_val else "Recording completed with stable rhythm. The automated pattern scanner detected standard normal sinus patterns across recorded segments."

    return {
        "category": category,
        "badge_text": badge_text,
        "badge_class": badge_class,
        "bpm_avg": bpm_avg_val,
        "bpm_min": bpm_min_val,
        "bpm_max": bpm_max_val,
        "bpm_spread": bpm_spread,
        "bpm_status_label": bpm_status_label,
        "rhythm_status_label": rhythm_status_label,
        "summary_one_liner": summary_one_liner,
        "ml_result": ml_result,
        "ml_confidence": ml_conf,
        "ml_windows": ml_windows,
        "ml_abnormal_windows": ml_abnormal,
        "signal_quality": quality,
        "lead_off_percent": lead_off_pct,
        "clipped_percent": clipped_pct,
        "duration_seconds": duration,
        "sample_count": sample_count
    }


def get_patient_session_history(patient_id, session_id):
    if not patient_id:
        return {
            "has_history": False,
            "prior_count": 0,
            "text": "This is an unassigned recording; no prior patient history exists on file."
        }
    con = db()
    row = con.execute("""
        SELECT
            COUNT(*) AS prior_count,
            AVG(bpm_avg) AS prior_bpm_avg,
            SUM(CASE WHEN ml_abnormal_windows > 0 OR ml_result LIKE '%abnormal%' THEN 1 ELSE 0 END) AS prior_flagged
        FROM sessions
        WHERE patient_id=? AND id < ?
    """, (patient_id, session_id)).fetchone()
    con.close()
    if not row or int(row["prior_count"] or 0) == 0:
        return {
            "has_history": False,
            "prior_count": 0,
            "text": "This is the patient's first recorded baseline ECG session; no previous history exists on file."
        }
    cnt = int(row["prior_count"])
    bpm = f"{float(row['prior_bpm_avg']):.1f} BPM" if row["prior_bpm_avg"] is not None else "unrecorded BPM"
    flagged = int(row["prior_flagged"] or 0)
    return {
        "has_history": True,
        "prior_count": cnt,
        "prior_bpm_avg": row["prior_bpm_avg"],
        "prior_flagged": flagged,
        "text": f"Patient has {cnt} previous recorded session(s) on file with a historic average of {bpm} ({flagged} flagged session(s))."
    }


def generate_plain_language_report(session, stats, findings, history_info=None):
    if history_info is None:
        history_info = get_patient_session_history(session.get("patient_id"), session.get("id"))

    duration = findings.get("duration_seconds") or 120
    sample_count = findings.get("sample_count") or 0
    bpm_avg = findings.get("bpm_avg")
    bpm_min = findings.get("bpm_min")
    bpm_max = findings.get("bpm_max")
    bpm_spread = findings.get("bpm_spread", 0)
    ml_result = findings.get("ml_result") or "Normal-pattern dominant"
    ml_conf = findings.get("ml_confidence")
    ml_windows = findings.get("ml_windows", 0)
    ml_abnormal = findings.get("ml_abnormal_windows", 0)
    lead_off_pct = float(findings.get("lead_off_percent") or 0.0)
    clipped_pct = float(findings.get("clipped_percent") or 0.0)
    quality = findings.get("signal_quality") or "Good"
    cat = findings.get("category", "NORMAL_SINUS")
    history_text = history_info.get("text", "First recorded session.")

    conf_str = f"{float(ml_conf)*100:.1f}%" if ml_conf is not None else "N/A"
    bpm_avg_str = f"{bpm_avg:.1f} BPM" if bpm_avg is not None else "Not captured"
    bpm_range_str = f"{bpm_min} to {bpm_max} BPM (Spread: {bpm_spread} BPM)" if (bpm_min is not None and bpm_max is not None) else "Not captured"

    # 1. Build the personalized 80-150 word AI-Generated Summary paragraph answering:
    # What happened? What does it mean? Should the patient be concerned? What should the patient do next?
    if quality == "Poor" or lead_off_pct >= 30.0:
        what_happened = f"During this {duration}-second recording, significant electrode disconnection ({lead_off_pct:.1f}% lead-off time) occurred, preventing continuous ECG recording."
        what_means = "In simple terms, loose skin contact interrupted the electrical recording, so a reliable heart rate or rhythm screening could not be calculated."
        concern = "This is a technical recording issue rather than evidence of a cardiac problem, but it means this test cannot be used for clinical screening."
        next_steps = "Please clean the skin, firmly attach the Right Arm, Left Arm, and Right Leg electrode pads, and record a new session while sitting quietly. Seek emergency medical care immediately if you experience chest pain, severe breathlessness, or dizziness."
        recs = [
            "Clean electrode sites with an alcohol wipe and ensure the skin is completely dry before pad application.",
            "Verify all three lead wires (RA, LA, RL) are firmly connected and remain seated without moving during recording.",
            "If you experience any chest pain, tightness, shortness of breath, or dizziness, seek emergency medical care immediately."
        ]
    elif bpm_avg is None:
        what_happened = f"During this {duration}-second recording, {sample_count:,} ECG samples were collected with {quality.lower()} signal quality, but numerical heart rate telemetry was not recorded."
        what_means = "In simple terms, electrical wave data was stored successfully, but average pulse measurements were not captured during this specific session."
        concern = "There is no cause for alarm, as missing pulse values reflect recording timing rather than an abnormal heart rhythm."
        next_steps = "We recommend taking a fresh 2-minute recording while remaining relaxed and still to capture full heart rate telemetry. Consult a doctor if you experience physical symptoms such as palpitations, chest discomfort, or lightheadedness."
        recs = [
            "Record a new 2-minute session to capture complete heart rate metrics and rhythm trends.",
            "Ensure the ESP32 monitor is streaming continuously before clicking Start Recording.",
            "If you experience acute symptoms like chest pain, fainting, or breathlessness, seek emergency medical care immediately."
        ]
    elif cat == "ARRHYTHMIA_FLAGGED":
        what_happened = f"During this {duration}-second recording, your heart beat at an average of {bpm_avg:.1f} BPM ({bpm_range_str}), and the automated neural network flagged irregular wave patterns in {ml_abnormal} of {ml_windows} analyzed segments."
        what_means = "In simple terms, several of your heart's electrical wave shapes differed from standard baseline beat patterns in the screening model."
        concern = "While these variations do not prove a heart disease—movement, breathing, and benign ectopic beats can cause variations—irregular patterns should be reviewed."
        next_steps = "Rest quietly, check your electrode pad placement, and repeat the recording. We recommend sharing this report with a doctor for professional review, and seeking emergency care immediately if you feel chest tightness, palpitations, fainting, or difficulty breathing."
        recs = [
            "Take another test while sitting relaxed with hands resting flat to confirm the rhythm.",
            "Share this recording report with your physician or cardiologist for clinical ECG evaluation.",
            "If you feel severe chest pain, shortness of breath, fainting, or sudden racing, seek emergency medical attention immediately."
        ]
    elif cat == "BRADYCARDIA":
        what_happened = f"During this {duration}-second recording, your heart beat at an average of {bpm_avg:.1f} BPM ({bpm_range_str}), with standard normal wave shapes detected by the pattern scanner."
        what_means = "In simple terms, your pulse was slower than the typical adult resting range of 60 to 100 BPM."
        concern = "A slower resting pulse is often completely normal in athletic individuals or during deep rest, but it warrants attention if accompanied by fatigue or lightheadedness."
        next_steps = "Rest comfortably, stay hydrated, and repeat the test later in the day. If you feel dizzy, unusually tired, or faint, consult a healthcare provider."
        recs = [
            "Repeat the recording later while fully rested to monitor resting pulse trends.",
            "Discuss with a doctor if you take medications that lower heart rate or if slow rates cause dizziness.",
            "Seek emergency care immediately if accompanied by chest pain, fainting, or severe shortness of breath."
        ]
    elif cat == "TACHYCARDIA":
        what_happened = f"During this {duration}-second recording, your heart beat at an elevated average of {bpm_avg:.1f} BPM ({bpm_range_str}), while the pattern scanner detected standard wave shapes."
        what_means = "In simple terms, your heart was beating faster than the typical adult resting range of 60 to 100 BPM."
        concern = "Temporary elevations are common from everyday factors like stress, caffeine, excitement, or recent movement, but persistent resting elevations should be checked."
        next_steps = "Sit down, drink a glass of water, take slow deep breaths for five minutes, and repeat the recording once relaxed. Consult a physician if your resting rate remains elevated without obvious cause."
        recs = [
            "Rest in a quiet room for 5-10 minutes, drink water, and take another test while calm.",
            "Avoid stimulants such as caffeine, energy drinks, nicotine, and intense exertion before testing.",
            "Seek urgent medical care if high heart rate is accompanied by chest pain, dizziness, or breathlessness."
        ]
    elif cat == "HIGH_VARIABILITY":
        what_happened = f"During this {duration}-second recording, your heart rate averaged {bpm_avg:.1f} BPM with noticeable swings from {bpm_min} to {bpm_max} BPM (spread: {bpm_spread} BPM)."
        what_means = "In simple terms, your pulse speed fluctuated across the recording session rather than remaining at a constant pace."
        concern = "Heart rate variability frequently occurs with posture changes, deep breathing, or sensor movement, though wide swings at complete rest should be monitored."
        next_steps = "Take another test while sitting still and breathing at a natural, steady pace. If wide fluctuations continue at complete rest without movement, discuss them with your doctor."
        recs = [
            "Re-record while sitting still with arms supported to minimize motion-induced rate swings.",
            "Keep a log of test times and whether swings occur after caffeine, stress, or posture changes.",
            "Seek emergency medical evaluation if sudden rate jumps accompany chest pain, breathlessness, or faintness."
        ]
    else: # NORMAL_SINUS
        what_happened = f"During this {duration}-second recording, your heart beat at a healthy average of {bpm_avg:.1f} BPM ({bpm_range_str}), with standard normal sinus patterns detected across all {ml_windows} analyzed segments."
        what_means = "In simple terms, your heart rhythm was steady and regular, falling comfortably within the normal adult resting range of 60 to 100 BPM."
        concern = f"This screening is reassuring, and solid electrode contact ({lead_off_pct:.1f}% lead-off) makes the recording reliable. However, an automated screening test does not replace a comprehensive clinical examination."
        next_steps = "You can continue your normal daily routine and periodic monitoring. Always seek immediate emergency medical care if you experience chest pain, breathlessness, or fainting."
        recs = [
            "Continue regular daily physical activities, healthy hydration, and routine checkups.",
            "Record periodic checks to maintain an accurate baseline of your normal resting rhythm.",
            "If you ever develop chest discomfort, shortness of breath, palpitations, or dizziness, seek medical care right away."
        ]

    summary_paragraph = f"{what_happened} {what_means} {concern} {next_steps}"
    recs_md = "\n".join(f"- {r}" for r in recs)

    report_md = f"""### 📋 AI-Generated Summary
{summary_paragraph}

---

### 🔍 Observations
- **Measured Heart Rate:** {bpm_avg_str} (Range: {bpm_range_str}). {findings['bpm_status_label']}.
- **Machine Learning Screening:** {ml_result} ({ml_abnormal} flagged segment(s) across {ml_windows} analyzed windows, match score: {conf_str}).
- **Signal Quality & Contact:** Technical quality rated as **{quality}** (Electrode lead-off: {lead_off_pct:.1f}%, ADC clipping: {clipped_pct:.1f}%).
- **Patient History Context:** {history_text}

---

### 🩺 Recommendations
{recs_md}

---
*Illustrative-Data Disclaimer: This report summarizes prototype IoT sensor data and AI screening results in simple language for educational and personal monitoring purposes. It does not provide a definitive medical diagnosis or replace consultation with a qualified medical professional.*"""

    return report_md


def build_ai_prompt(session, stats, findings, history_info):
    duration = session.get("duration_seconds")
    bpm_min = findings.get("bpm_min")
    bpm_avg = findings.get("bpm_avg")
    bpm_max = findings.get("bpm_max")
    quality = findings.get("signal_quality") or "Good"
    ml_result = findings.get("ml_result") or "Not run"
    ml_conf = findings.get("ml_confidence")
    ml_windows = findings.get("ml_windows") or 0
    ml_abnormal = findings.get("ml_abnormal_windows") or 0
    lead_off_pct = float(findings.get("lead_off_percent") or 0.0)
    clipped_pct = float(findings.get("clipped_percent") or 0.0)
    sample_count = findings.get("sample_count") or 0
    patient_name = session.get("patient_name") or "Patient"
    patient_id = session.get("patient_id") or "--"
    history_text = history_info.get("text", "No prior history.")

    conf_str = f"{float(ml_conf)*100:.1f}%" if ml_conf else "N/A"
    bpm_str = f"{bpm_avg:.1f} BPM" if bpm_avg is not None else "Not captured during this session"
    range_str = f"{bpm_min} to {bpm_max} BPM (spread: {findings.get('bpm_spread', 0)} BPM)" if (bpm_min and bpm_max) else "Not captured"

    return f"""
You are the Clinical Reporting Assistant for the CardioSense Intelligent IoT ECG Monitoring System.
Write a clear, personalized, professional ECG report in simple, natural English that an ordinary person without medical training can easily understand.

ACTUAL MEASURED DATA (Use strictly these facts—never invent values or guess):
- Patient: {patient_name} (ID: {patient_id})
- Test Duration: {duration or '--'} seconds, Samples: {sample_count:,}
- Recorded Heart Rate: Average: {bpm_str}, Range: {range_str}
- Heart Rate Interpretation: {findings['bpm_status_label']}
- Machine Learning Pattern Screening: {ml_result} (Abnormal segments: {ml_abnormal} of {ml_windows} windows, Confidence: {conf_str})
- Electrode Contact & Signal Quality: {quality} (Lead-off time: {lead_off_pct:.1f}%, Clipping: {clipped_pct:.1f}%)
- Patient History Context: {history_text}
- Clinical Classification: {findings['badge_text']}

REPORT STRUCTURE (You MUST generate EXACTLY these 4 sections in Markdown):

### 📋 AI-Generated Summary
Write a single, coherent, readable paragraph (approx. 80–150 words) that addresses:
1. What happened? Explain the actual recorded heart rate and screening outcome.
2. What does it mean? Explain the result in everyday language without unnecessary medical jargon.
3. Should the patient be concerned? Explain what the result does and does not establish, considering signal quality and findings.
4. What should the patient do next? Give appropriate, calm guidance tailored to the actual results.

---

### 🔍 Observations
Provide 4 concise factual bullet points:
- **Measured Heart Rate:** State average BPM, min/max range, and whether the rate was within typical resting limits (60–100 BPM) or unrecorded.
- **Machine Learning Screening:** State the neural network model result, total windows analyzed, and how many segments were flagged.
- **Signal Quality & Contact:** State the electrode connection quality rating and lead-off percentage.
- **Patient History Context:** Summarize previous session history or note that this is the first recorded baseline.

---

### 🩺 Recommendations
Provide 2-3 practical, calm, actionable bullet points:
- Advise appropriate everyday next steps (e.g. resting re-test, proper electrode placement, staying hydrated).
- Advise sharing this report with a doctor if irregular rhythms or persistent high/low heart rates were detected.
- State clearly: If you experience urgent symptoms such as chest pain, chest pressure, severe breathlessness, dizziness, or fainting, seek emergency medical care immediately regardless of screening results.

---
*Illustrative-Data Disclaimer: This report summarizes prototype IoT sensor telemetry and automated neural network screening for educational and personal monitoring purposes. It does not provide a medical diagnosis or replace consultation with a qualified physician.*

RULES & CONSTRAINTS:
- Do NOT invent numbers, symptoms, diseases, or medical histories.
- Clearly distinguish recorded hardware measurements from automated machine learning pattern predictions.
- Never claim a normal result proves the heart is 100% healthy.
- Never identify a specific medical disease unless validated.
- If signal quality is Poor or leads detached, explain clearly that the test is technically limited and needs a clean re-test.
- Keep the summary paragraph strictly between 80 and 150 words.
"""


def generate_groq_report(session_id):
    session = get_session(session_id)
    if not session:
        raise ValueError("Session not found.")

    con = db()
    stats = con.execute("""
        SELECT
          COUNT(*) AS rows,
          COALESCE(SUM(leads_off),0) AS lead_off_rows,
          COALESCE(SUM(CASE WHEN bpm < 50 OR bpm > 120 THEN 1 ELSE 0 END),0)
             AS out_of_range_rows
        FROM vitals_log WHERE session_id=?
    """, (session_id,)).fetchone()
    con.close()
    stats_dict = dict(stats) if stats else {}

    findings = evaluate_session_clinical_findings(session, stats_dict)
    history_info = get_patient_session_history(session.get("patient_id"), session_id)
    local_report = generate_plain_language_report(session, stats_dict, findings, history_info)

    if Groq is not None and GROQ_API_KEY:
        candidate_models = [
            GROQ_MODEL,
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768"
        ]
        candidate_models = list(dict.fromkeys([m for m in candidate_models if m]))
        prompt = build_ai_prompt(session, stats_dict, findings, history_info)
        try:
            client = Groq(api_key=GROQ_API_KEY)
            for model_name in candidate_models:
                try:
                    completion = client.chat.completions.create(
                        model=model_name,
                        temperature=0.2,
                        max_tokens=850,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are the clinical reporting assistant for CardioSense ECG. "
                                    "Your goal is to explain recorded test results in real, factual, "
                                    "compassionate, and simple language that anyone can understand. "
                                    "State the actual result clearly first and keep the summary short (80-150 words)."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                    )
                    content = completion.choices[0].message.content.strip()
                    if content:
                        return content, model_name, findings
                except Exception as exc:
                    print(f"[Groq model {model_name} failed]: {exc}")
                    continue
        except Exception as exc:
            print(f"[Groq client error]: {exc}")

    return local_report, "Local Clinical AI Engine", findings


@app.post("/api/ai/current-report")
def ai_current_report():
    target_session_id = active_session_id

    # If no recording is actively in progress, look for latest session for active patient or overall
    if target_session_id is None:
        con = db()
        p = get_current_patient()
        if p and p.get("patient_id"):
            row = con.execute(
                "SELECT id FROM sessions WHERE patient_id=? ORDER BY id DESC LIMIT 1",
                (p["patient_id"],)
            ).fetchone()
            if row:
                target_session_id = row["id"]
        if target_session_id is None:
            row = con.execute("SELECT id FROM sessions ORDER BY id DESC LIMIT 1").fetchone()
            if row:
                target_session_id = row["id"]
        con.close()

    if target_session_id is None:
        return jsonify({
            "ok": False,
            "error": "No recorded ECG sessions found. Click 'Start Recording' on the live monitor to record a session."
        }), 400

    try:
        report, model_name, findings = generate_groq_report(target_session_id)
        session = get_session(target_session_id)
        now = utc_now()

        con = db()
        con.execute("""
            INSERT INTO ai_reports(session_id,patient_id,model,report_text,created_at)
            VALUES (?,?,?,?,?)
        """, (
            target_session_id, session.get("patient_id"), model_name, report, now
        ))
        con.commit()
        con.close()

        return jsonify({
            "ok": True,
            "sessionId": target_session_id,
            "patientId": session.get("patient_id"),
            "patientName": session.get("patient_name"),
            "report": report,
            "model": model_name,
            "classification": findings
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.post("/api/chat")
def ai_chat():
    if Groq is None:
        return jsonify({"error": "Groq package is not installed. Run: pip install -r requirements.txt"}), 500
    if not GROQ_API_KEY:
        return jsonify({"error": f"GROQ_API_KEY is not configured in {ENV_FILE}"}), 500

    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()
    if not message:
        return jsonify({"error": "Message is required"}), 400
    if len(message) > 1000:
        return jsonify({"error": "Please keep the question under 1000 characters."}), 400

    system_prompt = """
You are CardioSense Assistant inside an educational IoT ECG monitoring dashboard.

Your job:
- Answer basic questions about ECG, BPM, electrodes, signal quality, monitoring,
  and general health-monitoring concepts in simple language.
- Keep answers concise and understandable for a non-medical user.
- Explain that this dashboard is a prototype and does not provide a medical diagnosis.
- Never diagnose a disease from BPM, ECG values, symptoms, or a dashboard screenshot.
- Never tell the user to start, stop, change, or dose a medication.
- If a user describes severe or emergency symptoms such as chest pain, severe
  breathing difficulty, fainting, severe weakness, or similar urgent symptoms,
  advise seeking emergency medical care immediately rather than attempting
  diagnosis through the chatbot.
- Do not invent doctors, hospitals, addresses, phone numbers, prices, reviews,
  availability, or other local business information. Nearby-place requests are
  handled separately by the dashboard using a map search.
- Do not claim that an ECG is clinically normal or abnormal from this prototype data.
"""
    try:
        client = Groq(api_key=GROQ_API_KEY)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            temperature=0.2,
            max_tokens=500,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message},
            ],
        )
        reply = completion.choices[0].message.content.strip()
        return jsonify({"ok": True, "reply": reply, "model": GROQ_MODEL})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.post("/api/ai/report")
def ai_report():
    data = request.get_json(silent=True) or {}
    session_id = safe_int(data.get("sessionId"))
    if not session_id:
        return jsonify({"error": "sessionId is required"}), 400

    try:
        report, model_name, findings = generate_groq_report(session_id)
        session = get_session(session_id)
        now = utc_now()
        con = db()
        con.execute("""
            INSERT INTO ai_reports(session_id,patient_id,model,report_text,created_at)
            VALUES (?,?,?,?,?)
        """, (
            session_id, session.get("patient_id"), model_name, report, now
        ))
        con.commit()
        con.close()
        return jsonify({
            "ok": True,
            "report": report,
            "model": model_name,
            "classification": findings
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


if __name__ == "__main__":
    threading.Thread(target=recording_watchdog, daemon=True, name="recording-watchdog").start()
    print("==============================================")
    print(" CardioSense — Intelligent ECG Dashboard")
    print(" Open: http://127.0.0.1:5001")
    print(" ESP32: http://<PC-LAN-IP>:5001/api/ecg")
    print(" .env file:", ENV_FILE)
    print(" .env exists:", ENV_FILE.exists())
    print(" Groq:", "configured" if GROQ_API_KEY else "NOT CONFIGURED")
    print(" Groq model:", GROQ_MODEL)
    if not GROQ_API_KEY:
        print(" WARNING: Add GROQ_API_KEY=... to", ENV_FILE)
    print("==============================================")
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
