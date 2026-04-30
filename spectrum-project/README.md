# 📡 SpectrumAI — RF Anomaly Detection System

> **AI-Powered RF Spectrum Monitoring & Threat Detection**  
> ITC Egypt · Defense Systems · v2.0

---

## 🏗 Architecture

```
SDR Hardware → Signal Processing → STFT/Spectrogram → AI Model (EfficientNet)
       ↓                                                        ↓
  FastAPI Backend ←────────────────── Prediction Result ────────┘
       ↓              ↓                    ↓
  SQLite DB      WebSocket           Alert Manager
       ↓              ↓              (Email/WhatsApp/Sound)
  Streamlit ←─── Live Stream
  Dashboard
       ↓
  AI Agent Chat (Ollama + RAG)
```

---

## 📁 Project Structure

```
spectrum-project/
├── api/                    FastAPI backend
│   ├── main.py             App entry point + lifespan
│   ├── routes.py           All REST endpoints
│   ├── websocket.py        Real-time WebSocket
│   ├── middleware.py       Logging + rate limiting
│   ├── dependencies.py     JWT injection
│   └── config.py           Settings (pydantic-settings)
│
├── ai_model/               TensorFlow/Keras model
│   ├── best_model.keras    ← From your archive (19MB)
│   ├── model_loader.py     Singleton loader
│   └── predictor.py        Inference wrapper
│
├── signal_processing/      DSP pipeline
│   ├── stft.py             Short-Time Fourier Transform
│   ├── spectrogram.py      IQ → 224×224 RGB image
│   ├── signal_generator.py Synthetic test signals
│   ├── filters.py          DSP filters
│   └── iq_processor.py     IQ sample processing
│
├── ai_agent/               LLM + RAG agent
│   ├── agent.py            Orchestrator (Ollama + fallback)
│   └── report_generator.py AI report generation
│
├── database/               SQLite + SQLAlchemy
│   ├── models.py           Table schemas
│   ├── crud.py             All CRUD operations
│   ├── encrypted_fields.py Fernet field encryption
│   └── db_manager.py       Connection management
│
├── alerts/                 Multi-channel alerting
│   ├── alert_manager.py    Alert orchestrator
│   ├── email_alert.py      SMTP email
│   ├── whatsapp_alert.py   Twilio WhatsApp
│   └── sound_alert.py      Terminal bell
│
├── security/               Auth & encryption
│   ├── auth.py             JWT + bcrypt
│   └── encryption.py       Fernet utilities
│
├── dashboard/              Streamlit 9-page SaaS UI
│   ├── app.py              Entry + auth gate
│   ├── api_client.py       HTTP client
│   ├── pages/              9 pages
│   └── assets/             CSS (dark SaaS theme)
│
├── utils/
│   ├── logger.py           Structured rotating logger
│   └── helpers.py          Utility functions
│
├── docker-compose.yml      Multi-service orchestration
├── Dockerfile.api          API container
├── Dockerfile.dashboard    Dashboard container
├── spectrum.db             SQLite database ← From archive
└── .env.template           Environment config template
```

---

## 🚀 Quick Start

### Option 1: Docker (Recommended)

```bash
# Clone / extract the project
cd spectrum-project

# Copy and configure environment
cp .env.template .env
# Edit .env with your secrets

# Start all services
docker-compose up -d

# Pull Ollama model (for AI agent)
docker exec spectrum_ollama ollama pull mistral

# Access:
# Dashboard → http://localhost:8501
# API Docs  → http://localhost:8000/docs
# Login: admin / admin123
```

### Option 2: Local Development

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r api/requirements.txt
pip install -r dashboard/requirements.txt

# Start API
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Start Dashboard (new terminal)
streamlit run dashboard/app.py --server.port 8501
```

---

## 🔐 Authentication

| Default Account | Value |
|---|---|
| Username | `admin` |
| Password | `admin123` |
| Role | Admin |

**JWT Flow:**
1. `POST /api/v1/auth/login` → returns `access_token` + `refresh_token`
2. Add to all requests: `Authorization: Bearer <access_token>`
3. Refresh: `POST /api/v1/auth/refresh`

---

## 📡 Key API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/auth/login` | Authenticate, get JWT |
| GET  | `/api/v1/auth/me` | Current user info |
| POST | `/api/v1/predict` | Classify spectrogram image |
| POST | `/api/v1/predict/signal` | Generate + classify signal |
| POST | `/api/v1/signal` | IQ → spectrogram |
| GET  | `/api/v1/history` | Signal history |
| GET  | `/api/v1/history/stats` | Aggregated stats |
| GET  | `/api/v1/alerts` | Alert log |
| POST | `/api/v1/agent/chat` | AI agent chat |
| GET  | `/api/v1/agent/report` | Generate threat report |
| GET  | `/api/v1/settings` | System settings |
| PUT  | `/api/v1/settings/{key}` | Update setting (Admin) |
| WS   | `/ws/realtime` | Live prediction stream |

---

## 🎛 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Home | KPI cards, signal distribution, recent alerts |
| 📡 Real-Time | Live scan with spectrogram display |
| 📊 Analytics | Trends, heatmaps, confidence timelines |
| 📋 History | Paginated signal log with export |
| 🚨 Alerts Log | All triggered alerts |
| 📄 Reports | AI-generated threat intelligence reports |
| 💻 System Monitor | Health, logs, settings editor |
| 🤖 AI Agent | Chat with SpectrumAI (Ollama/RAG) |
| 🗺️ Live Map | Geographic signal heatmap (Cairo, Egypt) |

---

## 🤖 AI Agent

The agent uses Ollama (local LLM) with rule-based fallback:

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh
ollama serve
ollama pull mistral
```

If Ollama is offline, the agent uses intelligent rule-based responses covering jamming, drone, and status queries.

---

## 🔔 Alerts Configuration

Set in `.env`:

```bash
# Email (SMTP/Gmail)
SMTP_USER=your@gmail.com
SMTP_PASS=app-specific-password
ALERT_EMAIL=security@yourorg.com

# WhatsApp (Twilio sandbox)
TWILIO_SID=ACxxxxx
TWILIO_TOKEN=xxxxxxx
TWILIO_WHATSAPP_TO=+201xxxxxxxxx
```

---

## 📊 AI Model

- **Architecture**: EfficientNet-B0
- **Input**: 224×224×3 RGB spectrogram
- **Output**: 3 classes — Normal, Jamming, Drone
- **File**: `ai_model/best_model.keras` (19MB)
- **Pipeline**: IQ samples → STFT → log-power → bilinear resize → normalize → predict

---

## 🛡 Security Features

- **JWT Authentication**: HS256 signed tokens, access + refresh
- **Role-Based Access**: Admin / Operator
- **Field Encryption**: Fernet AES-128 for `alerts.location` and `reports.content`
- **Password Hashing**: bcrypt with cost factor 12
- **Rate Limiting**: 200 req/min per IP (configurable)
- **CORS**: Configurable allowed origins
- **Rotating Logs**: 10MB per file, 5 backups

---

## 📝 Logging

Logs are written to `logs/`:
- `logs/app.log` — combined application log
- `logs/api_main.log` — API server log
- `logs/dashboard_api_client.log` — dashboard log

View logs: `tail -f logs/app.log`

---

*Built for ITC Egypt · Spectrum Defense Systems*
