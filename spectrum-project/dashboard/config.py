"""dashboard/config.py - Dashboard configuration."""
import os

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")
APP_NAME = "SpectrumAI"
APP_VERSION = "2.0.0"

# Color palette (matches CSS variables)
COLORS = {
    "normal":  "#00d4ff",
    "jamming": "#ff4757",
    "drone":   "#ffa502",
    "primary": "#6c63ff",
    "success": "#2ed573",
    "bg":      "#0a0e1a",
    "card":    "#111827",
}

# Chart theme
PLOTLY_TEMPLATE = "plotly_dark"
