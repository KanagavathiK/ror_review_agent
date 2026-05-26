import os
from dotenv import load_dotenv

load_dotenv()

DASHBOARD_BASE_URL: str = os.getenv("DASHBOARD_BASE_URL", "http://10.2.151.181:3002")

# GitHub Copilot / GitHub Models API
GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "")
COPILOT_BASE_URL: str = os.getenv("COPILOT_BASE_URL", "https://models.inference.ai.azure.com")
COPILOT_MODEL: str = os.getenv("COPILOT_MODEL", "gpt-4o")

STREAM: str = os.getenv("STREAM", "Teamforge")
DEGRADATION_THRESHOLD_PCT: float = float(os.getenv("DEGRADATION_THRESHOLD_PCT", "10.0"))
TREND_LIMIT: int = int(os.getenv("TREND_LIMIT", "15"))
REQUEST_TIMEOUT: int = int(os.getenv("REQUEST_TIMEOUT", "30"))
