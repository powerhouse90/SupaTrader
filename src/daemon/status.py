"""
Lightweight Status & Heartbeat Reporter
Writes a local JSON heartbeat file so the user can inspect system health instantly.
"""

import json
import time
from pathlib import Path
from typing import Dict, Any
from src.collectors.config import GLOBAL_CONFIG


class DaemonStatusReporter:
    def __init__(self, status_file: Path = GLOBAL_CONFIG.storage_root / "status.json"):
        self.status_file = status_file
        self.start_time = time.time()

    def update_status(
        self,
        ram_mb: float,
        connected_symbols: list,
        orders_executed: int,
        peak_equity: float,
        is_halted: bool
    ):
        uptime_seconds = int(time.time() - self.start_time)
        payload = {
            "timestamp": int(time.time()),
            "uptime_seconds": uptime_seconds,
            "uptime_human": f"{uptime_seconds // 3600}h {(uptime_seconds % 3600) // 60}m {uptime_seconds % 60}s",
            "ram_usage_mb": round(ram_mb, 2),
            "storage_directory": str(GLOBAL_CONFIG.storage_root),
            "connected_symbols": connected_symbols,
            "orders_executed": orders_executed,
            "peak_equity": round(peak_equity, 2),
            "risk_guardian_halted": is_halted,
            "status": "HEALTHY" if not is_halted else "HALTED"
        }
        try:
            self.status_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.status_file, "w") as f:
                json.dump(payload, f, indent=2)
        except Exception:
            pass

    def read_status(self) -> Dict[str, Any]:
        if not self.status_file.exists():
            return {"status": "NOT_RUNNING", "message": "Service heartbeat file not found."}
        try:
            with open(self.status_file, "r") as f:
                return json.load(f)
        except Exception as e:
            return {"status": "ERROR", "message": str(e)}