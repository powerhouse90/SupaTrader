"""
SupaTrader Lightweight CLI Status Inspector
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.daemon.status import DaemonStatusReporter


def display_status():
    reporter = DaemonStatusReporter()
    data = reporter.read_status()

    print("=" * 60)
    print("           SUPATRADER LIVE SYSTEM STATUS")
    print("=" * 60)
    
    if data.get("status") == "NOT_RUNNING":
        print("  [!] Status: NOT RUNNING")
        print("  To launch background service: python src/daemon/service.py")
        print("=" * 60)
        return

    status_str = "[HEALTHY]" if data.get("status") == "HEALTHY" else f"[{data.get('status')}]"
    print(f"  Status:             {status_str}")
    print(f"  Uptime:             {data.get('uptime_human')}")
    print(f"  RAM Usage:          {data.get('ram_usage_mb')} MB (Target < 200 MB)")
    print(f"  Storage Path:       {data.get('storage_directory')}")
    print(f"  Monitored Symbols:  {', '.join(data.get('connected_symbols', []))}")
    print(f"  Orders Executed:    {data.get('orders_executed')}")
    print(f"  Peak Capital:       ")
    circuit_str = "[HALTED]" if data.get("risk_guardian_halted") else "[ACTIVE]"
    print(f"  Circuit Breaker:    {circuit_str}")
    print("=" * 60)


if __name__ == "__main__":
    display_status()