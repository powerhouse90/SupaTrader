"""
Historical Data Bootstrapper for Hyperliquid & Binance Markets
Fetches multi-week high-resolution historical candle data directly into D:\SupaTrader_Data.
"""

import json
import time
import urllib.request
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from src.collectors.config import GLOBAL_CONFIG, CollectorConfig


class HistoricalBootstrapper:
    """
    Downloads historical high-resolution bars across target symbols directly into Parquet partitions.
    """
    def __init__(self, config: CollectorConfig = GLOBAL_CONFIG):
        self.config = config
        self.info_url = config.hl_mainnet_info_url
        self.train_dir = config.storage_root / "processed" / "training"
        self.train_dir.mkdir(parents=True, exist_ok=True)

    def fetch_hyperliquid_candles(
        self,
        symbol: str,
        interval: str = "5m",
        lookback_days: int = 30
    ) -> pd.DataFrame:
        """
        Fetches historical candles for symbol across lookback_days via Hyperliquid Info API.
        """
        now_ms = int(time.time() * 1000)
        start_ms = now_ms - (lookback_days * 24 * 3600 * 1000)
        
        payload = json.dumps({
            "type": "candleSnapshot",
            "req": {
                "coin": symbol.upper(),
                "interval": interval,
                "startTime": start_ms,
                "endTime": now_ms
            }
        }).encode('utf-8')
        
        req = urllib.request.Request(self.info_url, data=payload, headers={'Content-Type': 'application/json', 'User-Agent': 'SupaTrader/1.0'})
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
            
        if not data:
            return pd.DataFrame()
            
        records = []
        for c in data:
            records.append({
                "timestamp_open": int(c.get("t")),
                "timestamp_close": int(c.get("T")),
                "symbol": symbol.upper(),
                "open": float(c.get("o")),
                "high": float(c.get("h")),
                "low": float(c.get("l")),
                "close": float(c.get("c")),
                "volume": float(c.get("v")),
                "dollar_volume": float(c.get("v")) * float(c.get("c")),
                "tick_count": int(c.get("n", 0))
            })
            
        df = pd.DataFrame(records).sort_values("timestamp_open").reset_index(drop=True)
        df["datetime"] = pd.to_datetime(df["timestamp_open"], unit="ms")
        df.set_index("datetime", inplace=True)
        return df

    def bootstrap_dataset(
        self,
        symbols: List[str] = ["BTC", "ETH", "SOL"],
        interval: str = "5m",
        lookback_days: int = 30
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetches and persists historical datasets for all symbols to Parquet on D: drive.
        """
        results = {}
        for s in symbols:
            df = self.fetch_hyperliquid_candles(s, interval=interval, lookback_days=lookback_days)
            if not df.empty:
                out_path = self.train_dir / f"{s}_{interval}_{lookback_days}d.parquet"
                df.to_parquet(out_path, compression="zstd")
                results[s] = df
        return results