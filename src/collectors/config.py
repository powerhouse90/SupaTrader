"""
Configuration for Hyperliquid & Polymarket Real-Time Collectors & Storage
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class CollectorConfig:
    # Storage Directory (Dedicated Local Disk D:\)
    storage_root: Path = Path(r"D:\SupaTrader_Data")
    
    # Capital & Sizing for Micro-Bankroll ($50 - $100 Account)
    default_capital: float = 50.0
    min_order_notional_usd: float = 10.0
    max_order_notional_usd: float = 15.0
    
    # Hyperliquid API Endpoints
    hl_mainnet_ws: str = "wss://api.hyperliquid.xyz/ws"
    hl_testnet_ws: str = "wss://api.hyperliquid-testnet.xyz/ws"
    hl_mainnet_ws_url: str = "wss://api.hyperliquid.xyz/ws"
    hl_testnet_ws_url: str = "wss://api.hyperliquid-testnet.xyz/ws"
    hl_mainnet_info_url: str = "https://api.hyperliquid.xyz/info"
    
    # Polymarket API Endpoints
    poly_clob_ws: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    poly_gamma_api: str = "https://gamma-api.polymarket.com/markets"
    polymarket_ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    polymarket_gamma_api_url: str = "https://gamma-api.polymarket.com/markets"
    
    # Streaming Ingestion Buffers
    batch_flush_size: int = 2000
    batch_flush_seconds: float = 5.0
    parquet_buffer_size: int = 2000
    parquet_flush_interval_sec: float = 5.0
    
    # Real-Time Bar Generation Thresholds
    dollar_bar_threshold: float = 25000.0  # $25k Dollar Bar
    runs_bar_threshold: float = 0.50       # Runs Bar imbalance

    def get_trade_path(self, venue: str, symbol: str) -> Path:
        p = self.storage_root / "raw" / venue / "trades" / f"symbol={symbol.upper()}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_l2_book_path(self, venue: str, symbol: str) -> Path:
        p = self.storage_root / "raw" / venue / "l2_book" / f"symbol={symbol.upper()}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_liquidation_path(self, venue: str) -> Path:
        p = self.storage_root / "raw" / venue / "liquidations"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_processed_bars_path(self, bar_type: str, symbol: str) -> Path:
        p = self.storage_root / "processed" / "bars" / bar_type / f"symbol={symbol.upper()}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_bars_path(self, bar_type: str, symbol: str) -> Path:
        return self.get_processed_bars_path(bar_type, symbol)


GLOBAL_CONFIG = CollectorConfig()