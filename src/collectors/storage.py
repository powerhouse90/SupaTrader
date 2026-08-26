"""
High-Performance Parquet Stream Storage Engine
"""

import asyncio
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from src.collectors.config import GLOBAL_CONFIG, CollectorConfig


class AsyncParquetWriter:
    """
    Thread-safe asynchronous buffer writer.
    Accumulates records in memory and flushes atomically to Parquet files.
    """
    def __init__(
        self,
        category: str,
        symbol: str,
        config: CollectorConfig = GLOBAL_CONFIG,
        compression: str = "zstd"
    ):
        self.category = category
        self.symbol = symbol
        self.config = config
        self.compression = compression
        self.buffer: List[Dict[str, Any]] = []
        self.lock = asyncio.Lock()
        self.last_flush_time = time.time()

        if category == "trades":
            self.base_dir = config.get_trade_path("hyperliquid", symbol)
        elif category == "l2_book":
            self.base_dir = config.get_l2_book_path("hyperliquid", symbol)
        elif category == "liquidations":
            self.base_dir = config.get_liquidation_path("hyperliquid")
        elif "bars" in category:
            self.base_dir = config.get_processed_bars_path(category, symbol)
        else:
            self.base_dir = config.storage_root / "raw" / "hyperliquid" / category / symbol
            self.base_dir.mkdir(parents=True, exist_ok=True)

    async def add_record(self, record: Dict[str, Any]):
        """Adds a single record to the write buffer."""
        async with self.lock:
            self.buffer.append(record)
            if len(self.buffer) >= self.config.batch_flush_size or (time.time() - self.last_flush_time) >= self.config.batch_flush_seconds:
                await self._flush_unlocked()

    async def add_records(self, records: List[Dict[str, Any]]):
        """Adds a batch of records to the write buffer."""
        async with self.lock:
            self.buffer.extend(records)
            if len(self.buffer) >= self.config.batch_flush_size or (time.time() - self.last_flush_time) >= self.config.batch_flush_seconds:
                await self._flush_unlocked()

    async def flush(self):
        """Explicit manual flush."""
        async with self.lock:
            await self._flush_unlocked()

    async def _flush_unlocked(self):
        """Internal flush execution (must be called with lock held)."""
        if not self.buffer:
            self.last_flush_time = time.time()
            return

        to_write = self.buffer
        self.buffer = []
        self.last_flush_time = time.time()

        # Write synchronously in background thread to not block the asyncio event loop
        await asyncio.to_thread(self._write_parquet_sync, to_write)

    def _write_parquet_sync(self, records: List[Dict[str, Any]]):
        if not records:
            return

        df = pd.DataFrame(records)
        now = datetime.utcnow()
        partition_dir = self.base_dir / f"year={now.year}" / f"month={now.month:02d}" / f"day={now.day:02d}"
        partition_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{self.category}_{self.symbol}_{now.strftime('%H%M%S')}_{int(time.time()*1000)%1000}.parquet"
        file_path = partition_dir / filename

        table = pa.Table.from_pandas(df)
        pq.write_table(table, file_path, compression=self.compression)