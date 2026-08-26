"""
DuckDB Analytical Query Engine over Parquet Partitions on D:\
"""

import duckdb
import pandas as pd
from pathlib import Path
from typing import Optional, List
from src.collectors.config import GLOBAL_CONFIG, CollectorConfig


class DataLakeQueryEngine:
    """
    Sub-second SQL query engine querying Parquet shards directly from disk without RAM bottlenecks.
    """
    def __init__(self, config: CollectorConfig = GLOBAL_CONFIG):
        self.config = config
        self.con = duckdb.connect(database=':memory:')

    def query_trades(
        self,
        symbol: str,
        start_ts: Optional[int] = None,
        end_ts: Optional[int] = None,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """Queries historical trade ticks for a given symbol."""
        trade_glob = str(self.config.get_trade_path("hyperliquid", symbol) / "**" / "*.parquet").replace("\\", "/")
        
        where_clauses = []
        if start_ts is not None:
            where_clauses.append(f"timestamp >= {start_ts}")
        if end_ts is not None:
            where_clauses.append(f"timestamp <= {end_ts}")
            
        where_stmt = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        limit_stmt = f"LIMIT {limit}" if limit is not None else ""
        
        sql = f"""
            SELECT * FROM read_parquet('{trade_glob}')
            {where_stmt}
            ORDER BY timestamp ASC
            {limit_stmt}
        """
        try:
            return self.con.execute(sql).df()
        except Exception as e:
            return pd.DataFrame()

    def query_dollar_bars(
        self,
        symbol: str,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """Queries generated Dollar Bars for a given symbol."""
        bar_glob = str(self.config.get_processed_bars_path("dollar_bars", symbol) / "**" / "*.parquet").replace("\\", "/")
        limit_stmt = f"LIMIT {limit}" if limit is not None else ""
        
        sql = f"""
            SELECT * FROM read_parquet('{bar_glob}')
            ORDER BY timestamp_open ASC
            {limit_stmt}
        """
        try:
            return self.con.execute(sql).df()
        except Exception as e:
            return pd.DataFrame()

    def execute_custom_sql(self, sql: str) -> pd.DataFrame:
        """Executes arbitrary DuckDB SQL queries."""
        return self.con.execute(sql).df()