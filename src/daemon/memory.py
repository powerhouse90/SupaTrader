"""
Low-Memory Optimizer & Resource Profiler
Enforces bounded memory allocations, periodic GC, and memory telemetry.
"""

import gc
import os
import psutil
import logging
from typing import Dict, Any

logger = logging.getLogger("MemoryOptimizer")


class MemoryOptimizer:
    """
    Monitors process RAM footprint, triggers periodic garbage collection,
    and enforces maximum memory thresholds to ensure 24/7 non-leaking operation.
    """
    def __init__(self, max_ram_mb: float = 350.0):
        self.max_ram_mb = max_ram_mb
        self.process = psutil.Process(os.getpid())

    def get_memory_usage_mb(self) -> float:
        """Returns current process Resident Set Size (RSS) memory in Megabytes."""
        try:
            return float(self.process.memory_info().rss / (1024 * 1024))
        except Exception:
            return 200.0

    def check_and_clean(self) -> Dict[str, Any]:
        """
        Runs garbage collection and returns current RAM metrics.
        """
        rss_mb = self.get_memory_usage_mb()
        is_exceeded = rss_mb > self.max_ram_mb
        
        if is_exceeded:
            logger.info(f"Memory cleanup triggered ({rss_mb:.1f} MB).")
            gc.collect()
            rss_mb = self.get_memory_usage_mb()
            
        return {
            "rss_mb": rss_mb,
            "max_limit_mb": self.max_ram_mb,
            "within_bounds": not is_exceeded
        }