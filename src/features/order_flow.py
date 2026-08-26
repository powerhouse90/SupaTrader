"""
Order Flow Imbalance (OFI), Micro-Price & Book Depth Skew (Trades, Quotes & Prices, Ch 3, 4, 11)
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional


def compute_micro_price(
    bid_p: pd.Series,
    ask_p: pd.Series,
    bid_v: pd.Series,
    ask_v: pd.Series
) -> Tuple[pd.Series, pd.Series]:
    """
    Computes volume-weighted Micro-Price and Micro-Price Drift (P_micro - Mid).
    P_micro = (bid_v * ask_p + ask_v * bid_p) / (bid_v + ask_v)
    """
    total_v = bid_v + ask_v
    mid = (bid_p + ask_p) / 2.0
    
    with np.errstate(divide='ignore', invalid='ignore'):
        micro_p = np.where(total_v > 0, (bid_v * ask_p + ask_v * bid_p) / total_v, mid)
        
    micro_p = pd.Series(micro_p, index=bid_p.index)
    drift = micro_p - mid
    return micro_p, drift


def compute_book_skew(
    bid_v: pd.Series,
    ask_v: pd.Series
) -> pd.Series:
    """
    Computes top-of-book depth imbalance skew in [-1, 1].
    Skew = (bid_v - ask_v) / (bid_v + ask_v)
    """
    total_v = bid_v + ask_v
    with np.errstate(divide='ignore', invalid='ignore'):
        skew = np.where(total_v > 0, (bid_v - ask_v) / total_v, 0.0)
    return pd.Series(skew, index=bid_v.index)


def compute_level1_ofi(
    bid_p: pd.Series,
    bid_v: pd.Series,
    ask_p: pd.Series,
    ask_v: pd.Series
) -> pd.Series:
    """
    Computes Level-1 Order Flow Imbalance (Cont-Kukanov-Stoikov / Bouchaud Ch 11).
    
    e_b = v_b if p_b > p_b_prev else (v_b - v_b_prev if p_b == p_b_prev else -v_b_prev)
    e_a = -v_a if p_a > p_a_prev else (v_a - v_a_prev if p_a == p_a_prev else v_a_prev)
    OFI = e_b - e_a
    """
    bp = bid_p.values
    bv = bid_v.values
    ap = ask_p.values
    av = ask_v.values
    n = len(bp)
    
    e_b = np.zeros(n, dtype=float)
    e_a = np.zeros(n, dtype=float)
    
    for i in range(1, n):
        # Bid delta
        if bp[i] > bp[i - 1]:
            e_b[i] = bv[i]
        elif bp[i] == bp[i - 1]:
            e_b[i] = bv[i] - bv[i - 1]
        else:
            e_b[i] = -bv[i - 1]
            
        # Ask delta
        if ap[i] > ap[i - 1]:
            e_a[i] = -av[i]
        elif ap[i] == ap[i - 1]:
            e_a[i] = av[i] - av[i - 1]
        else:
            e_a[i] = av[i - 1]
            
    ofi = e_b - e_a
    return pd.Series(ofi, index=bid_p.index, name="OFI_L1")

class StreamingLevel1OFI:
    """
    Streaming Level-1 Order Flow Imbalance calculator.
    """
    def __init__(self):
        self.prev_bid_p: Optional[float] = None
        self.prev_bid_v: Optional[float] = None
        self.prev_ask_p: Optional[float] = None
        self.prev_ask_v: Optional[float] = None

    def update(
        self,
        best_bid_price: float,
        best_bid_size: float,
        best_ask_price: float,
        best_ask_size: float
    ) -> float:
        if self.prev_bid_p is None:
            self.prev_bid_p = best_bid_price
            self.prev_bid_v = best_bid_size
            self.prev_ask_p = best_ask_price
            self.prev_ask_v = best_ask_size
            return 0.0

        # Bid delta
        if best_bid_price > self.prev_bid_p:
            e_b = best_bid_size
        elif best_bid_price == self.prev_bid_p:
            e_b = best_bid_size - self.prev_bid_v
        else:
            e_b = -self.prev_bid_v

        # Ask delta
        if best_ask_price > self.prev_ask_p:
            e_a = -best_ask_size
        elif best_ask_price == self.prev_ask_p:
            e_a = best_ask_size - self.prev_ask_v
        else:
            e_a = self.prev_ask_v

        ofi = e_b - e_a

        self.prev_bid_p = best_bid_price
        self.prev_bid_v = best_bid_size
        self.prev_ask_p = best_ask_price
        self.prev_ask_v = best_ask_size
        return float(ofi)