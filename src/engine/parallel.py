"""
Multiprocessing Engine & Molecule Dispatcher (AFML Chapter 20)
"""

from typing import List, Callable, Any
import numpy as np
import pandas as pd


def molecule_partition(task_indices: List[Any], n_molecules: int) -> List[List[Any]]:
    """
    Splits a list of task indices into contiguous molecules for parallel batch processing.
    """
    n = len(task_indices)
    molecules = []
    chunk_size = int(np.ceil(n / max(1, n_molecules)))
    for i in range(0, n, chunk_size):
        molecules.append(task_indices[i : i + chunk_size])
    return molecules