# [B1-CH20] High-Performance Parallel Computing & Molecule Partitioning

## 1. Metadata
- **Book:** *Advances in Financial Machine Learning*
- **Author:** Marcos López de Prado
- **Year:** 2018 | **ISBN-13:** 978-1119482086
- **Domain:** Multiprocessing, Distributed Computing, Parallel Task Dispatch

---

## 2. Core Quantitative Formulations

### Molecule Partitioning
Financial time series cannot be partitioned naively without respecting event boundaries.
Given $N$ tasks and $C$ CPU cores, tasks are grouped into $M \approx 2C$ to $4C$ "molecules".
Each molecule is dispatched asynchronously to a worker process and results are reduced in non-blocking fashion.
