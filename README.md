# Negative Weight Mitigation with Cell Resampling
**ATLAS GSoC 2026 Pre-Selection Task** | **Author:** Mohamad El Husseiny

## Overview
This repository contains the implementation of a dynamic Cell Resampling algorithm designed to mitigate the computational cost of negative statistical weights in NLO high-energy physics simulations. 

The algorithm projects Real emission events into the Born kinematics phase space and utilizes a local nearest-neighbor search to cancel negative weights, strictly preserving the underlying physical distributions of transverse momentum ($p_T$) and rapidity ($y$).

## Algorithm Structure & Complexity
The implementation relies on spatial partitioning for high-performance querying.

1. **Born Projection:** Real events ($n+1$) are projected to Virtual events ($n$) via $p_T = p_{T,real} + z_{gluon}$. Complexity: $\mathcal{O}(N)$.
2. **Spatial Tree Construction:** A `scipy.spatial.cKDTree` is built using the scaled $(p_T, y)$ coordinates. Complexity: $\mathcal{O}(N \log N)$.
3. **Dynamic Cell Growth:** For each negative weight "seed" ($M$ total), the algorithm queries the KD-Tree for $k$-nearest neighbors until the local cell weight sum becomes non-negative. Complexity: $\mathcal{O}(M \log N)$.
4. **Overall Time Complexity:** **$\mathcal{O}(N \log N)$** where $N$ is the total number of events.

## Discussion Question: The Distance Metric Scaling Factor
**Question:** *Why is a scaling factor of 100 for $y$ necessary? What happens without it, and how does the infinite event limit affect this?*

**Answer:** The scaling factor is strictly necessary because transverse momentum ($p_T$) and rapidity ($y$) operate on vastly different numerical scales and physical dimensions. $p_T$ frequently spans hundreds of GeVs, whereas $y$ typically ranges between -5 and 5. 

If we use a standard Euclidean distance without scaling, the algorithm would treat a 1 GeV change in $p_T$ as equivalent to a 1-unit shift in rapidity. Because $p_T$ dominates the numerical variance, the cells would stretch heavily along the rapidity axis, grouping events that are not physically local in angular space and consequently distorting the final $y$ distribution. 

In the theoretical limit of infinite generated events, the phase space becomes infinitely dense. In such a limit, a negative weight event would have an immediate positive neighbor at an infinitesimally small distance ($d \to 0$), making the scaling factor mathematically irrelevant. However, with finite simulation datasets, explicit scaling is required to force the nearest-neighbor search to respect local phase-space geometry.

## How to Run
Ensure the datasets (`virtual_events.csv` and `real_events.csv`) are in the same directory as the script.

```bash
pip install pandas numpy scipy matplotlib
python resampling.py
