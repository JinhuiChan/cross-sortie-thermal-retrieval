#!/usr/bin/env python3
"""Reference utilities for training-free linear weight interpolation and offline cosine score fusion.

Implements the exact mathematical operations used in Tables X-XI and Fig. 6b:
  1. WiSE-FT-inspired linear weight interpolation in float64:
         theta_alpha = (1 - alpha) * theta_A + alpha * theta_B
     (floating-point parameters and BatchNorm running statistics mixed in float64 without
      recalibration and cast back to original dtype; non-floating-point buffers cloned from theta_A).
  2. Offline descriptor cosine score fusion:
         S_alpha(q, g) = (1 - alpha) * S_A(q, g) + alpha * S_B(q, g)
     using L2-normalized 1,024-D global-average-pooled embeddings from both frozen encoders.

Unit convention (matching `results/metrics/interp_and_fusion_results.json`):
  - Aggregate `mAP`, `R@1`, `R@5`, `R@10`: percentages in [0, 100].
  - `per_query_ap`: unit fractions in [0.0, 1.0].
"""

from __future__ import annotations

import numpy as np


def interpolate_state_dicts(state_a: dict, state_b: dict, alpha: float) -> dict:
    """Linearly interpolate two matched PyTorch state_dicts in float64."""
    import torch

    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    keys_a, keys_b = set(state_a.keys()), set(state_b.keys())
    if keys_a != keys_b:
        raise ValueError(f"State-dict key mismatch: {len(keys_a ^ keys_b)} differing keys")

    mixed = {}
    for k in state_a:
        ta, tb = state_a[k], state_b[k]
        if torch.is_floating_point(ta):
            val = (1.0 - alpha) * ta.detach().to(torch.float64) + alpha * tb.detach().to(torch.float64)
            mixed[k] = val.to(ta.dtype)
        else:
            mixed[k] = ta.clone()
    return mixed


def fuse_cosine_scores(sim_a: np.ndarray, sim_b: np.ndarray, alpha: float) -> np.ndarray:
    """Fuse two (num_queries, num_gallery) float64 cosine similarity matrices."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if sim_a.shape != sim_b.shape:
        raise ValueError(f"Similarity shape mismatch: {sim_a.shape} vs {sim_b.shape}")
    return (1.0 - alpha) * np.asarray(sim_a, dtype=np.float64) + alpha * np.asarray(sim_b, dtype=np.float64)


def compute_retrieval_metrics(sim: np.ndarray, positives: list[list[int]]) -> dict:
    """Deterministic manifest-order tie-breaking mAP/R@k (in %) and unit [0,1] per_query_ap."""
    aps_unit, r1s, r5s, r10s = [], [], [], []
    for qi, pos_list in enumerate(positives):
        pos_set = set(pos_list)
        if not pos_set:
            raise ValueError(f"Query {qi} has no positive gallery indices")
        order = np.argsort(-np.asarray(sim[qi], dtype=np.float64), kind="mergesort")
        hits = 0
        ap_sum = 0.0
        for rank, gidx in enumerate(order, start=1):
            if int(gidx) in pos_set:
                hits += 1
                ap_sum += hits / rank
        ap_unit = ap_sum / len(pos_set)
        assert 0.0 <= ap_unit <= 1.0 + 1e-12, f"AP out of [0,1] range: {ap_unit}"
        aps_unit.append(float(min(1.0, max(0.0, ap_unit))))
        top10 = [int(x) for x in order[:10]]
        r1s.append(100.0 if top10[0] in pos_set else 0.0)
        r5s.append(100.0 if any(x in pos_set for x in top10[:5]) else 0.0)
        r10s.append(100.0 if any(x in pos_set for x in top10[:10]) else 0.0)
    return {
        "mAP": float(np.mean(aps_unit) * 100.0),
        "R@1": float(np.mean(r1s)),
        "R@5": float(np.mean(r5s)),
        "R@10": float(np.mean(r10s)),
        "per_query_ap": aps_unit,
    }


def paired_loo_from_unit_ap(ap_cand: list[float], ap_ref: list[float]) -> dict:
    """Exact paired delta (pp) and LOO min/max (pp) from unit [0,1] per-query AP arrays."""
    a = np.asarray(ap_cand, dtype=np.float64)
    b = np.asarray(ap_ref, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("Expected matching 1D per-query AP arrays with n >= 2")
    if not (np.all((a >= 0.0) & (a <= 1.0)) and np.all((b >= 0.0) & (b <= 1.0))):
        raise ValueError("Expected per_query_ap in unit [0,1] range")
    diff_pp = (a - b) * 100.0
    n = diff_pp.size
    loo = (float(np.sum(diff_pp)) - diff_pp) / (n - 1)
    return {
        "delta_pp": float(np.mean(diff_pp)),
        "loo_min_pp": float(np.min(loo)),
        "loo_max_pp": float(np.max(loo)),
        "wins": int(np.sum(diff_pp > 0)),
        "losses": int(np.sum(diff_pp < 0)),
        "ties": int(np.sum(diff_pp == 0)),
    }
