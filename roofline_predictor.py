"""Analytical tok/s roofline predictor — bytes/bandwidth model."""

from __future__ import annotations

import time

import numpy as np

GB = 1024.0**3

TIER_PEAK = {
    "VRAM": 450e9,
    "RAM": 38e9,
    "NVMe": 3e9,
}

OVERHEAD_S = 0.002
MOE_ACTIVE_FRAC = 0.07


def predict_tok_s(active_bytes: float, peak_bw: float, util: float, overhead_s: float):
    eff_bw = util * peak_bw
    t = active_bytes / eff_bw + overhead_s
    return 1.0 / t, t


def _timed_copy_bw() -> float:
    n = 16 << 20
    src = np.ones(n, dtype=np.float32)
    dst = np.empty_like(src)
    best = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        np.copyto(dst, src)
        best = min(best, time.perf_counter() - t0)
    return (src.nbytes * 2) / best


def run_discovery() -> dict:
    measured_ram_bw = _timed_copy_bw()

    A_bytes = 0.47 * GB
    A_meas = 44.0
    B_total_bytes = 45.0 * GB
    B_meas = 0.4
    B_active_bytes = B_total_bytes * MOE_ACTIVE_FRAC

    denom = (1.0 / A_meas) - OVERHEAD_S
    fitted_util = A_bytes / (denom * TIER_PEAK["RAM"])

    A_pred, _ = predict_tok_s(A_bytes, TIER_PEAK["RAM"], fitted_util, OVERHEAD_S)
    B_pred, _ = predict_tok_s(B_active_bytes, TIER_PEAK["NVMe"], fitted_util, OVERHEAD_S)

    A_ratio = A_pred / A_meas
    B_ratio = B_pred / B_meas
    A_dex = abs(np.log10(A_ratio))
    B_dex = abs(np.log10(B_ratio))

    FP16_BYTES = 27.5 * GB
    Q4_BYTES = 9.0 * GB
    q4_disk, _ = predict_tok_s(Q4_BYTES, TIER_PEAK["NVMe"], fitted_util, OVERHEAD_S)
    q4_vram, _ = predict_tok_s(Q4_BYTES, TIER_PEAK["VRAM"], fitted_util, OVERHEAD_S)

    return {
        "measured_ram_bw_gbs": measured_ram_bw / 1e9,
        "fitted_util": fitted_util,
        "A_pred": A_pred,
        "A_meas": A_meas,
        "A_dex": A_dex,
        "B_pred": B_pred,
        "B_meas": B_meas,
        "B_dex": B_dex,
        "q4_disk": q4_disk,
        "q4_vram": q4_vram,
        "q4_speedup": q4_vram / q4_disk,
    }


if __name__ == "__main__":
    s = run_discovery()
    print(f"Anchor A: pred {s['A_pred']:.1f} vs meas {s['A_meas']:.1f} tok/s")
    print(f"Anchor B: pred {s['B_pred']:.2f} vs meas {s['B_meas']:.1f} tok/s")
    print(f"Q4 14B forecast: {s['q4_disk']:.2f} disk vs {s['q4_vram']:.1f} VRAM tok/s")
