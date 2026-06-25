"""Benchmark roofline predictor against measured anchors."""

from roofline_predictor import run_discovery


def main() -> None:
    s = run_discovery()
    print("=" * 72)
    print("Analytical tok/s roofline predictor — anchor validation")
    print("=" * 72)
    print(f"Live RAM bandwidth probe : {s['measured_ram_bw_gbs']:.1f} GB/s")
    print(f"Fitted utilization         : {s['fitted_util']:.2f} (from anchor A only)")
    print("-" * 72)
    print(f"{'anchor':>8}  {'predicted':>10}  {'measured':>9}  {'pred/meas':>9}")
    print(f"{'A':>8}  {s['A_pred']:9.2f}t/s  {s['A_meas']:8.1f}t/s  {s['A_pred']/s['A_meas']:8.2f}x")
    print(f"{'B':>8}  {s['B_pred']:9.2f}t/s  {s['B_meas']:8.1f}t/s  {s['B_pred']/s['B_meas']:8.2f}x")
    print(f"  |log10(pred/meas)|: A={s['A_dex']:.2f} dex, B={s['B_dex']:.2f} dex")
    print("-" * 72)
    print("Forecast Q4 14B (~9 GB dense):")
    print(f"  NVMe tier : {s['q4_disk']:.2f} tok/s")
    print(f"  VRAM tier : {s['q4_vram']:.1f} tok/s  ({s['q4_speedup']:.0f}x faster)")
    print("=" * 72)

    assert s["A_dex"] < 0.1, "anchor A should match closely"
    assert s["B_dex"] < 1.0, "anchor B should be same order of magnitude"
    assert s["q4_speedup"] > 50, "VRAM tier should dominate for Q4 14B"
    print("PASS: roofline reproduces anchors and forecasts tier gap")


if __name__ == "__main__":
    main()
