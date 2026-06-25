"""Verify roofline predictor lands within tolerance on both anchors."""

from roofline_predictor import run_discovery


def main() -> None:
    s = run_discovery()
    assert s["A_dex"] < 0.1, f"anchor A off by {s['A_dex']:.2f} dex"
    assert s["B_dex"] < 1.0, f"anchor B off by {s['B_dex']:.2f} dex"
    print(f"ok: A_dex={s['A_dex']:.2f}, B_dex={s['B_dex']:.2f}, q4_speedup={s['q4_speedup']:.0f}x")


if __name__ == "__main__":
    main()
