# optinf-roofline-predictor — Bytes/Bandwidth tok/s Roofline (Anchor-Validated)

**What was discovered:** A single bytes/bandwidth roofline — `time/token = active_bytes /
(util × peak_bw) + overhead` — with **one utilization (0.64) fitted only to anchor A**
reproduces **both** measured anchors to the right order of magnitude:

| Anchor | Config | Predicted | Measured | Error |
|--------|--------|----------:|---------:|------:|
| A | 0.5B Q4, RAM-resident | **44.0** tok/s | 44.0 tok/s | 0.00 dex |
| B | 45 GB MoE on disk (7% active) | **0.57** tok/s | 0.4 tok/s | 0.15 dex |

**Forecast (not measured):** Q4 14B dense at ~9 GB → **0.20 tok/s on NVMe** vs **28 tok/s
in VRAM** (**142× gap**). Q4 14B must fit VRAM to be fast.

## How it works

`roofline_predictor.py` implements the decode roofline:

```
tok/s = 1 / (active_weight_bytes / (util × peak_bandwidth) + overhead)
```

- **Active bytes** = model size × bits/8 × MoE active fraction (for MoE).
- **Tier peaks**: VRAM 450 GB/s, RAM 38 GB/s, NVMe 3 GB/s (this PC's class).
- **Utilization** back-solved from anchor A (0.5B Q4 @ 44 tok/s RAM) → 0.64.
- **Overhead** = 2 ms/token fixed (sampling, attention, dispatch).

Anchor B reuses the same util with no per-case tuning — honesty test.

## Mathematical proof

The model is a direct consequence of memory-bound decode (Amdahl + roofline):

If each token reads `B` active bytes at effective bandwidth `u × peak`, then
`t ≥ B/(u×peak)`. Adding fixed overhead `τ` gives `tok/s ≤ 1/(B/(u×peak) + τ)`.

Validation is empirical, not analytic:

```bash
python verify.py   # asserts |log10(pred/meas)| < 0.1 dex for A, < 1.0 for B
```

Live RAM bandwidth probe confirms the assumed RAM tier (~40+ GB/s measured).

## Where it can be used

- **Pre-download planning** — "will this model be fast on my PC?" becomes arithmetic.
- **Quantization tier selection** — compare Q4/Q8/FP16 before committing disk space.
- **MoE vs dense tradeoffs** — active fraction × tier placement determines tok/s ceiling.
- **Hardware upgrade ROI** — quantifies VRAM vs faster NVMe vs more RAM.

## How to reproduce

```bash
pip install -r requirements.txt
python roofline_predictor.py
python verify.py
python benchmark.py
```

Tune `TIER_PEAK` in `roofline_predictor.py` for your machine's VRAM/RAM/NVMe peaks.

## Future work

1. **Per-layer activation bytes** — add KV cache and attention traffic to active bytes.
2. **Speculative decoding factor** — amortize verify step across draft tokens.
3. **Continuous batching utilization** — model concurrent-seq throughput, not single-seq.
4. **Auto-calibrate util** — fit from one quick benchmark on user's hardware.
5. **GUI / CLI planner** — input model card + hardware → recommended quant + placement.
