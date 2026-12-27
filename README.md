# Allocating a Fixed Inference Budget Between Decoding and Guidance in Masked Image Generation

Official code, formal Lean verification, and verified numerical summaries for:

> **Allocating a Fixed Inference Budget Between Decoding and Guidance in Masked Image Generation**  
> Chuling Wen, Chengdui Zhang, Weijie Liang, and Jian Lu  
> *Shenzhen Key Laboratory of Advanced Machine Learning and Applications, School of Mathematical Sciences, Shenzhen University*

## Overview

Under a strict 16-evaluation inference budget for class-conditional masked image generation, standard classifier-free guidance spends half of all network calls on label-free passes, leaving only 8 decoding rounds. Maximizing decoding rounds while retaining guidance across the second half of generation and capping cached guidance reuse at a one-round lag uniquely yields **13 decoding rounds and 3 evenly spaced refreshes** at $\mathcal{R} = \{8, 10, 12\}$:

$$
U_{\min}(T) = \left\lceil \frac{\lfloor T/2 \rfloor}{2} \right\rceil, \qquad T + U_{\min}(T) \le 16 \implies T_{\max} = 13,\; U = 3,\; \mathcal{R} = \{8, 10, 12\}.
$$

Pairing this schedule with early top-$p=0.95$ prefix truncation (rounds 1–7) and **residual guidance reuse** ($d_r = c_r - u_r$, applied as $g_t^R = c_t + w_t d_r$ on rounds 9, 11, 13) cancels shared step-to-step drift without extra network calls.

### Fresh-Stream Confirmation (ImageNet 256×256, 3 × 10,000 Images, Strictly 16 NFE)

| Model | 11-Round Late Baseline (FID ↓) | 13-Round Unconditional Reuse (FID ↓) | **13-Round Residual Reuse (Ours, FID ↓)** |
| :--- | :---: | :---: | :---: |
| **H-MaskGIT-B** | 5.917 | 5.777 | **5.689** |
| **H-MaskGIT-S** | 6.927 | 7.010 | **6.900** |
| **MaskBit-12** (common 6-pt grid) | 11.682 | 9.090 | **8.106** |

## Repository Structure

```text
.
├── experiments/          # H-MaskGIT & MaskBit 16-NFE samplers, KL refresh-placement, & unit checks
│   ├── hmask.py          # H-MaskGIT-B / H-MaskGIT-S sampler, probe, and timing benchmark
│   ├── maskbit.py        # MaskBit-12 confidence-based sampler and common 6-point grid evaluation
│   ├── refresh.py        # Path-level forward KL refresh-placement scoring
│   ├── launch.py         # Multi-GPU confirmation launcher
│   ├── check.py          # Local CPU unit tests for NFE counts, parity, and KL scoring
│   ├── check_flow.py     # End-to-end scheduling dry-run test
│   └── check_mb.py       # MaskBit-12 unit test
├── lean/
│   └── Allocation.lean   # Lean 4 verification of T_max = 13, U = 3, R = {8, 10, 12}
├── results/              # Frozen experiment summaries, SHA-256 manifests, and diagnostic tables
└── LICENSE               # MIT License
```

## Quick Verification (CPU Only)

Run the built-in unit checks for exact evaluation counts, cache parity, and KL placement logic:

```bash
cd experiments
python check.py
python check_flow.py
python check_mb.py
```

See `experiments/README.md` for full GPU reproduction instructions on H-MaskGIT-B, H-MaskGIT-S, and MaskBit-12.

## Citation

If you find this code or analysis useful, please cite our manuscript:

```bibtex
@article{wen2026allocating,
  title={Allocating a Fixed Inference Budget Between Decoding and Guidance in Masked Image Generation},
  author={Wen, Chuling and Zhang, Chengdui and Liang, Weijie and Lu, Jian},
  year={2026}
}
```
