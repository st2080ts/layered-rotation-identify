# Reproducibility bundle — layered rotational identifiability (Paper 1 v6 / certificate v4)

Code and data behind every number quoted in Paper 1 (v6 / Paper1_EN_v1) and in the numerical
certificate v4. Deposit as one Zenodo record (Type: Software, License: MIT); the papers are a
separate record (CC BY 4.0), linked through Related identifiers both ways.

## Files

| File | Role | Output |
|---|---|---|
| `table3_rerun.py` | Four real inputs (A pass, B ρ₁ = 0, C σ = 0.20 m, D f_s = 20 Hz); six rules R1–R6 computed per case; R6 extrapolation demo; R1 coefficient scan | `table3_results.json` + console summary |
| `table3_results.json` | Readings: λmin(F̃) = 7.602960 / 0 / 0.501456 / 1.450097; rules fired none / R1R2R3 / R2 / R2R4; R6 ratios 3.43 / 0.29 / 4.90; R1 13736 / 6288.4 | — |
| `r3_verified.py` | Root finding (brentq) for the R2 and R3 critical detuning in the near-collinear two-layer construction | `r3_results.json` |
| `r3_results.json` | R2: Δω* = 0.535825 rad/s, sep = 17.1464, cond(J)² = 456.3; 10¹⁶ gate: Δω* = 1.2103×10⁻⁷, sep = 3.873×10⁻⁶; 10¹⁰ gate: Δω* = 1.2103×10⁻⁴, sep = 3.873×10⁻³ | — |
| `r1_origin_scan.py` | Analytical scan of λmin/ρ² over the time origin t₀ ∈ {−1, −0.5, 0, 0.5, 1} and over nine parameter-set combinations | `r1_origin_results.json` |
| `r1_origin_results.json` | 13736 (centred), 6288.4 (arc start), ratio 2.1843; all nine combinations 13736 | — |
| `r1_close.py` | Closed form λmin(F)/ρ² = σ⁻²·½[(S₂+S₀) − √((S₂−S₀)²+4S₁²)]; N doubling check (101 → 201 gives 27068); origin translation series; parameter-set insensitivity | `r1_close_results.json` |
| `r1_close_results.json` | c = 13736.0 / 6288.4, Σt = 0 / 101, ratio 2.1843, closed-form checks, translation series, parameter-set identical | — |
| `R3复审与R1系数定位.md` | Review note: two-path argument for R3, analytic localisation of R1 | — |

`r3_probe2.py` is **not** included and must not be cited: its two bisection segments have inverted
monotonicity and the first has no root in the bracket; it converged to 1e-10 and 1e-3, neither of
which is a trigger point. Cite `r3_verified.py` only.

## Run order

```
python3 table3_rerun.py      # -> table3_results.json   (four inputs, R1-R6, R6 demo)
python3 r3_verified.py       # -> r3_results.json       (R2/R3 critical points)
python3 r1_origin_scan.py    # -> r1_origin_results.json (origin scan, nine parameter sets)
python3 r1_close.py          # -> r1_close_results.json (closed form, N scaling, origin series)
```

Outputs are written next to the scripts; no absolute paths are hard-coded, so the bundle runs
wherever it is unpacked.

## Fixed items (do not change silently)

- Seed 20261203 (deterministic pseudo-random; no global random state carried over).
- σ = 0.05 m; case C (failure ②) uses 0.20 m.
- τω = τφ = 0.05 (rad/s and rad).
- Two layers ρ = (0.8, 0.75) m, phases aligned (φ₁ = φ₂ = 0.3 rad), ω₁ = 1.05 rad/s, T = 2 s,
  N = 201 for the R2/R3 scan.
- Fisher F = σ⁻²ΣJᵀJ, dimension d = 2k; decidability criterion λmin(F̃) > 1 with F̃ = DFD.
- Condition numbers from the design-matrix SVD, squared. The eigenvalue ratio saturates at
  3–5×10¹⁶ from 10⁻⁷ (double-precision cancellation) and serves only as a cross-check.
- Condition-number gate 1e10 (format self-check; the 1e16 value is the historical threshold and is
  quoted only in the dominance argument).

## Reproduction precision

Registered values are the table-5 readings: `sep`, `lambda_min`, `p_F`, `omega_s`, the four
verdicts, the R6 ratios, and the two R1 coefficients. `fitted_omegas` and the derived `ratio`
fields are **not** registered values: they are diagnostics, and across BLAS builds they may
differ in the ninth significant digit (~1e-9 relative). Text quotations take three significant
digits throughout. Quote "reproduces to the reported precision".

Cross-check: a second environment (different NumPy/SciPy BLAS) reproduced all 343 fields with 29
differing, confined to `fitted_omegas` and derived `ratio` at ~1e-9 relative; `rms_in` / `rms_out`
at ~1e-13. All reported-precision fields and all four verdicts were identical.

## Environment

Python 3.10; numpy; scipy (least_squares, brentq, f distribution). No GPU, no external data.

## Two coefficients, one closed form

13736 and 6288.4 are the same closed form at two time origins (t ∈ [−1, 1] and t ∈ [0, 2]); the
ratio 2.184 is attributable to Σt ≠ 0 alone. Do not quote either value without its window
convention. The criterion is written ρcrit = 1/(√c·τω), giving 0.171 m or 0.252 m respectively.

## Licence and citation

All files in this record: MIT. Cite the record DOI, not the file names.
