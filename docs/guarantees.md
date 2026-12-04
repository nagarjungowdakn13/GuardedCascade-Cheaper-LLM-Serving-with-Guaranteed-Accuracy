# Statistical guarantees in GuardedCascade

This document states exactly what is guaranteed, under which assumptions, and how the code
in `src/guardedcascade/calibration/` implements it.

## Setup

A cascade has stages `0 … K-1`, ordered from cheapest to most expensive. For query `x`,
stage `k < K-1` produces an answer and a confidence score `s_k(x)` (higher means more
confident). Thresholds `λ = (λ_0, …, λ_{K-2})` define the policy:

> answer at the first stage `k < K-1` with `s_k(x) ≥ λ_k`; otherwise answer at stage `K-1`.

`λ_k = +∞` means "never answer at stage k", so `λ = (+∞, …, +∞)` is *always-largest*.

**Loss.** For each query and stage, `ℓ_k(x) ∈ [0, B]` is the loss if stage `k` answers. The
default is the *vs-largest* 0/1 loss:

    ℓ_k(x) = 1[stage k wrong AND stage K-1 right]          (so ℓ_{K-1} ≡ 0)

The policy's loss is `L(λ; x) = ℓ_{k*(x, λ)}(x)`, and its risk is `R(λ) = E[L(λ; X)]`.

**Why this loss.** For any policy,
`acc(largest) − acc(cascade) = P(largest right, cascade wrong) − P(largest wrong, cascade right) ≤ R(λ)`.
So `R(λ) ≤ α` implies the cascade loses at most `α` accuracy relative to always-largest.
The bound is conservative: queries where the cascade is right and the largest model is wrong
are not credited.

**Cost.** `e_k(x) ≥ 0` is the cost (joules) of *running* stage `k`, including signal
overhead such as self-consistency samples. Answering at stage `k` costs `Σ_{j ≤ k} e_j(x)`.
Cost never affects validity; it is only the objective minimized among valid configurations.

## Data splitting

`calibrate()` randomly splits the `n` labelled calibration queries into:

1. a **selection split** (`select_frac`, default 30%), used to build the threshold grid
   (per-stage quantiles), choose the CRC path, or order the LTT hypotheses;
2. a **certification split** (the rest), the only data the guarantee is computed on.

Because the selection split is independent of the certification split, every
data-dependent design choice behaves like a fixed choice from the certification split's
point of view.

## Mode 1: Conformal Risk Control (`RiskTarget(alpha=α)`, `delta=None`)

**Guarantee.** `E[L(λ̂; X_test)] ≤ α`, where the expectation is over *both* the
certification data and the test query.

**Assumption.** The certification queries and the test query are exchangeable (e.g. i.i.d.).

**Procedure** (Angelopoulos et al., *Conformal Risk Control*, ICLR 2024). CRC needs losses
that are non-increasing in a scalar parameter. A multi-stage cascade is **not** monotone:
raising `λ_0` can move a query to stage 1, which may be wrong where stage 0 was right. So:

1. Fix a 1-D path `t ↦ λ(t)`, `t = 0 … T-1`, non-decreasing in every coordinate and ending
   at always-largest (`grid.diagonal_path`). Candidate paths differ by per-stage offsets
   (`grid.default_paths`).
2. Monotonize each query's loss along the path: `L̃_i(t) = max_{t' ≥ t} L_i(λ(t'))`. Then
   `L̃_i` is non-increasing, `L̃_i ≥ L_i`, and `L̃_i(T-1) = ℓ_{K-1} = 0`.
3. `t̂ = min{ t : n/(n+1) · mean_i L̃_i(t) + B/(n+1) ≤ α }` (`crc.crc_index`).

CRC on `L̃` gives `E[L̃_{n+1}(t̂)] ≤ α`, and since `L ≤ L̃` the same bound holds for the
true loss. The energy-minimizing path is chosen on the selection split, then certified
on the certification split. If no step satisfies the inequality (only possible when
`B/(n+1) > α`), the result is always-largest and `feasible=False`.

**Caveat.** This is a *marginal* guarantee: averaged over calibration draws. A particular
calibration set can produce a realized risk above α. For a per-deployment guarantee, use LTT.

## Mode 2: Learn-then-Test (`RiskTarget(alpha=α, delta=δ)`)

**Guarantee.** With probability at least `1 − δ` over the certification data,
`R(λ̂) ≤ α`, where `R` is the risk on the test distribution.

**Assumption.** The certification queries are i.i.d. draws from the test distribution.

**Procedure** (Angelopoulos, Bates, Candès, Jordan, Lei, *Learn then Test*, 2021).
1. Candidate set Λ: the product of the per-stage grids (`grid.product_configs`).
2. For each λ ∈ Λ, test `H_λ: R(λ) > α` with a p-value computed from the certification
   split's empirical risk (`pvalues.py`):
   - **Hoeffding**: `exp(-2n (α − R̂)_+²)`, for any loss in [0, 1];
   - **binomial**: `P(Bin(n, α) ≤ n R̂)`, exact but only for 0/1 losses;
   - **Hoeffding–Bentkus** (default): `min(exp(−n·KL(R̂∧α ‖ α)), e·P(Bin(n, α) ≤ ⌈n R̂⌉))`,
     for any loss in [0, 1].

   Losses in [0, B] are rescaled to [0, 1].
3. Control the family-wise error rate at δ (`fwer.py`):
   - **Bonferroni**: reject when `p ≤ δ/|Λ|`;
   - **fixed-sequence** (default): order Λ along the empirical risk–cost Pareto front
     computed on the *selection* split (safest first), test each at level δ, and stop at
     the first non-rejection.
4. Return the cheapest rejected configuration (by certification-split cost). FWER control
   makes *all* rejected configurations simultaneously valid with probability `≥ 1 − δ`, so
   picking among them by any rule keeps the guarantee.
5. If nothing is rejected, return always-largest (`feasible=False`). For the vs-largest
   loss its risk is exactly 0, so the guarantee holds trivially.

## Empirical verification

`tests/test_guarantees.py` checks both guarantees on synthetic cascades with a known
generating process (`calibration/synthetic.py`). It uses 300 independent calibration
draws per setting, with true risk measured on a 200,000-query independent test sample:

- CRC: mean true risk ≤ α + Monte-Carlo tolerance;
- LTT: violation frequency `P(R > α)` ≤ δ + Monte-Carlo tolerance (Bonferroni and
  fixed-sequence);
- **negative control:** a naive calibrator (cheapest config with empirical risk ≤ α, no
  correction) must violate in > 30% of trials. This shows the test can detect an invalid
  method.

`experiments/synthetic_guarantee.py` saves the full per-trial numbers under
`results/synthetic_guarantee/`. These are synthetic checks of the statistics code, **not**
results about LLM cascades.

## When the guarantees fail

Both guarantees rest on calibration and test data coming from the same distribution. Under
distribution shift (a new task mix, prompt style or user population) they can fail
silently. GuardedCascade's shift monitor (Phase 4) tracks the realized escalation rate and,
where labels exist, the realized loss, and alerts when drift is detected. The planned
mitigations are periodic recalibration and weighted conformal recalibration. Weighted
conformal recalibration needs density-ratio estimates, so its guarantee holds only
approximately, to the extent those estimates are accurate.
