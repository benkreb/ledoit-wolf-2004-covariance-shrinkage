# Honey, I Shrunk the Sample Covariance Matrix — Ledoit & Wolf (2004)

Olivier Ledoit and Michael Wolf, "Honey, I Shrunk the Sample Covariance Matrix", _The Journal of Portfolio Management_ 30(4), Summer 2004, pp. 110–119.
[doi:10.3905/jpm.2004.110](https://doi.org/10.3905/jpm.2004.110)

**The formula does not find the best intensity for your sample; it finds a good one on average.** In a single sample `delta*` and the intensity that is truly best for that sample often differ by 0.1 to 0.25. Across samples, the average loss with `delta*` stays within 8 per cent of the best fixed intensity that someone who knew the true `Sigma` could pick. That is what the paper claims, and what this repository measures.

## What the paper says

For `N` assets a covariance matrix has `N(N+1)/2` free entries. With `T` observations the sample matrix `S` is unbiased but noisy, and its rank is at most `T - 1`: once `N >= T` it has no inverse, and mean-variance optimisation needs one. Long before that point its condition number explodes: the sample spectrum is wider than the true one, large eigenvalues inflated and small ones pushed towards zero.

Ledoit and Wolf blend `S` with a structured target `F` that is biased but stable:

```
Sigma_hat = delta F + (1 - delta) S
```

The target is the constant-correlation model: each variance kept, every pair given the average sample correlation `r_bar`,

```
F_ii = s_ii,   F_ij = r_bar sqrt(s_ii s_jj)
```

The intensity is not chosen by hand. The `delta` that minimises the expected squared Frobenius distance to the true `Sigma` is `kappa / T`, with `kappa = (pi - rho) / gamma`; all three are estimated from the data:

```
pi_ij        = (1/T) sum_t (y_ti y_tj - s_ij)^2
theta_ii,ij  = (1/T) sum_t (y_ti^2 - s_ii)(y_ti y_tj - s_ij)
pi           = sum_ij pi_ij
rho          = sum_i pi_ii + sum_{i != j} (r_bar / 2) [ sqrt(s_jj/s_ii) theta_ii,ij + sqrt(s_ii/s_jj) theta_jj,ij ]
gamma        = ||F - S||^2
delta*       = max(0, min(1, kappa / T))
```

`y` is the demeaned data and `S = Y'Y / T`, the paper's own divisor.

It is the bias-variance trade-off, and close kin to ridge regression: with a multiple of the identity as the target, the blend is `(1 - delta)(S + lambda I)`. Here the intensity comes from a closed-form estimate rather than cross-validation.

## What is implemented

All of it in TypeScript, with no runtime dependencies.

- `universe.ts` — the true market. Volatilities 15–35 per cent; three sectors, with correlation across sectors half the mean and within sectors whatever brings the mean to the requested value. The truth is deliberately **not** constant-correlation. An earlier version was close to it, the target became the truth, and `delta*` was clipped at 1 in most samples; that says nothing about the method.
- `sampling.ts`, `sample.ts` — multivariate normal samples from a seeded PRNG; sample means and `S` with divisor `T`.
- `target.ts`, `shrinkage.ts` — the target, `pi`, `rho`, `gamma`, `delta*` exactly as above, and the oracle intensity for a single sample when the truth is known.
- `eigen.ts` — **cyclic Jacobi** for symmetric matrices, written here to avoid a dependency. A fixed tolerance (off-diagonal mass below `1e-14` of the Frobenius norm) and at most 60 sweeps; if it does not converge, or the input is not finite, the result is `null`, never a partial decomposition.
- `condition.ts` — the 2-norm condition number from the eigenvalues. Singular is an expected outcome, not an error: when the smallest eigenvalue is below `1e-12` of the largest the result is `Infinity`. Measured: below `N = T` the ratio never fell under `1e-6`, at or above it never rose over `2e-16`.
- `optimize.ts` — mean-variance with a budget constraint, and the minimum-variance portfolio.
- `sweep.ts` — the two experiments behind the examples, as generators.
- `linalg.ts`, `random.ts` — the linear solver, PRNG and Cholesky factorisation from the Markowitz (1952) implementation of this series, copied in so this repository stands alone.

### What the measurements say

Twenty assets, mean correlation 0.25, 60 observations, unless stated.

- **The condition number.** At `N/T = 0.1` the sample matrix has a condition number of 45; at 0.95 it is 17,450, and from 1 on it has no inverse. The shrunk matrix stays between 37 and 63 over the whole range, past `N/T = 2`.
- **The weights.** In the minimum-variance portfolio the largest absolute weight rises from 0.34 to 0.88 with `S`; with shrinkage it stays between 0.32 and 0.44. In mean-variance portfolios with means from the sample, the standard deviation of each asset's weight over 50 samples averages 0.54 with `S` and 0.28 with shrinkage; at `N = 30, T = 35`, 9.87 against 0.38. With the true means it falls to 0.11: most of what is left comes from the means.
- **`delta*` against the best intensity.** Over 36 settings (`N` 10–30, `T` 30–240, mean correlation 0.1–0.4) the average loss with `delta*` exceeds the loss with the best fixed intensity by at most 8.8 per cent (150 samples per setting). On average `delta*` lies between 0.01 below and 0.13 above that intensity, mostly above.
- **Shrinkage does not always help.** At a mean correlation of 0.4 the sector structure is strong and the single-correlation target is wrong; in 7 of the 12 settings at that correlation the shrunk matrix has a larger loss than `S`, by up to 3.4 per cent. At lower correlations shrinkage reduces the loss by 1 to 74 per cent.

## What is deliberately left out

- **Other targets.** Only the constant-correlation target is implemented; the single-factor target and the identity are not.
- **Nonlinear shrinkage** (Ledoit and Wolf 2012 and later) and random-matrix cleaning.
- **The derivation of `pi`, `rho` and `gamma`.** The estimators are implemented as the paper states them; the asymptotic argument is the paper's.
- **Expected returns.** The means stay sample means throughout; Black-Litterman is a separate paper.
- **Real market data, backtests, transaction costs.**

## Verification

- **The ends are exact.** At `delta = 0` the blend is `S` element for element, at `delta = 1` it is `F`; property-based.
- **The shrunk matrix is positive definite even when `S` is singular.** Property-based over `N >= T`: `S` has an infinite condition number, `delta*` is positive, and the shrunk matrix has a Cholesky factor. Also for every `delta` in `(0, 1]`.
- **`delta*` is close to the best intensity.** In four settings, with 120 samples each, the average loss with `delta*` stays within 10 per cent of the loss with the best fixed intensity. The site runs the same check over 36 settings with 100 samples each; the largest excess is 7.6 per cent.
- **`pi`, `rho`, `gamma` match a separate, naive implementation** of the paper's formulas to ten digits.
- **Jacobi.** Property-based over random symmetric matrices: `A v = lambda v`, the eigenvalues sum to the trace, the eigenvectors are orthonormal, the eigenvalues come out sorted. Non-finite input is refused.
- **The condition number** is right on known matrices, and `Infinity` on a singular one.
- **Clipping is flagged**: when `kappa / T` exceeds 1 the result is 1 and marked.
- **The experiments**: singular points fall exactly at `N >= T`; shrinkage reduces the weight scatter without removing it.

Every check was confirmed to fail when the code it protects is broken on purpose: thirteen deliberate mutations, thirteen failures. A fourteenth turned out to be equivalent: dropping `s_ii` from `theta` changes nothing, because `sum_t (y_ti y_tj - s_ij) = 0`.

```
pnpm install
pnpm test                 # 18 tests
pnpm typecheck
pnpm lint
pnpm example:condition
pnpm example:eigen
pnpm example:intensity
pnpm example:weights
```

Source comments cite this project's own requirement and plan documents by number, in Turkish; those are not part of this repository.

The interactive version, where the number of assets, the sample length and the mean correlation can be dragged, is at
[berkgunberk.me/en/work/quant-papers/ledoit-wolf-2004](https://berkgunberk.me/en/work/quant-papers/ledoit-wolf-2004).
