# Changelog

## v1.0.1 — 2026-12-24

### Changed
* **R4**: reports the worst trade over the 21 possible start dates (−0.91 to −4.40, against −2.04
  for the published calendar), the selling vol at which the mean P&L is zero, a variant sold
  3 vol points below the VIX, and Newey-West t-statistics. The mean P&L is unchanged.
* **R2**: reports the range of near-optimal N and the optimum when only the standard deviation is
  minimised. The optimal N are unchanged.
* README: shorter results table, clone command, references limited to those used.
* Limits: the R4 option is European and written on the dividend-adjusted series; the VIX may exceed
  the at-the-money implied vol, so the size of the premium is not established.

### Fixed
* `variance_pnl` and `kamal_derman_std` validate their inputs (a negative maturity returned 0).
* `bs_implied_vol` rejects array inputs with an explicit message.
* Silent failures now raise: a market series missing for more than 5 trading days, unsorted or
  too short market data in the backtest, `mc_price` with too few paths for a standard error,
  `realized_vol` on missing or non-positive prices.
* Documentation: the R1 slope is given with its range (N ≥ 63); the R4 variants are sold and
  hedged at the shifted vol; calls and puts have the same P&L only without transaction costs.
* CI actions updated to their Node 24 versions.

## v1.0.0 — 2026-10-28

Rewrite of v0.2.0. The public API changed; v0.2.0 remains available at commit `6339479`.

### Fixed
* **σ → 0 limit**: the degenerate branch used `S >= K` instead of the forward
  moneyness and returned wrong, even negative, prices below σ = 1e-9.
* **Dividends in the hedge**: `q · Δ · S · dt` is now credited to the cash account; the old
  engine was biased by −0.29 on a 30-day ATM call on a 310 spot (t = −31.7) at q = 1.3 %.
* **Time grid**: the hedging step is `T / n_steps`; the separate `dt` argument, which could
  silently disagree with the paths, is gone.
* **Implied vol**: raises `ImpliedVolError` when the time value is below the price resolution
  instead of returning the lower bracket.
* **Input validation**: S, K > 0, T, σ ≥ 0, finite values, exact `"call"` / `"put"`.
* **Theta units**: every Greek is now a raw partial derivative (theta per year), which removes
  the factor-252 error of the old gamma / theta decomposition.
* README and notebook figures that did not match the code, and a non-reproduced number in
  the removed `NOTEBOOK_PATCHES.md`.

### Added
* Installable package `src/bspricer` (`pip install -e .`), pinned dependencies, MIT license.
* Exact P&L attribution of the hedge (initial mark, gamma, theta, carry, residual, costs),
  proportional transaction costs, separate selling and hedging volatilities, `variance_pnl`
  (dollar gamma × variance gap) and `kamal_derman_std`.
* `crr_price` (European and American CRR tree) and `mc_price` (exact sampling, antithetic option).
* `bspricer.backtest`: monthly short ATM option on real SPY closes, sold at the VIX.
* Frozen public data in `data/sample/` (SPY, VIX, 3-month T-bill) with SHA256 checksums.
* `scripts/run_results.py`: four results (replication error vs N, optimal rebalancing with costs,
  misspecified volatility, SPY backtest) written to `results/`, and the README result blocks
  generated from them.
* Test suite: identities, no-arbitrage bounds, limits, finite differences, PDE, CRR and Monte Carlo
  convergence orders, hedging oracle and attribution, regression on the frozen data, README and
  results consistency, notebook execution. ruff, mypy --strict and CI on Python 3.12–3.14.
* `notebooks/demo.ipynb`, an offline guided tour.

### Removed
* `bs_pricer.py` (split into modules), `bs_greeks_vec` (use `bs_greeks` with arrays),
  `delta_hedge_single_path` / `run_hedging_experiment(_vec)` (use `delta_hedge`),
  `requirements.txt`, `conftest.py`, `NOTEBOOK_PATCHES.md`, the legacy notebook and its HTML export.

## v0.2.0

### Added
* **Continuous dividend yield `q`** as a parameter to all pricing, Greeks,
  and hedging functions (default `q=0.0` preserves backward compatibility).
  Required for accurate SPY-based pricing — the q=0.013 dividend yield
  corrects a ~2.9% systematic mispricing on ATM 30-day calls.
* **`bs_implied_vol`** — implied volatility solver via Brent's method.
  Globally convergent, with explicit arbitrage-bound checks. Roundtrip
  recovers input vol to ~1e-8.
* **`bs_greeks_vec`** — fully vectorised Greeks accepting numpy arrays for
  S, K, sigma. The scalar `bs_greeks` is preserved as a thin wrapper.
* **`run_hedging_experiment_vec`** — vectorised hedging engine. Loops over
  time steps but parallelises across paths. Numerically identical to the
  scalar version (max abs diff < 1e-10 per path).
* **`tests/test_bs_pricer.py`** — 2000+ pytest assertions including:
  put-call parity, Black-Scholes-Merton PDE residual < 1e-9 over a
  parameter grid, MC vs analytical pricing under Q, IV roundtrip,
  vec/scalar consistency, dividend monotonicity, hedging symmetry.
* **`.github/workflows/ci.yml`** — CI on Python 3.10, 3.11, 3.12 running
  doctests + pytest.

### Changed
* `bs_pricer.py` module docstring extended to document the dividend
  convention and reference Merton (1973) for the dividend-yield extension.
* `bs_pde_residual` now accepts `option_type` and `q` and verifies the
  generalised PDE: `Theta + 0.5*sigma^2*S^2*Gamma + (r-q)*S*Delta - r*C = 0`.
* `bs_price` now coerces 0-d numpy results to Python `float` (was leaking
  `np.float64`, contradicting the type hint).
* `option_type` typed as `Literal["call", "put"]` for static checker support.
* `requirements.txt` switched from exact pins to `>=` constraints; pytest
  added.

### Fixed
* Module docstring previously claimed "All functions are vectorized where
  applicable" — `bs_greeks` was not. Now true with `bs_greeks_vec`.
* README and `requirements.txt` had divergent version numbers. Now aligned.
