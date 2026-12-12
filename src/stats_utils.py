"""Statistics.

- Single rates: Wilson score interval (sensible at 0/N and N/N, where a bootstrap collapses to [0, 0]).
- Paired difference of two rates on the same questions: Newcombe (1998) hybrid score interval (method 10),
  which also stays sensible when there are no discordant pairs; exact McNemar p-value.
- Linear contrasts of several conditions (H2): paired bootstrap over questions.
- Power: exact power of the exact McNemar test for a given discordant share.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom
from statsmodels.stats.multitest import multipletests

B_DEFAULT = 10_000


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * binom.cdf(min(b, c), n, 0.5)))


def holm(pvals: list[float]) -> list[float]:
    if not pvals:
        return []
    return [float(p) for p in multipletests(pvals, method="holm")[1]]


def wilson_ci(k: float, n: float, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for k successes out of n (k may be a mean over templates times n)."""
    from scipy.stats import norm
    if n <= 0:
        return (np.nan, np.nan)
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    # clamp so the interval always contains p (floating-point error at p = 0 or 1)
    return float(min(p, max(0.0, mid - half))), float(max(p, min(1.0, mid + half)))


def rate_ci(x, alpha: float = 0.05) -> tuple[float, float]:
    """CI of a rate from per-question outcomes in [0, 1] (Wilson on their sum)."""
    x = np.asarray(x, dtype=float)
    return wilson_ci(float(x.sum()), len(x), alpha)


def newcombe_paired_ci(a, b, alpha: float = 0.05) -> tuple[float, float, float]:
    """Difference mean(a) - mean(b) of paired 0/1 outcomes with Newcombe's method-10 interval."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n = len(a)
    if n == 0:
        return np.nan, np.nan, np.nan
    n11 = int(((a == 1) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n00 = n - n11 - n10 - n01
    p1, p2 = (n11 + n10) / n, (n11 + n01) / n
    l1, u1 = wilson_ci(n11 + n10, n, alpha)
    l2, u2 = wilson_ci(n11 + n01, n, alpha)
    den = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
    phi = (n11 * n00 - n10 * n01) / np.sqrt(den) if den > 0 else 0.0
    d = p1 - p2
    lo = d - np.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = d + np.sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    return float(d), float(max(-1.0, lo)), float(min(1.0, hi))


def boot_mean_ci(x, B: int = B_DEFAULT, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, n, size=(B, n))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def boot_linear_ci(columns: list, weights: list[float], B: int = B_DEFAULT, seed: int = 0,
                   alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate and CI of sum_k w_k * mean(col_k), with columns aligned by question (paired bootstrap)."""
    X = np.column_stack([np.asarray(c, dtype=float) for c in columns])
    w = np.asarray(weights, dtype=float)
    n = X.shape[0]
    point = float((X.mean(axis=0) * w).sum())
    if n == 0:
        return point, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    stats = (X[idx].mean(axis=1) * w).sum(axis=1)
    return point, float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def paired_compare(a, b) -> dict:
    """a, b: 0/1 outcomes on the same questions. Difference = mean(a) - mean(b), Newcombe CI, exact McNemar."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n_ab = int(((a == 1) & (b == 0)).sum())   # a only
    n_ba = int(((a == 0) & (b == 1)).sum())   # b only
    diff, lo, hi = newcombe_paired_ci(a, b)
    return {"n": int(len(a)), "rate_a": float(a.mean()) if len(a) else np.nan, "rate_b": float(b.mean()) if len(b) else np.nan,
            "diff": diff, "ci_lo": lo, "ci_hi": hi, "a_only": n_ab, "b_only": n_ba, "p_exact": mcnemar_exact(n_ab, n_ba)}


def _mcnemar_thresholds(n: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """For k = 1..n discordant pairs: r_k = largest b with 2 * F(b; k, 1/2) <= alpha (-1 if none), i.e. the
    exact McNemar test rejects when min(b, c) <= r_k."""
    from scipy.stats import binom as _b
    k = np.arange(1, n + 1)
    b0 = _b.ppf(alpha / 2, k, 0.5)                    # smallest b with F(b) >= alpha/2
    r = np.where(2 * _b.cdf(b0, k, 0.5) <= alpha + 1e-12, b0, b0 - 1)
    return k, r


def mcnemar_power(d: float, p_disc: float, n: int, alpha: float = 0.05) -> float:
    """Exact power of the two-sided exact McNemar test with n pairs, discordant share p_disc and true
    paired difference d (the discordant pairs split (p_disc + d)/2 vs (p_disc - d)/2). Vectorized over k."""
    from scipy.stats import binom as _b
    if n <= 0 or p_disc <= 0 or abs(d) > p_disc:
        return np.nan
    q = 0.5 * (1 + d / p_disc)            # share of discordant pairs in the "a only" direction
    k, r = _mcnemar_thresholds(n, alpha)
    ok = r >= 0
    k, r = k[ok], r[ok]
    rej = _b.cdf(r, k, q) + _b.sf(k - r - 1, k, q)
    return float((_b.pmf(k, n, p_disc) * rej).sum())


def mde_from_discordance(p_disc: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest paired difference the exact McNemar test detects with the given power, assuming the observed
    discordant share (bisection; power rises with d). NaN when even the largest possible difference (= p_disc)
    does not reach that power."""
    if n <= 0 or not p_disc or np.isnan(p_disc) or p_disc <= 0:
        return np.nan
    if mcnemar_power(p_disc, p_disc, n, alpha) < power:
        return np.nan
    lo, hi = 0.0, float(p_disc)
    for _ in range(40):
        mid = (lo + hi) / 2
        if mcnemar_power(mid, p_disc, n, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi
