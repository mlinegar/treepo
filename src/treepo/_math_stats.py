"""Pure-Python statistical distribution helpers with zero external dependencies.

Provides exact regularized incomplete beta, Beta PPF (Clopper--Pearson),
standard Normal CDF/PPF, and Student-t CDF/PPF (for integer and fractional
degrees of freedom) using only the Python standard library ``math`` module.
Keeping these helpers dependency-free preserves ``treepo``'s ``numpy``-only
core and lazy-import layer invariants.
"""

from __future__ import annotations

import math

_SQRT2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _betacf(x: float, a: float, b: float, *, max_iter: int = 400, eps: float = 1e-15) -> float:
    """Evaluate the continued fraction for the regularized incomplete beta."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def _log_gamma_ratio_half(x: float) -> float:
    """Compute ``lgamma(x + 0.5) - lgamma(x)`` without catastrophic cancellation."""
    if x < 50.0:
        return math.lgamma(x + 0.5) - math.lgamma(x)
    inv = 1.0 / x
    inv2 = inv * inv
    # Exact Stirling series for log(Gamma(x + 1/2) / Gamma(x))
    return (
        0.5 * math.log(x)
        - 0.125 * inv
        + (inv * inv2) / 192.0
        - (inv * inv2 * inv2) / 640.0
    )


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Return the regularized incomplete beta function ``I_x(a, b)``."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta shape parameters must be positive, got a={a!r}, b={b!r}.")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    if a == 0.5 and b >= 50.0:
        log_beta_inv = _log_gamma_ratio_half(b) - math.lgamma(0.5)
    elif b == 0.5 and a >= 50.0:
        log_beta_inv = _log_gamma_ratio_half(a) - math.lgamma(0.5)
    else:
        log_beta_inv = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)

    log_bt = log_beta_inv + a * math.log(x) + b * math.log1p(-x)
    bt = 0.0 if log_bt < -745.0 else math.exp(log_bt)

    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(x, a, b) / a
    else:
        val = 1.0 - bt * _betacf(1.0 - x, b, a) / b
    return min(1.0, max(0.0, val))


def beta_ppf(q: float, a: float, b: float) -> float:
    """Inverse CDF (quantile) of ``Beta(a, b)`` accurate to near machine precision."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta shape parameters must be positive, got a={a!r}, b={b!r}.")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"Quantile q must lie in [0, 1], got {q!r}.")
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return 1.0
    if a == 1.0:
        return float(-math.expm1(math.log1p(-q) / b))
    if b == 1.0:
        return float(math.exp(math.log(q) / a))

    lo = 0.0
    hi = 1.0
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if regularized_incomplete_beta(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def norm_cdf(z: float) -> float:
    """Standard normal CDF ``Phi(z)``."""
    return 0.5 * math.erfc(-float(z) / _SQRT2)


def _norm_ppf_tail(tail: float) -> float:
    """Positive quantile ``z > 0`` solving ``0.5 * erfc(z / sqrt(2)) = tail`` for ``tail in (0, 0.5)``."""
    lo = 0.0
    hi = 1.0
    while 0.5 * math.erfc(hi / _SQRT2) > tail:
        lo = hi
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(mid / _SQRT2) > tail:
            lo = mid
        else:
            hi = mid
    z = 0.5 * (lo + hi)
    # Newton polish steps using exact upper-tail residual (works down to tail ~ 1e-300).
    for _ in range(4):
        err = 0.5 * math.erfc(z / _SQRT2) - tail
        pdf = math.exp(-0.5 * z * z) / _SQRT_2PI
        if pdf <= 0.0:
            break
        step = err / pdf
        z_next = z + step
        if not (lo <= z_next <= hi):
            break
        z = z_next
        if abs(step) <= 1e-15 * max(1.0, abs(z)):
            break
    return float(z)


def norm_ppf(q: float) -> float:
    """Standard normal quantile ``Phi^{-1}(q)`` accurate to ~1e-15 across both tails."""
    if not (0.0 < q < 1.0):
        if q == 0.0:
            return float("-inf")
        if q == 1.0:
            return float("inf")
        raise ValueError(f"Quantile q must lie in [0, 1], got {q!r}.")
    if q == 0.5:
        return 0.0
    # Solve directly on tail = min(q, 1 - q) so small q < 0.5 never suffers
    # catastrophic cancellation in (1 - q).
    if q < 0.5:
        return float(-_norm_ppf_tail(float(q)))
    return float(_norm_ppf_tail(1.0 - float(q)))


def t_cdf(t: float, df: float) -> float:
    """Student-t CDF for any positive real degrees of freedom ``df > 0``."""
    nu = float(df)
    if not math.isfinite(nu) or nu <= 0.0:
        if math.isinf(nu) and nu > 0.0:
            return norm_cdf(t)
        raise ValueError(f"Degrees of freedom df must be positive, got {df!r}.")
    val = float(t)
    if val == 0.0:
        return 0.5
    if nu > 1e10:
        return norm_cdf(val)
    t2 = val * val
    if t2 <= nu:
        v = t2 / (nu + t2)
        central = regularized_incomplete_beta(v, 0.5, 0.5 * nu)
        return 0.5 + 0.5 * central if val > 0.0 else 0.5 - 0.5 * central
    u = nu / (nu + t2)
    tail = 0.5 * regularized_incomplete_beta(u, 0.5 * nu, 0.5)
    return 1.0 - tail if val > 0.0 else tail


def t_ppf(q: float, df: float) -> float:
    """Student-t quantile for any positive real degrees of freedom ``df > 0``."""
    nu = float(df)
    if not (math.isinf(nu) and nu > 0.0) and (not math.isfinite(nu) or nu <= 0.0):
        raise ValueError(f"Degrees of freedom df must be positive, got {df!r}.")
    if not (0.0 < q < 1.0):
        if q == 0.0:
            return float("-inf")
        if q == 1.0:
            return float("inf")
        raise ValueError(f"Quantile q must lie in [0, 1], got {q!r}.")
    if q == 0.5:
        return 0.0
    # Solve directly on tail = min(q, 1 - q) with sign so small q < 0.5 never
    # loses precision to (1 - q) cancellation.
    sign = -1.0 if q < 0.5 else 1.0
    tail = float(q) if q < 0.5 else (1.0 - float(q))

    if math.isinf(nu) or nu >= 1e10:
        return float(sign * _norm_ppf_tail(tail))
    if nu >= 1e5:
        z = _norm_ppf_tail(tail)
        z2 = z * z
        g1 = (z2 + 1.0) * z / 4.0
        g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0
        g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0
        return float(sign * (z + g1 / nu + g2 / (nu * nu) + g3 / (nu * nu * nu)))
    if nu == 1.0:
        return float(sign / math.tan(math.pi * tail))
    if nu == 2.0:
        return float(sign * (1.0 - 2.0 * tail) * math.sqrt(2.0 / (4.0 * tail * (1.0 - tail))))

    # Avoid cancellation across the full (nu, tail) plane:
    # Let v = t^2 / (nu + t^2) = 1 - u. Then I_v(1/2, nu/2) = 1 - 2*tail and
    # I_u(nu/2, 1/2) = 2*tail. Invert whichever of v or u lies in (0, 0.5].
    p_central = 1.0 - 2.0 * tail
    mid_prob = regularized_incomplete_beta(0.5, 0.5, 0.5 * nu)
    if p_central <= mid_prob:
        v = beta_ppf(p_central, 0.5, 0.5 * nu)
        return float(sign * math.sqrt(nu * v / max(1.0 - v, 1e-300)))
    u = beta_ppf(2.0 * tail, 0.5 * nu, 0.5)
    return float(sign * math.sqrt(nu * (1.0 - u) / max(u, 1e-300)))


__all__ = [
    "beta_ppf",
    "norm_cdf",
    "norm_ppf",
    "regularized_incomplete_beta",
    "t_cdf",
    "t_ppf",
]
