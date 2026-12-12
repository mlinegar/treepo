"""Pure-Python statistical distribution helpers with zero external dependencies.

Provides exact regularized incomplete beta, Beta PPF (Clopper--Pearson),
standard Normal CDF/PPF, and Student-t CDF/PPF (for integer and fractional
degrees of freedom) using only the Python standard library ``math`` module.
Keeping these helpers dependency-free preserves ``treepo``'s ``numpy``-only
core and lazy-import layer invariants.
"""

from __future__ import annotations

from functools import lru_cache
import math

_SQRT2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_LOG_GAMMA_HALF = math.lgamma(0.5)

# Acklam (2003) rational minimax coefficients for the standard normal quantile.
_ACKLAM_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_ACKLAM_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)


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


def _log_beta_inv(a: float, b: float) -> float:
    """Compute ``-log(B(a, b)) = lgamma(a + b) - lgamma(a) - lgamma(b)``."""
    # Avoid catastrophic cancellation in lgamma(a + b) - lgamma(b) when one
    # shape parameter is large and the other is small (e.g., Clopper--Pearson
    # with small x and large n, or Student-t with large df).
    small, large = (a, b) if a <= b else (b, a)
    if large >= 50.0 and small <= 32.0:
        if small == 0.5:
            return _log_gamma_ratio_half(large) - _LOG_GAMMA_HALF
        k_int = int(small)
        if small == float(k_int):
            ratio = 0.0
            for i in range(k_int):
                ratio += math.log(large + i)
            return ratio - math.lgamma(small)
        if small - 0.5 == float(k_int):
            ratio = _log_gamma_ratio_half(large)
            for i in range(k_int):
                ratio += math.log(large + 0.5 + i)
            return ratio - math.lgamma(small)
    return math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)


def _ibeta_sf_and_bt(
    x: float, a: float, b: float, log_beta_inv: float
) -> tuple[float, float, float]:
    """Return ``(I_x(a, b), 1 - I_x(a, b), bt)`` using a precomputed ``log_beta_inv``."""
    if x <= 0.0:
        return 0.0, 1.0, 0.0
    if x >= 1.0:
        return 1.0, 0.0, 0.0

    log_bt = log_beta_inv + a * math.log(x) + b * math.log1p(-x)
    bt = 0.0 if log_bt < -745.0 else math.exp(log_bt)

    if x < (a + 1.0) / (a + b + 2.0):
        cdf = min(1.0, max(0.0, bt * _betacf(x, a, b) / a))
        return cdf, 1.0 - cdf, bt
    sf = min(1.0, max(0.0, bt * _betacf(1.0 - x, b, a) / b))
    return 1.0 - sf, sf, bt


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Return the regularized incomplete beta function ``I_x(a, b)``."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta shape parameters must be positive, got a={a!r}, b={b!r}.")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    cdf, _, _ = _ibeta_sf_and_bt(x, a, b, _log_beta_inv(a, b))
    return cdf


def norm_cdf(z: float) -> float:
    """Standard normal CDF ``Phi(z)``."""
    return 0.5 * math.erfc(-float(z) / _SQRT2)


def _norm_ppf_tail(tail: float, *, central_offset: float | None = None) -> float:
    """Positive quantile ``z > 0`` solving ``0.5 * erfc(z / sqrt(2)) = tail`` for ``tail in (0, 0.5)``."""
    use_central = tail >= 0.25
    u_central = (0.5 - tail) if central_offset is None else central_offset
    if tail >= 0.02425:
        u = u_central
        r = u * u
        a = _ACKLAM_A
        b = _ACKLAM_B
        z = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * u
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(tail))
        c = _ACKLAM_C
        d = _ACKLAM_D
        z = -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )

    # Halley polish: use erf near the center (avoids 0.5 - tail cancellation)
    # and erfc in the tails (exact down to tail ~ 1e-300).
    max_steps = 1 if tail >= 1e-12 else 3
    for _ in range(max_steps):
        if use_central:
            err = u_central - 0.5 * math.erf(z / _SQRT2)
        else:
            err = 0.5 * math.erfc(z / _SQRT2) - tail
        if err == 0.0:
            break
        pdf = math.exp(-0.5 * z * z) / _SQRT_2PI
        if pdf <= 0.0:
            break
        u_step = err / pdf
        denom = 1.0 - 0.5 * z * u_step
        step = u_step / denom if denom > 0.2 else u_step
        z += step
        if abs(step) <= 1e-15 * max(1.0, abs(z)):
            break
    return float(z)


@lru_cache(maxsize=4096)
def _norm_ppf_cached(q: float) -> float:
    if q == 0.5:
        return 0.0
    if q < 0.5:
        return float(-_norm_ppf_tail(q, central_offset=0.5 - q))
    return float(_norm_ppf_tail(1.0 - q, central_offset=q - 0.5))


def norm_ppf(q: float) -> float:
    """Standard normal quantile ``Phi^{-1}(q)`` accurate to ~1e-15 across both tails."""
    qf = float(q)
    if not (0.0 < qf < 1.0):
        if qf == 0.0:
            return float("-inf")
        if qf == 1.0:
            return float("inf")
        raise ValueError(f"Quantile q must lie in [0, 1], got {q!r}.")
    return _norm_ppf_cached(qf)


def _beta_initial_guess(q: float, a: float, b: float) -> float:
    """AS109 / Carter / NR initial approximation for ``beta_ppf(q, a, b)``."""
    if a >= 1.0 and b >= 1.0:
        if q == 0.5:
            y = 0.0
        elif q < 0.5:
            y = -_norm_ppf_tail(q)
        else:
            y = _norm_ppf_tail(1.0 - q)
        r = (y * y - 3.0) / 6.0
        s = 1.0 / (a + a - 1.0)
        t = 1.0 / (b + b - 1.0)
        h = 2.0 / (s + t)
        w = y * math.sqrt(h + r) / h - (t - s) * (r + 5.0 / 6.0 - 2.0 / (3.0 * h))
        exp_arg = 2.0 * w
        if exp_arg > 500.0:
            x0 = 1e-200
        elif exp_arg < -500.0:
            x0 = 1.0 - 1e-15
        else:
            x0 = a / (a + b * math.exp(exp_arg))
    else:
        ab = a + b
        lna = math.log(a / ab)
        lnb = math.log(b / ab)
        t = math.exp(a * lna) / a
        u = math.exp(b * lnb) / b
        w = t + u
        if q < t / w:
            x0 = (a * w * q) ** (1.0 / a)
        else:
            x0 = 1.0 - (b * w * (1.0 - q)) ** (1.0 / b)
    if not math.isfinite(x0):
        return a / (a + b)
    return min(1.0 - 1e-15, max(1e-300, x0))


def _beta_ppf_core(
    q: float,
    a: float,
    b: float,
    *,
    x0: float | None = None,
    use_sf: bool = False,
    sf_target: float = 0.0,
) -> float:
    """Safeguarded Halley--Newton solver for ``I_x(a, b) = q`` (or ``1 - I_x = sf_target``)."""
    log_beta_inv = _log_beta_inv(a, b)
    x = _beta_initial_guess(q, a, b) if x0 is None else min(1.0 - 1e-15, max(1e-300, float(x0)))
    lo = 0.0
    hi = 1.0
    am1 = a - 1.0
    bm1 = b - 1.0
    target_scale = sf_target if use_sf else q
    err_tol = 1e-15 * max(target_scale, 1e-300)

    for _ in range(64):
        cdf, sf, bt = _ibeta_sf_and_bt(x, a, b, log_beta_inv)
        err = (sf_target - sf) if use_sf else (cdf - q)

        if err < 0.0:
            if x > lo:
                lo = x
        elif err > 0.0:
            if x < hi:
                hi = x
        else:
            return x

        if abs(err) <= err_tol or (hi - lo) <= 1e-15 * max(x, 1e-300):
            return x

        denom_x = x * (1.0 - x)
        pdf = (bt / denom_x) if (bt > 0.0 and denom_x > 0.0) else 0.0
        if pdf > 0.0:
            u = err / pdf
            curv = am1 / x - bm1 / (1.0 - x)
            h_denom = 1.0 - 0.5 * u * curv
            step = (u / h_denom) if (0.2 < h_denom < 5.0) else u
            x_new = x - step
            if lo < x_new < hi:
                x = x_new
                if abs(step) <= 1e-15 * max(x, 1e-300):
                    return x
                continue

        # Safeguarded bracket bisection (geometric mean when bracket spans many orders).
        if lo > 0.0 and hi / lo > 1e4:
            x = math.sqrt(lo * hi)
        elif lo == 0.0 and hi < 1e-6:
            x = 0.5 * hi
        else:
            x = 0.5 * (lo + hi)
        if x == lo or x == hi:
            break

    return 0.5 * (lo + hi)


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

    qf = float(q)
    af = float(a)
    bf = float(b)
    if qf > 0.5:
        sf_target = 1.0 - qf
        x0 = _beta_initial_guess(qf, af, bf)
        if x0 > 0.5:
            # Solve for the smaller complement y = 1 - x to avoid precision loss near x -> 1.
            return float(1.0 - _beta_ppf_core(sf_target, bf, af, x0=1.0 - x0))
        return float(_beta_ppf_core(qf, af, bf, x0=x0, use_sf=True, sf_target=sf_target))
    return float(_beta_ppf_core(qf, af, bf))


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
        cdf, sf, _ = _ibeta_sf_and_bt(v, 0.5, 0.5 * nu, _log_beta_inv(0.5, 0.5 * nu))
        if val > 0.0:
            return 1.0 - 0.5 * sf if sf < 0.5 else 0.5 + 0.5 * cdf
        return 0.5 * sf if sf < 0.5 else 0.5 - 0.5 * cdf
    u = nu / (nu + t2)
    tail = 0.5 * regularized_incomplete_beta(u, 0.5 * nu, 0.5)
    return 1.0 - tail if val > 0.0 else tail


@lru_cache(maxsize=4096)
def _t_ppf_cached(q: float, nu: float) -> float:
    if q == 0.5:
        return 0.0
    sign = -1.0 if q < 0.5 else 1.0
    tail = q if q < 0.5 else (1.0 - q)

    if math.isinf(nu) or nu >= 1e10:
        return float(sign * _norm_ppf_tail(tail))
    if nu == 1.0:
        return float(sign / math.tan(math.pi * tail))
    if nu == 2.0:
        return float(sign * (1.0 - 2.0 * tail) * math.sqrt(2.0 / (4.0 * tail * (1.0 - tail))))

    p_central = 2.0 * abs(q - 0.5)

    if nu >= 3.0:
        z = _norm_ppf_tail(tail)
        z2 = z * z
        g1 = (z2 + 1.0) * z * 0.25
        g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0
        g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0
        inv_nu = 1.0 / nu
        inv_nu2 = inv_nu * inv_nu
        t0 = z + g1 * inv_nu + g2 * inv_nu2 + g3 * inv_nu2 * inv_nu
        # When z^2 / nu is tiny and nu is large, 3-term Cornish--Fisher is exact to < 1e-15.
        if nu >= 1e5 and (z2 * inv_nu) < 1e-3:
            return float(sign * t0)
        t0_sq = t0 * t0
        if t0_sq <= nu:
            v0 = t0_sq / (nu + t0_sq)
            if tail < 0.25:
                v = _beta_ppf_core(
                    p_central, 0.5, 0.5 * nu, x0=v0, use_sf=True, sf_target=2.0 * tail
                )
            else:
                v = _beta_ppf_core(p_central, 0.5, 0.5 * nu, x0=v0)
            return float(sign * math.sqrt(nu * v / max(1.0 - v, 1e-300)))
        u0 = nu / (nu + t0_sq)
        u = _beta_ppf_core(2.0 * tail, 0.5 * nu, 0.5, x0=u0)
        return float(sign * math.sqrt(nu * (1.0 - u) / max(u, 1e-300)))

    # nu in (0, 3) \ {1, 2}: invert directly on the smaller beta branch.
    two_tail = 2.0 * tail
    if two_tail <= 0.5:
        u = _beta_ppf_core(two_tail, 0.5 * nu, 0.5)
        return float(sign * math.sqrt(nu * (1.0 - u) / max(u, 1e-300)))
    v = _beta_ppf_core(p_central, 0.5, 0.5 * nu)
    return float(sign * math.sqrt(nu * v / max(1.0 - v, 1e-300)))


def t_ppf(q: float, df: float) -> float:
    """Student-t quantile for any positive real degrees of freedom ``df > 0``."""
    nu = float(df)
    if not (math.isinf(nu) and nu > 0.0) and (not math.isfinite(nu) or nu <= 0.0):
        raise ValueError(f"Degrees of freedom df must be positive, got {df!r}.")
    qf = float(q)
    if not (0.0 < qf < 1.0):
        if qf == 0.0:
            return float("-inf")
        if qf == 1.0:
            return float("inf")
        raise ValueError(f"Quantile q must lie in [0, 1], got {q!r}.")
    return _t_ppf_cached(qf, nu)


__all__ = [
    "beta_ppf",
    "norm_cdf",
    "norm_ppf",
    "regularized_incomplete_beta",
    "t_cdf",
    "t_ppf",
]
