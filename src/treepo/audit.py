"""Call-level first-exit auditing and finite-sample risk bounds for C-Trees.

Provides core-light, ``numpy``-only statistical primitives for Audit 1:

- Exact pathwise first-exit indicators ``V_u`` and tree failure counts ``F_T``
  (:func:`compute_first_exit_indicators`), verifying the pathwise identity
  ``1{Z not~_eps X} <= 1{F_T >= 1} <= F_T``.
- Per-document Horvitz--Thompson call-audit totals with uncovered-call
  (``rho_{iu} = 0``) bias diagnostics (:func:`ht_document_failure_total`).
- Finite-sample upper confidence limits: Clopper--Pearson
  (:func:`clopper_pearson_upper`), document-detection UCL (:func:`detection_ucl`),
  single-call Binomial UCL & sample size (:func:`single_call_binomial_ucl`,
  :func:`single_call_zero_event_sample_size`), exact finite-population
  hypergeometric zero-event UCL & sample size
  (:func:`hypergeometric_zero_event_ucl`,
  :func:`hypergeometric_zero_event_sample_size`), Hoeffding
  (:func:`hoeffding_ucl`), Maurer--Pontil empirical Bernstein
  (:func:`empirical_bernstein_ucl`), Waudby-Smith--Ramdas betting UCL
  (:func:`wsr_betting_ucl`), exact binary-tree first-exit upper bound
  (:func:`max_first_exit_bound`), economic cost-boundary ratio
  (:func:`economic_cost_boundary_ratio`), and the minimax zero-failure floor
  (:func:`zero_failure_minimax_floor`).
- Label-free cross-tree disagreement lower bound with paired document-cluster
  bootstrap CI (:func:`cross_tree_disagreement_bound`).
- Per-document call-audit sampling over ``FitResult`` or persisted call-audit
  / tree-trace artifacts (:func:`sample_tree_call_audit`).
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from treepo._math_stats import beta_ppf


@dataclass(frozen=True)
class CallNode:
    """Single executed call in a compression tree (leaf, binary merge, or unary resummary).

    Attributes:
        node_id: Unique identifier for the call/node within the tree.
        sufficient: Whether the stored state ``s_u`` satisfies ``s_u ~_eps X_u``.
        children: Tuple of child ``node_id`` values. Empty for leaves, length 2
            for standard binary merges (including the root merge), or length 1
            for optional unary resummary calls (C2).
        height: Optional non-negative height in the tree (0 = leaf). Inferred
            automatically from ``children`` if omitted.
        is_root: Optional explicit root flag. If omitted across all nodes, the
            unique node with in-degree 0 is designated as the root.
        sampled: Optional indicator ``I_{iu}`` that a complete audit row was observed.
        inclusion_prob: Optional logged complete-row inclusion probability ``rho_{iu}``.
        error: Optional readout error ``d(f_hat(s_u), f_star(X_u))`` if recorded.
    """

    node_id: str
    sufficient: bool
    children: Tuple[str, ...] = ()
    height: Optional[int] = None
    is_root: Optional[bool] = None
    sampled: Optional[bool] = None
    inclusion_prob: Optional[float] = None
    error: Optional[float] = None

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_merge(self) -> bool:
        return len(self.children) >= 2

    @property
    def is_resummary(self) -> bool:
        return len(self.children) == 1


@dataclass(frozen=True)
class FirstExitResult:
    """Exact pathwise first-exit audit summary for a single compression tree."""

    root_id: str
    root_sufficient: bool
    root_insufficient: int
    v_indicators: Dict[str, int]
    eligible_indicators: Dict[str, int]
    node_heights: Dict[str, int]
    node_types: Dict[str, str]
    f_total: int
    f_leaf: int
    f_merge: int
    f_resummary: int
    n_calls: int
    n_leaves: int
    n_merges: int
    n_resummaries: int
    n_eligible_leaves: int
    n_eligible_merges: int
    n_eligible_resummaries: int
    by_height: Dict[int, Dict[str, int]]
    pathwise_identity_holds: bool
    repaired_after_failure: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HTDocumentFailureResult:
    """Horvitz--Thompson per-document first-exit failure total and diagnostics."""

    f_hat: float
    n_calls: int
    n_sampled: int
    n_observed_failures: int
    n_uncovered: int
    uncovered_indices: Tuple[int, ...]
    min_positive_rho: Optional[float]
    max_weight: Optional[float]
    mean_sampled_weight: Optional[float]
    covered_true_total: Optional[float]
    uncovered_true_failures: Optional[float]
    prop1_bias: Optional[float]
    true_total: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CrossTreeDisagreementResult:
    """Label-free lower bound on average root insufficiency from cross-tree disagreement."""

    eps: float
    threshold: float
    disagreement_rate: float
    lower_bound: float
    ci_low: float
    ci_high: float
    alpha: float
    n_obs: int
    n_clusters: int
    n_disagreements: int
    mean_abs_diff: float
    max_abs_diff: float
    n_boot: int
    seed: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TreeCallAuditSample:
    """Per-document probability sample of executed C-Tree calls with logged propensities."""

    rows: Tuple[Dict[str, Any], ...]
    sampled_rows: Tuple[Dict[str, Any], ...]
    by_doc: Dict[str, Tuple[Dict[str, Any], ...]]
    n_docs: int
    n_total_calls: int
    n_sampled_calls: int
    n_calls_requested: int
    rho_min: Optional[float]
    seed: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_docs": int(self.n_docs),
            "n_total_calls": int(self.n_total_calls),
            "n_sampled_calls": int(self.n_sampled_calls),
            "n_calls_requested": int(self.n_calls_requested),
            "rho_min": None if self.rho_min is None else float(self.rho_min),
            "seed": int(self.seed),
            "rows": [dict(r) for r in self.rows],
            "sampled_rows": [dict(r) for r in self.sampled_rows],
        }


def _coerce_call_node(rec: Union[CallNode, Mapping[str, Any]], idx: int) -> CallNode:
    if isinstance(rec, CallNode):
        return rec
    if not isinstance(rec, Mapping):
        raise TypeError(f"Expected CallNode or Mapping at index {idx}, got {type(rec)!r}")

    node_id = str(rec.get("node_id", rec.get("id", f"node_{idx}")))

    if "sufficient" in rec and rec["sufficient"] is not None:
        sufficient = bool(rec["sufficient"])
    elif "is_sufficient" in rec and rec["is_sufficient"] is not None:
        sufficient = bool(rec["is_sufficient"])
    elif "failed" in rec and rec["failed"] is not None:
        sufficient = not bool(rec["failed"])
    else:
        raise ValueError(
            f"Node {node_id!r} must specify 'sufficient' (or 'is_sufficient'/'failed')."
        )

    if "children" in rec and rec["children"] is not None:
        children = tuple(str(c) for c in rec["children"])
    elif "child_ids" in rec and rec["child_ids"] is not None:
        children = tuple(str(c) for c in rec["child_ids"])
    elif "left_id" in rec or "right_id" in rec:
        child_list = []
        if rec.get("left_id") is not None:
            child_list.append(str(rec["left_id"]))
        if rec.get("right_id") is not None:
            child_list.append(str(rec["right_id"]))
        children = tuple(child_list)
    elif rec.get("child_id") is not None:
        children = (str(rec["child_id"]),)
    else:
        children = ()

    height = int(rec["height"]) if rec.get("height") is not None else None
    is_root = bool(rec["is_root"]) if rec.get("is_root") is not None else None
    sampled = bool(rec["sampled"]) if rec.get("sampled") is not None else None
    inclusion_prob = (
        float(rec["inclusion_prob"]) if rec.get("inclusion_prob") is not None else None
    )
    error = float(rec["error"]) if rec.get("error") is not None else None

    return CallNode(
        node_id=node_id,
        sufficient=sufficient,
        children=children,
        height=height,
        is_root=is_root,
        sampled=sampled,
        inclusion_prob=inclusion_prob,
        error=error,
    )


def compute_first_exit_indicators(
    nodes: Sequence[Union[CallNode, Mapping[str, Any]]],
    *,
    verify_identity: bool = True,
) -> FirstExitResult:
    """Compute exact pathwise first-exit indicators ``V_u`` for a compression tree.

    - At a leaf ``u``, ``V_u = 1`` iff ``s_u`` is insufficient (``eligible = 1``).
    - At a binary merge ``u`` (including the root merge), ``u`` is eligible iff
      both children are sufficient; ``V_u = 1`` iff eligible and ``s_u`` is
      insufficient.
    - At an optional unary resummary ``u`` (C2), ``u`` is eligible iff its
      child is sufficient; ``V_u = 1`` iff eligible and ``s_u`` is insufficient.

    Verifies the exact pathwise identity:
        ``1{Z not~_eps X} <= 1{F_T >= 1} <= F_T``.
    """
    if not nodes:
        raise ValueError("Tree must contain at least one call node.")

    coerced = [_coerce_call_node(rec, i) for i, rec in enumerate(nodes)]
    by_id: Dict[str, CallNode] = {}
    for node in coerced:
        if node.node_id in by_id:
            raise ValueError(f"Duplicate node_id {node.node_id!r} in tree.")
        by_id[node.node_id] = node

    parent_count: Dict[str, int] = {nid: 0 for nid in by_id}
    for node in coerced:
        if len(node.children) > 2:
            raise ValueError(
                f"Node {node.node_id!r} has {len(node.children)} children; "
                "binary C-Trees support 0 (leaf), 1 (resummary), or 2 (merge) children."
            )
        if len(set(node.children)) != len(node.children):
            raise ValueError(
                f"Node {node.node_id!r} has duplicate child edges {node.children!r}."
            )
        for cid in node.children:
            if cid not in by_id:
                raise ValueError(
                    f"Node {node.node_id!r} references missing child {cid!r}."
                )
            parent_count[cid] += 1

    explicit_roots = [n.node_id for n in coerced if n.is_root is True]
    in_deg_zero = [nid for nid, deg in parent_count.items() if deg == 0]
    if len(explicit_roots) > 1:
        raise ValueError(f"Multiple nodes marked is_root=True: {explicit_roots}")
    if len(explicit_roots) == 1:
        root_id = explicit_roots[0]
        if parent_count[root_id] != 0:
            raise ValueError(
                f"Explicit root {root_id!r} has {parent_count[root_id]} parent(s)."
            )
    else:
        if len(in_deg_zero) != 1:
            raise ValueError(
                f"Expected a single unique root (in-degree 0), found {in_deg_zero}."
            )
        root_id = in_deg_zero[0]

    inferred_heights: Dict[str, int] = {}
    visiting: set[str] = set()

    def _compute_height(nid: str) -> int:
        if nid in inferred_heights:
            return inferred_heights[nid]
        if nid in visiting:
            raise ValueError(f"Cycle detected involving node {nid!r}.")
        visiting.add(nid)
        node = by_id[nid]
        if not node.children:
            h = 0
        else:
            h = 1 + max(_compute_height(cid) for cid in node.children)
        visiting.remove(nid)
        inferred_heights[nid] = h
        return h

    for nid in by_id:
        _compute_height(nid)

    reachable: set[str] = set()
    stack = [root_id]
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        stack.extend(by_id[cur].children)
    if len(reachable) != len(by_id):
        unreachable = sorted(set(by_id) - reachable)
        raise ValueError(
            f"Tree has nodes unreachable from root {root_id!r}: {unreachable}"
        )

    v_indicators: Dict[str, int] = {}
    eligible_indicators: Dict[str, int] = {}
    node_heights: Dict[str, int] = {}
    node_types: Dict[str, str] = {}
    by_height: Dict[int, Dict[str, int]] = {}

    f_leaf = 0
    f_merge = 0
    f_resummary = 0
    n_leaves = 0
    n_merges = 0
    n_resummaries = 0
    n_eligible_leaves = 0
    n_eligible_merges = 0
    n_eligible_resummaries = 0

    for node in coerced:
        nid = node.node_id
        h = node.height if node.height is not None else inferred_heights[nid]
        node_heights[nid] = h

        if node.is_leaf:
            ntype = "leaf"
            n_leaves += 1
            eligible = 1
            v = 0 if node.sufficient else 1
            n_eligible_leaves += 1
            f_leaf += v
        elif node.is_merge:
            ntype = "merge"
            n_merges += 1
            eligible = 1 if all(by_id[c].sufficient for c in node.children) else 0
            v = 1 if (eligible == 1 and not node.sufficient) else 0
            n_eligible_merges += eligible
            f_merge += v
        else:
            ntype = "resummary"
            n_resummaries += 1
            eligible = 1 if by_id[node.children[0]].sufficient else 0
            v = 1 if (eligible == 1 and not node.sufficient) else 0
            n_eligible_resummaries += eligible
            f_resummary += v

        node_types[nid] = ntype
        eligible_indicators[nid] = eligible
        v_indicators[nid] = v

        bucket = by_height.setdefault(
            h, {"n_calls": 0, "n_eligible": 0, "n_first_exit": 0, "n_insufficient": 0}
        )
        bucket["n_calls"] += 1
        bucket["n_eligible"] += eligible
        bucket["n_first_exit"] += v
        bucket["n_insufficient"] += 0 if node.sufficient else 1

    f_total = f_leaf + f_merge + f_resummary
    root_sufficient = by_id[root_id].sufficient
    root_insufficient = 0 if root_sufficient else 1
    any_first_exit = 1 if f_total >= 1 else 0
    identity_holds = root_insufficient <= any_first_exit <= f_total
    repaired_after_failure = bool(f_total >= 1 and root_sufficient)

    if verify_identity and not identity_holds:
        raise AssertionError(
            "First-exit pathwise identity violated: "
            f"root_insufficient={root_insufficient}, 1{{F_T>=1}}={any_first_exit}, F_T={f_total}."
        )

    return FirstExitResult(
        root_id=root_id,
        root_sufficient=root_sufficient,
        root_insufficient=root_insufficient,
        v_indicators=v_indicators,
        eligible_indicators=eligible_indicators,
        node_heights=node_heights,
        node_types=node_types,
        f_total=f_total,
        f_leaf=f_leaf,
        f_merge=f_merge,
        f_resummary=f_resummary,
        n_calls=len(coerced),
        n_leaves=n_leaves,
        n_merges=n_merges,
        n_resummaries=n_resummaries,
        n_eligible_leaves=n_eligible_leaves,
        n_eligible_merges=n_eligible_merges,
        n_eligible_resummaries=n_eligible_resummaries,
        by_height=dict(sorted(by_height.items())),
        pathwise_identity_holds=identity_holds,
        repaired_after_failure=repaired_after_failure,
    )


def ht_document_failure_total(
    v_indicators: Sequence[Union[int, float, None]],
    sampled_mask: Sequence[Union[bool, int]],
    inclusion_probs: Sequence[float],
) -> HTDocumentFailureResult:
    """Exact Horvitz--Thompson per-document first-exit total ``F_hat_i``.

    Calls with ``rho_{iu} == 0`` contribute zero to ``F_hat_i`` (and must have
    ``sampled_mask[u] == 0``). When ``v_indicators`` contains finite values on
    all calls, the exact uncovered-call bias ``-sum_{u: rho_{iu} == 0} V_{iu}``
    is also reported.
    """
    n = len(inclusion_probs)
    if len(v_indicators) != n or len(sampled_mask) != n:
        raise ValueError(
            "v_indicators, sampled_mask, and inclusion_probs must have equal length."
        )
    if n == 0:
        raise ValueError("Document must have at least one call.")

    rho = np.asarray(inclusion_probs, dtype=float)
    mask = np.asarray(sampled_mask, dtype=bool)
    if not np.all(np.isfinite(rho)) or np.any(rho < 0.0) or np.any(rho > 1.0):
        raise ValueError("inclusion_probs must be finite and lie in [0, 1].")

    uncovered_mask = rho == 0.0
    if np.any(mask & uncovered_mask):
        bad = np.where(mask & uncovered_mask)[0].tolist()
        raise ValueError(
            f"Sampled calls cannot have zero inclusion probability (indices {bad})."
        )

    v_arr = np.array(
        [np.nan if v is None else float(v) for v in v_indicators], dtype=float
    )
    if np.any(np.isinf(v_arr)):
        raise ValueError("v_indicators must not contain non-finite (+/-inf) values.")
    if not np.all(np.isfinite(v_arr[mask])):
        raise ValueError("Sampled calls must have finite non-null observed V_u indicators.")

    if np.any(mask):
        sampled_weights = 1.0 / rho[mask]
        f_hat = float(np.sum(v_arr[mask] * sampled_weights))
        n_obs_fail = int(np.sum(v_arr[mask] > 0.0))
        mean_sampled_w: Optional[float] = float(np.mean(sampled_weights))
    else:
        f_hat = 0.0
        n_obs_fail = 0
        mean_sampled_w = None

    pos_mask = rho > 0.0
    if np.any(pos_mask):
        min_pos_rho: Optional[float] = float(np.min(rho[pos_mask]))
        max_w: Optional[float] = float(1.0 / min_pos_rho)
    else:
        min_pos_rho = None
        max_w = None

    if not np.any(np.isnan(v_arr)):
        true_total: Optional[float] = float(np.sum(v_arr))
        covered_true: Optional[float] = float(np.sum(v_arr[pos_mask]))
        uncovered_true: Optional[float] = float(np.sum(v_arr[uncovered_mask]))
        prop1_bias: Optional[float] = -uncovered_true
    else:
        true_total = None
        covered_true = None
        uncovered_true = None
        prop1_bias = None

    return HTDocumentFailureResult(
        f_hat=f_hat,
        n_calls=n,
        n_sampled=int(np.sum(mask)),
        n_observed_failures=n_obs_fail,
        n_uncovered=int(np.sum(uncovered_mask)),
        uncovered_indices=tuple(int(i) for i in np.where(uncovered_mask)[0]),
        min_positive_rho=min_pos_rho,
        max_weight=max_w,
        mean_sampled_weight=mean_sampled_w,
        covered_true_total=covered_true,
        uncovered_true_failures=uncovered_true,
        prop1_bias=prop1_bias,
        true_total=true_total,
    )


def clopper_pearson_upper(x: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided ``(1 - alpha)`` Clopper--Pearson upper confidence limit.

    Computes ``p^+(x, n, alpha)`` for ``x ~ Binomial(n, p)``:
      - ``x == 0``: exact closed form ``1 - alpha ** (1 / n)``.
      - ``x == n``: exact ``1.0``.
      - ``0 < x < n``: ``Beta(x + 1, n - x)`` quantile at ``1 - alpha``.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}.")
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 0 or x > n:
        raise ValueError(f"x must be an integer in [0, {n}], got {x!r}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")

    x_int = int(x)
    n_int = int(n)
    if x_int == 0:
        return float(1.0 - alpha ** (1.0 / n_int))
    if x_int == n_int:
        return 1.0
    return float(beta_ppf(1.0 - float(alpha), float(x_int + 1), float(n_int - x_int)))


def detection_ucl(
    x: int,
    n: int,
    rho_min: float,
    alpha: float = 0.05,
) -> float:
    """Document-detection upper confidence limit on ``Pr(F_T >= 1)``.

    Computes ``delta^+_det = min(1, p^+(x, n, alpha) / rho_min)`` where ``x`` is
    the number of audited documents (out of ``n``) displaying at least one
    observed failure and every potentially failing call has complete-row
    inclusion probability at least ``rho_min > 0``.
    """
    if not (0.0 < rho_min <= 1.0):
        raise ValueError(f"rho_min must lie in (0, 1], got {rho_min!r}.")
    p_upper = clopper_pearson_upper(x=x, n=n, alpha=alpha)
    return float(min(1.0, p_upper / float(rho_min)))


def hoeffding_ucl(
    f_hats: Sequence[float],
    kappa: float,
    alpha: float = 0.05,
) -> float:
    """Hoeffding one-sided ``(1 - alpha)`` upper confidence limit on ``E[F_T]``.

    For i.i.d. bounded document totals ``0 <= F_hat_i <= kappa``:
        ``delta^+_H = mean(F_hat) + kappa * sqrt(log(1 / alpha) / (2 * n))``.
    """
    arr = np.asarray(f_hats, dtype=float)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError("f_hats must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("f_hats must contain only finite values.")
    if not math.isfinite(float(kappa)) or float(kappa) <= 0.0:
        raise ValueError(f"kappa must be finite and positive, got {kappa!r}.")
    if not math.isfinite(float(alpha)) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")
    if np.any(arr < -1e-12) or np.any(arr > kappa + 1e-12):
        raise ValueError(
            f"All f_hats must lie in [0, kappa={kappa}]; got [{arr.min()}, {arr.max()}]."
        )

    n = arr.size
    mean_val = float(np.mean(arr))
    margin = float(kappa) * math.sqrt(math.log(1.0 / alpha) / (2.0 * n))
    return float(mean_val + margin)


def empirical_bernstein_ucl(
    values: Sequence[float],
    upper_bound: float,
    alpha: float = 0.05,
) -> float:
    """Maurer & Pontil (2009, COLT, Thm. 4) empirical Bernstein one-sided UCL."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError("values must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must contain only finite values.")
    bound = float(upper_bound)
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError(f"upper_bound must be finite and positive, got {upper_bound!r}.")
    if not math.isfinite(float(alpha)) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")
    if np.any(arr < -1e-12) or np.any(arr > bound + 1e-12):
        raise ValueError(
            f"All values must lie in [0, upper_bound={bound}]; got [{arr.min()}, {arr.max()}]."
        )

    n = arr.size
    if n < 2:
        return bound
    mean_val = float(np.mean(arr))
    s2 = float(np.var(arr, ddof=1))
    ln_term = math.log(2.0 / alpha)
    margin = math.sqrt(2.0 * s2 * ln_term / n) + (7.0 * bound * ln_term) / (3.0 * (n - 1))
    return float(min(bound, mean_val + margin))


_WSR_ETAS = np.concatenate(
    [np.geomspace(1e-3, 0.95, 24), np.array([0.99, 1.0], dtype=float)]
)
_WSR_ETAS_COL = _WSR_ETAS[:, None]
_WSR_WEIGHTS = np.full(_WSR_ETAS.size, 0.75 / (_WSR_ETAS.size - 1), dtype=float)
_WSR_WEIGHTS[-1] = 0.25
_WSR_LOG_W = np.log(_WSR_WEIGHTS)


def _brent_upper_root(
    fn: Callable[[float], float],
    lo: float,
    hi: float,
    f_lo: float,
    f_hi: float,
    *,
    tol: float = 1e-14,
    max_iter: int = 100,
) -> float:
    """Return conservative upper bracket ``hi`` for root of monotone ``fn(m) = 0``.

    Invariant: ``fn(lo) < 0 <= fn(hi)`` throughout. Falls back to bisection while
    either endpoint is non-finite (``+/-inf``) and uses Dekker--Brent inverse
    quadratic / secant interpolation once both endpoints are finite.
    """
    a = lo
    fa = f_lo
    b = hi
    fb = f_hi

    # Bisect until both bracket endpoints have finite values so interpolation
    # never sees NaN/Inf arithmetic.
    iters = 0
    while (not math.isfinite(fa) or not math.isfinite(fb)) and iters < max_iter:
        if (b - a) <= tol * max(1.0, abs(b)):
            return b
        mid = 0.5 * (a + b)
        if mid == a or mid == b:
            return b
        fm = fn(mid)
        iters += 1
        if fm >= 0.0:
            b, fb = mid, fm
        else:
            a, fa = mid, fm

    if not math.isfinite(fa) or not math.isfinite(fb):
        return b

    # Maintain strict monotone bracket [lo_b, hi_b] with f(lo_b) < 0 <= f(hi_b)
    # alongside Brent's (a_b, b_b, c_b) iterates.
    lo_b, hi_b = a, b
    c, fc = a, fa
    d = b - a
    e = d

    while iters < max_iter:
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, fa = b, fb
            b, fb = c, fc
            c, fc = a, fa

        tol1 = 2.0 * 2.220446049250313e-16 * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or (hi_b - lo_b) <= tol * max(1.0, abs(hi_b)) or fb == 0.0:
            return hi_b

        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q_ratio = fa / fc
                r_ratio = fb / fc
                p = s * (
                    2.0 * xm * q_ratio * (q_ratio - r_ratio)
                    - (b - a) * (r_ratio - 1.0)
                )
                q = (q_ratio - 1.0) * (r_ratio - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            else:
                p = -p
            if 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d

        a, fa = b, fb
        if abs(d) > tol1:
            b = b + d
        else:
            b = b + (tol1 if xm > 0.0 else -tol1)

        # Keep probe strictly inside (lo_b, hi_b)
        if not (lo_b < b < hi_b):
            b = 0.5 * (lo_b + hi_b)
            d = e = b - a
            if b == lo_b or b == hi_b:
                return hi_b

        fb = fn(b)
        iters += 1
        if fb >= 0.0:
            if b < hi_b:
                hi_b = b
        else:
            if b > lo_b:
                lo_b = b
        if not math.isfinite(fb):
            # Re-bracket cleanly if probe landed in a singular region
            a, fa = lo_b, fn(lo_b)
            b, fb = hi_b, fn(hi_b)
            c, fc = a, fa
            d = e = b - a

    return hi_b


def wsr_betting_ucl(
    values: Sequence[float],
    upper_bound: float,
    alpha: float = 0.05,
    *,
    population_size: Optional[int] = None,
) -> float:
    """Waudby-Smith & Ramdas (2024, JRSS-B) finite-sample betting upper confidence limit."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError("values must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must contain only finite values.")
    bound = float(upper_bound)
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError(f"upper_bound must be finite and positive, got {upper_bound!r}.")
    if not math.isfinite(float(alpha)) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")
    if np.any(arr < -1e-12) or np.any(arr > bound + 1e-12):
        raise ValueError(
            f"All values must lie in [0, upper_bound={bound}]; got [{arr.min()}, {arr.max()}]."
        )

    n = arr.size
    if population_size is not None:
        if isinstance(population_size, bool) or not isinstance(
            population_size, (int, np.integer)
        ) or population_size < n:
            raise ValueError(
                f"population_size must be an integer >= n={n}, got {population_size!r}."
            )
        if int(population_size) == n:
            return float(np.mean(arr))

    x = np.clip(arr / bound, 0.0, 1.0)
    if np.all(x >= 1.0 - 1e-15):
        return bound

    thresh = math.log(1.0 / alpha)
    sum_x = float(np.sum(x))
    n_etas = _WSR_ETAS.size

    if population_size is not None:
        pop_n = int(population_size)
        det_hi = min(1.0, (sum_x + float(pop_n - n)) / float(pop_n))
        s_prev = np.concatenate([[0.0], np.cumsum(x[:-1])])
        inv_rem = 1.0 / (pop_n - np.arange(n)).astype(float)
        x_lt_one = x < 1.0 - 1e-15
        buf = np.empty((n_etas, n), dtype=float)
        pop_minus_n_tol = float(pop_n - n) + 1e-15

        def _log_wealth(m: float) -> float:
            if m >= det_hi:
                return float("inf")
            if pop_n * m - sum_x > pop_minus_n_tol:
                return float("inf")
            mu_t = (pop_n * m - s_prev) * inv_rem
            if float(mu_t.max()) > 1.0 + 1e-15:
                return float("inf")
            if float(mu_t.min()) < -1e-15:
                return float("-inf")
            np.clip(mu_t, 0.0, 1.0, out=mu_t)
            if np.any((mu_t >= 1.0 - 1e-15) & x_lt_one):
                return float("inf")
            inv_denom = 1.0 / np.maximum(1.0 - mu_t, 1e-15)
            scaled_diff = (mu_t - x) * inv_denom
            np.multiply(_WSR_ETAS_COL, scaled_diff[None, :], out=buf)
            np.add(buf, 1.0, out=buf)
            if float(buf.min()) < -1e-12:
                return float("-inf")
            np.maximum(buf, 0.0, out=buf)
            with np.errstate(divide="ignore"):
                np.log(buf, out=buf)
            log_prod = np.sum(buf, axis=1)
            log_prod += _WSR_LOG_W
            mx = float(np.max(log_prod))
            if not math.isfinite(mx):
                return mx
            return float(mx + math.log(float(np.sum(np.exp(log_prod - mx)))))
    else:
        det_hi = 1.0
        counts_f: Optional[np.ndarray] = None
        if n >= 32:
            x_u, counts_u = np.unique(x, return_counts=True)
            if x_u.size * 2 < n:
                x_row = x_u[None, :]
                counts_f = counts_u.astype(float)
            else:
                x_row = x[None, :]
        else:
            x_row = x[None, :]
        buf = np.empty((n_etas, x_row.shape[1]), dtype=float)

        def _log_wealth(m: float) -> float:
            if m >= det_hi:
                return float("inf")
            lam = _WSR_ETAS_COL * (1.0 / max(1.0 - m, 1e-15))
            diff = m - x_row
            np.multiply(lam, diff, out=buf)
            np.add(buf, 1.0, out=buf)
            if float(buf.min()) < -1e-12:
                return float("-inf")
            np.maximum(buf, 0.0, out=buf)
            with np.errstate(divide="ignore"):
                np.log(buf, out=buf)
            if counts_f is not None:
                log_prod = buf @ counts_f
            else:
                log_prod = np.sum(buf, axis=1)
            log_prod += _WSR_LOG_W
            mx = float(np.max(log_prod))
            if not math.isfinite(mx):
                return mx
            return float(mx + math.log(float(np.sum(np.exp(log_prod - mx)))))

    lo = sum_x / float(n)
    hi = det_hi
    if hi <= lo + 1e-15:
        return float(min(bound, hi * bound))

    hi_probe = hi - 1e-12
    if hi_probe <= lo:
        hi_probe = 0.5 * (lo + hi)
    f_hi_probe = _log_wealth(hi_probe) - thresh
    if f_hi_probe < 0.0:
        return float(min(bound, hi * bound))

    f_lo = _log_wealth(lo) - thresh
    if f_lo >= 0.0:
        return float(min(bound, lo * bound))

    root_hi = _brent_upper_root(
        lambda m: _log_wealth(m) - thresh,
        lo,
        hi_probe,
        f_lo,
        f_hi_probe,
        tol=1e-14,
    )
    return float(min(bound, root_hi * bound))


def zero_failure_minimax_floor(
    f_max: float,
    n: int,
    alpha: float = 0.05,
) -> float:
    """Minimax zero-failure lower bound on any valid ``(1 - alpha)`` UCL for ``E[F_T]``.

    Returns ``F_max * (1 - alpha ** (1 / n))``.
    """
    if not math.isfinite(float(f_max)) or float(f_max) < 0.0:
        raise ValueError(f"f_max must be finite and non-negative, got {f_max!r}.")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}.")
    if not math.isfinite(float(alpha)) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")
    return float(f_max) * float(1.0 - alpha ** (1.0 / int(n)))


def max_first_exit_bound(n_leaves: int, *, allow_repair: bool = True) -> int:
    """Exact worst-case bound on first-exit failures ``F_T`` in a binary tree.

    Args:
        n_leaves: Number of leaves ``L >= 1`` in the binary compression tree.
        allow_repair: When ``False`` (monotone / exact-merge trees without
            downstream repair), first-exit failures form an antichain so
            ``F_T <= L``. When ``True`` (general binary trees where an
            insufficient child may be repaired upstream), ``F_T`` is bounded
            by the maximum independent set size of a binary tree with ``L``
            leaves, ``floor((4 * L - 1) / 3)`` (e.g., ``85`` for ``L = 64``).
    """
    if isinstance(n_leaves, bool) or not isinstance(n_leaves, (int, np.integer)) or n_leaves < 1:
        raise ValueError(f"n_leaves must be an integer >= 1, got {n_leaves!r}.")
    leaves = int(n_leaves)
    if not allow_repair:
        return leaves
    return (4 * leaves - 1) // 3


def single_call_binomial_ucl(
    n_failures: int,
    n_docs: int,
    max_auditable_calls: int,
    alpha: float = 0.05,
) -> float:
    """Exact 1-call-per-document Binomial UCL on ``E[F_T]`` (``F_bar``).

    When each audited document draws 1 call uniformly from at most
    ``M = max_auditable_calls`` auditable calls, the observed binary failure
    indicator follows ``Bernoulli(p)`` with ``E[F_T] <= M * p``. Returns
    ``min(M, M * clopper_pearson_upper(n_failures, n_docs, alpha))``.
    """
    if (
        isinstance(max_auditable_calls, bool)
        or not isinstance(max_auditable_calls, (int, np.integer))
        or max_auditable_calls < 1
    ):
        raise ValueError(
            f"max_auditable_calls must be an integer >= 1, got {max_auditable_calls!r}."
        )
    p_upper = clopper_pearson_upper(x=n_failures, n=n_docs, alpha=alpha)
    bound = float(int(max_auditable_calls))
    return float(min(bound, bound * p_upper))


def single_call_zero_event_sample_size(
    max_auditable_calls: int,
    target_delta: float,
    alpha: float = 0.05,
) -> int:
    """Smallest document count ``n`` achieving ``single_call_binomial_ucl(0, n, M, alpha) <= target_delta``.

    Attains the Proposition 2(iii) minimax zero-failure floor (e.g., ``1916``
    for ``M = 64`` exact-merge leaves and ``3804`` for ``M = 127`` calls at
    ``target_delta = 0.10, alpha = 0.05``).
    """
    if (
        isinstance(max_auditable_calls, bool)
        or not isinstance(max_auditable_calls, (int, np.integer))
        or max_auditable_calls < 1
    ):
        raise ValueError(
            f"max_auditable_calls must be an integer >= 1, got {max_auditable_calls!r}."
        )
    if not math.isfinite(float(target_delta)) or float(target_delta) <= 0.0:
        raise ValueError(f"target_delta must be finite and positive, got {target_delta!r}.")
    if not math.isfinite(float(alpha)) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")

    m_int = int(max_auditable_calls)
    delta = float(target_delta)
    if delta >= float(m_int):
        return 1
    p_req = delta / float(m_int)
    n = max(1, int(math.ceil(math.log(float(alpha)) / math.log1p(-p_req))))
    while n > 1 and single_call_binomial_ucl(0, n - 1, m_int, alpha=alpha) <= delta:
        n -= 1
    while single_call_binomial_ucl(0, n, m_int, alpha=alpha) > delta:
        n += 1
    return int(n)


def _hypergeom_log_p0(pop_n: int, n_bad: int, n_draw: int) -> float:
    """Exact ``log Pr(HyperGeom(pop_n, n_bad, n_draw) == 0)``."""
    if n_bad <= 0:
        return 0.0
    if n_bad > pop_n - n_draw:
        return float("-inf")
    return (
        math.lgamma(pop_n - n_bad + 1)
        - math.lgamma(pop_n - n_bad - n_draw + 1)
        - math.lgamma(pop_n + 1)
        + math.lgamma(pop_n - n_draw + 1)
    )


def hypergeometric_zero_event_ucl(
    n_docs: int,
    population_size: int,
    alpha: float = 0.05,
) -> float:
    """Exact finite-population WOR root-checking UCL at zero observed failures.

    Given ``x = 0`` observed failures in an SRSWOR sample of ``n_docs`` documents
    from a corpus of ``N = population_size`` documents, returns ``D^+ / N`` where
    ``D^+`` is the largest integer count of failing documents in ``{0, ..., N - n}``
    with ``Pr(HyperGeom(N, D^+, n) = 0) > alpha``.
    """
    if (
        isinstance(population_size, bool)
        or not isinstance(population_size, (int, np.integer))
        or population_size < 1
    ):
        raise ValueError(
            f"population_size must be an integer >= 1, got {population_size!r}."
        )
    pop_n = int(population_size)
    if (
        isinstance(n_docs, bool)
        or not isinstance(n_docs, (int, np.integer))
        or n_docs < 1
        or n_docs > pop_n
    ):
        raise ValueError(
            f"n_docs must be an integer in [1, {pop_n}], got {n_docs!r}."
        )
    if not math.isfinite(float(alpha)) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")

    n_int = int(n_docs)
    if n_int == pop_n:
        return 0.0

    log_alpha = math.log(float(alpha))
    lo = 0
    hi = pop_n - n_int
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _hypergeom_log_p0(pop_n, mid, n_int) > log_alpha:
            lo = mid
        else:
            hi = mid - 1
    return float(lo) / float(pop_n)


def hypergeometric_zero_event_sample_size(
    population_size: int,
    target_delta: float,
    alpha: float = 0.05,
) -> int:
    """Smallest SRSWOR sample size ``n`` achieving ``hypergeometric_zero_event_ucl(n, N, alpha) <= target_delta``."""
    if (
        isinstance(population_size, bool)
        or not isinstance(population_size, (int, np.integer))
        or population_size < 1
    ):
        raise ValueError(
            f"population_size must be an integer >= 1, got {population_size!r}."
        )
    if not math.isfinite(float(target_delta)) or not (0.0 <= float(target_delta) <= 1.0):
        raise ValueError(f"target_delta must lie in [0, 1], got {target_delta!r}.")
    if not math.isfinite(float(alpha)) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")

    pop_n = int(population_size)
    delta = float(target_delta)
    if delta >= 1.0:
        return 1
    if delta == 0.0:
        return pop_n

    lo = 1
    hi = pop_n
    while lo < hi:
        mid = (lo + hi) // 2
        if hypergeometric_zero_event_ucl(mid, pop_n, alpha=alpha) <= delta + 1e-15:
            hi = mid
        else:
            lo = mid + 1
    return int(lo)


def economic_cost_boundary_ratio(
    rho: float,
    target_delta: float,
    audit_cost_per_doc: float,
    root_cost: float,
) -> float:
    """Cost-efficiency boundary ratio ``psi(rho; delta) * (C_aud / c_root)``.

    Computes ``psi(rho; delta) = rho * ln(1 / (1 - delta)) / ln(1 / (1 - rho * delta))``
    scaled by the per-document audit-to-root cost ratio ``audit_cost_per_doc / root_cost``.
    Values below ``1.0`` indicate call-level auditing is strictly cheaper than direct
    root-level checking at the same zero-event certification target ``target_delta``.
    """
    rho_f = float(rho)
    delta_f = float(target_delta)
    c_aud = float(audit_cost_per_doc)
    c_root = float(root_cost)
    if not math.isfinite(rho_f) or not (0.0 < rho_f <= 1.0):
        raise ValueError(f"rho must lie in (0, 1], got {rho!r}.")
    if not math.isfinite(delta_f) or not (0.0 < delta_f < 1.0):
        raise ValueError(f"target_delta must lie in (0, 1), got {target_delta!r}.")
    if not math.isfinite(c_aud) or c_aud < 0.0:
        raise ValueError(f"audit_cost_per_doc must be finite and >= 0, got {audit_cost_per_doc!r}.")
    if not math.isfinite(c_root) or c_root <= 0.0:
        raise ValueError(f"root_cost must be finite and positive, got {root_cost!r}.")

    if rho_f == 1.0:
        psi = 1.0
    else:
        psi = (rho_f * (-math.log1p(-delta_f))) / (-math.log1p(-rho_f * delta_f))
    return float(psi * (c_aud / c_root))


def cross_tree_disagreement_bound(
    preds_a: Sequence[float],
    preds_b: Sequence[float],
    eps: float,
    doc_clusters: Optional[Sequence[Any]] = None,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> CrossTreeDisagreementResult:
    """Label-free lower bound on average root insufficiency from cross-tree disagreement.

    Computes ``L_hat(eps) = 0.5 * Pr_hat(|a - b| > 2 * eps)`` together with a
    paired document-cluster percentile bootstrap confidence interval.
    """
    a = np.asarray(preds_a, dtype=float)
    b = np.asarray(preds_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError("preds_a and preds_b must be 1D sequences of equal length.")
    if a.size < 1:
        raise ValueError("preds_a and preds_b must be non-empty.")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("preds_a and preds_b must contain only finite values.")
    if not math.isfinite(float(eps)) or float(eps) < 0.0:
        raise ValueError(f"eps must be finite and non-negative, got {eps!r}.")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot!r}.")
    if not math.isfinite(float(alpha)) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")

    diffs = np.abs(a - b)
    threshold = 2.0 * float(eps)
    disagree = (diffs > threshold).astype(float)
    disagreement_rate = float(np.mean(disagree))
    lower_bound = 0.5 * disagreement_rate

    if doc_clusters is None:
        cluster_counts = np.ones(a.size, dtype=float)
        cluster_disagree_sums = disagree
        n_clusters = int(a.size)
    else:
        if len(doc_clusters) != a.size:
            raise ValueError("doc_clusters must have the same length as preds_a.")
        cluster_to_idx: Dict[Any, int] = {}
        counts_list: List[int] = []
        sums_list: List[float] = []
        for cid, dval in zip(doc_clusters, disagree):
            idx = cluster_to_idx.get(cid)
            if idx is None:
                cluster_to_idx[cid] = len(counts_list)
                counts_list.append(1)
                sums_list.append(float(dval))
            else:
                counts_list[idx] += 1
                sums_list[idx] += float(dval)
        cluster_counts = np.asarray(counts_list, dtype=float)
        cluster_disagree_sums = np.asarray(sums_list, dtype=float)
        n_clusters = len(counts_list)

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_clusters, size=(int(n_boot), n_clusters))
    boot_num = np.sum(cluster_disagree_sums[boot_idx], axis=1)
    boot_den = np.sum(cluster_counts[boot_idx], axis=1)
    boot_lb = 0.5 * (boot_num / boot_den)

    ci_low = float(np.quantile(boot_lb, alpha / 2.0))
    ci_high = float(np.quantile(boot_lb, 1.0 - alpha / 2.0))

    return CrossTreeDisagreementResult(
        eps=float(eps),
        threshold=threshold,
        disagreement_rate=disagreement_rate,
        lower_bound=lower_bound,
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=float(alpha),
        n_obs=int(a.size),
        n_clusters=n_clusters,
        n_disagreements=int(np.sum(disagree)),
        mean_abs_diff=float(np.mean(diffs)),
        max_abs_diff=float(np.max(diffs)),
        n_boot=int(n_boot),
        seed=int(seed),
    )


def _read_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _expand_trace_to_call_rows(trace: Any) -> List[Dict[str, Any]]:
    payload = trace.to_dict() if hasattr(trace, "to_dict") else dict(trace)
    doc_id = str(payload.get("doc_id") or payload.get("tree_id") or "doc")
    tree_id = str(payload.get("tree_id") or doc_id)
    nodes = list(payload.get("nodes") or ())
    out: List[Dict[str, Any]] = []
    for node in nodes:
        nm = node.to_dict() if hasattr(node, "to_dict") else dict(node)
        out.append(
            {
                "doc_id": doc_id,
                "tree_id": tree_id,
                "node_id": str(nm.get("node_id") or ""),
                "height": int(nm.get("height") or 0),
                "depth": int(nm.get("depth") or 0),
                "call_kind": str(nm.get("call_kind") or "leaf"),
                "is_root": bool(nm.get("is_root", False)),
                "child_ids": list(nm.get("child_ids") or ()),
                "text_summary": str(nm.get("text_summary") or ""),
                "summary_token_len": int(nm.get("summary_token_len") or 0),
                "prompt_tokens": int(nm.get("prompt_tokens") or 0),
                "completion_tokens": int(nm.get("completion_tokens") or 0),
                "total_tokens": int(nm.get("total_tokens") or 0),
                "bypass": nm.get("bypass"),
                "meta_refusal_detected": bool(nm.get("meta_refusal_detected", False)),
            }
        )
    return out


def _extract_call_audit_rows(fit_or_traces: Any) -> List[Dict[str, Any]]:
    if isinstance(fit_or_traces, (str, Path)):
        raw = _read_jsonl_records(Path(fit_or_traces))
        if raw and "nodes" in raw[0] and "node_id" not in raw[0]:
            expanded: List[Dict[str, Any]] = []
            for item in raw:
                expanded.extend(_expand_trace_to_call_rows(item))
            return expanded
        return [dict(item) for item in raw]

    # FitResult-like object
    if hasattr(fit_or_traces, "history") or hasattr(fit_or_traces, "artifacts"):
        history = list(getattr(fit_or_traces, "history", None) or ())
        if history:
            last = history[-1]
            if isinstance(last, Mapping):
                extra = last.get("extra")
                if isinstance(extra, Mapping):
                    audit_rows = extra.get("call_audit_records")
                    if audit_rows:
                        return [dict(r) for r in audit_rows]
                    traces = extra.get("tree_traces")
                    if traces:
                        expanded = []
                        for tr in traces:
                            expanded.extend(_expand_trace_to_call_rows(tr))
                        return expanded
        artifacts = getattr(fit_or_traces, "artifacts", None)
        if isinstance(artifacts, Mapping):
            audit_files = list(artifacts.get("call_audit_records") or ())
            if audit_files:
                return _extract_call_audit_rows(Path(str(audit_files[-1])))
            trace_files = list(artifacts.get("tree_traces") or ())
            if trace_files:
                return _extract_call_audit_rows(Path(str(trace_files[-1])))
        return []

    items = list(fit_or_traces or ())
    if not items:
        return []
    first = items[0]
    if hasattr(first, "nodes") or (
        isinstance(first, Mapping) and "nodes" in first and "node_id" not in first
    ):
        expanded = []
        for tr in items:
            expanded.extend(_expand_trace_to_call_rows(tr))
        return expanded
    return [item.to_dict() if hasattr(item, "to_dict") else dict(item) for item in items]


def sample_tree_call_audit(
    fit_or_traces: Any,
    *,
    n_calls: int = 10,
    seed: int = 0,
    include_bypassed: bool = True,
) -> TreeCallAuditSample:
    """Draw a per-document SRSWOR call-audit sample with logged inclusion probabilities.

    Accepts a ``FitResult``, a sequence of call-audit rows or ``TreeExecutionTrace``
    records, or a path to a persisted ``call_audit.jsonl`` / ``tree_traces.jsonl``
    file. For each document ``i`` with ``K_i`` calls, samples ``m_i = min(n_calls, K_i)``
    calls uniformly without replacement and logs exact ``inclusion_prob = m_i / K_i``.
    """
    if isinstance(n_calls, bool) or not isinstance(n_calls, (int, np.integer)) or n_calls < 1:
        raise ValueError(f"n_calls must be an integer >= 1, got {n_calls!r}.")

    raw_rows = _extract_call_audit_rows(fit_or_traces)
    if not include_bypassed:
        raw_rows = [r for r in raw_rows if not r.get("bypass")]
    if not raw_rows:
        raise ValueError(
            "No per-call audit records found; pass a FitResult with tree traces / "
            "call_audit_records, a sequence of call rows, or a JSONL path."
        )

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for idx, row in enumerate(raw_rows):
        doc_key = str(row.get("tree_id") or row.get("doc_id") or f"doc_{idx}")
        grouped.setdefault(doc_key, []).append(dict(row))

    rng = np.random.default_rng(int(seed))
    all_rows: List[Dict[str, Any]] = []
    sampled_rows: List[Dict[str, Any]] = []
    by_doc: Dict[str, Tuple[Dict[str, Any], ...]] = {}
    min_rho: Optional[float] = None

    for doc_key, doc_rows in grouped.items():
        k_i = len(doc_rows)
        m_i = min(int(n_calls), k_i)
        rho_i = float(m_i) / float(k_i)
        min_rho = rho_i if min_rho is None else min(min_rho, rho_i)
        chosen = set(int(j) for j in rng.choice(k_i, size=m_i, replace=False).tolist())
        annotated: List[Dict[str, Any]] = []
        for j, row in enumerate(doc_rows):
            rec = dict(row)
            is_sampled = j in chosen
            rec["sampled"] = is_sampled
            rec["inclusion_prob"] = rho_i
            rec["doc_call_count"] = k_i
            annotated.append(rec)
            all_rows.append(rec)
            if is_sampled:
                sampled_rows.append(rec)
        by_doc[doc_key] = tuple(annotated)

    return TreeCallAuditSample(
        rows=tuple(all_rows),
        sampled_rows=tuple(sampled_rows),
        by_doc=by_doc,
        n_docs=len(grouped),
        n_total_calls=len(all_rows),
        n_sampled_calls=len(sampled_rows),
        n_calls_requested=int(n_calls),
        rho_min=min_rho,
        seed=int(seed),
    )


__all__ = [
    "CallNode",
    "CrossTreeDisagreementResult",
    "FirstExitResult",
    "HTDocumentFailureResult",
    "TreeCallAuditSample",
    "clopper_pearson_upper",
    "compute_first_exit_indicators",
    "cross_tree_disagreement_bound",
    "detection_ucl",
    "economic_cost_boundary_ratio",
    "empirical_bernstein_ucl",
    "hoeffding_ucl",
    "ht_document_failure_total",
    "hypergeometric_zero_event_sample_size",
    "hypergeometric_zero_event_ucl",
    "max_first_exit_bound",
    "sample_tree_call_audit",
    "single_call_binomial_ucl",
    "single_call_zero_event_sample_size",
    "wsr_betting_ucl",
    "zero_failure_minimax_floor",
]
