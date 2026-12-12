"""Canonical scalar local-law and audit-row arithmetic.

This module owns C1/C2/C3 row validation, corrected local-law losses, and
influence-weighted audit overlap. Training code wraps these in tensors; the
scalar dataclasses here stay the source of truth, so propensities and
overlap semantics stay consistent across the package.

Rows may be semantic witnesses, calibrated separating probes, or scalar
readout proxies. The arithmetic cannot infer which. A law-kind tag or a small
sampled objective therefore does not by itself prove universal relational law
closure or turn a point estimate into a root-error bound.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from treepo.common import MIN_PROPENSITY, finite_float

if TYPE_CHECKING:
    from treepo.certificate import TwoChannelResidual, UnifiedLearningErrorCertificate

LOCAL_LAW_OBJECTIVE_CORRECTED = "corrected_local_law"
LOCAL_LAW_OBJECTIVE_SAMPLED_IPW = "sampled_ipw"
LOCAL_LAW_OBJECTIVE_MODES = (
    LOCAL_LAW_OBJECTIVE_CORRECTED,
    LOCAL_LAW_OBJECTIVE_SAMPLED_IPW,
)


class LawKind(str, Enum):
    C1_LEAF = "leaf_preservation"
    C2_IDEMPOTENCE = "on_range_idempotence"
    C3_MERGE = "merge_preservation"

    @classmethod
    def from_value(cls, value: str | "LawKind") -> "LawKind":
        if isinstance(value, LawKind):
            return value
        normalized = str(value or "").strip().lower()
        if normalized in LAW_KIND_ALIASES:
            return LAW_KIND_ALIASES[normalized]
        return cls(normalized)


# Three spellings per law: the paper's C-conditions, the Lean L-numbering
# (L1=leaf, L2=merge, L3=idempotence), and the Lean `LocalLawChannel`
# constructor names (c1_leaf / c2_idempotence / c3_merge). The enum values
# are the canonical long names. This table is the single alias source;
# `treepo.objective` routes through it rather than keeping its own copy.
LAW_KIND_ALIASES: dict[str, LawKind] = {
    "c1": LawKind.C1_LEAF,
    "l1": LawKind.C1_LEAF,
    "c1_leaf": LawKind.C1_LEAF,
    "c2": LawKind.C2_IDEMPOTENCE,
    "l3": LawKind.C2_IDEMPOTENCE,
    "c2_idempotence": LawKind.C2_IDEMPOTENCE,
    "c3": LawKind.C3_MERGE,
    "l2": LawKind.C3_MERGE,
    "c3_merge": LawKind.C3_MERGE,
}

def normalize_local_law_objective_mode(mode: str) -> str:
    normalized = str(mode or LOCAL_LAW_OBJECTIVE_CORRECTED).strip().lower()
    if normalized == "corrected":
        normalized = LOCAL_LAW_OBJECTIVE_CORRECTED
    if normalized not in LOCAL_LAW_OBJECTIVE_MODES:
        raise ValueError(
            f"unknown local-law objective mode {mode!r}; expected one of "
            f"{LOCAL_LAW_OBJECTIVE_MODES}"
        )
    return normalized


def corrected_local_law_loss(
    *,
    proxy_loss: float,
    oracle_loss: float | None,
    observed: bool,
    propensity: float,
    min_propensity: float = MIN_PROPENSITY,
) -> float:
    """Return ``proxy + R / pi * (oracle - proxy)`` for one scalar row."""

    proxy = finite_float(proxy_loss, name="proxy_loss")
    if not bool(observed):
        return proxy
    if oracle_loss is None:
        raise ValueError("observed corrected local-law rows require oracle_loss")
    oracle = finite_float(oracle_loss, name="oracle_loss")
    pi = finite_float(propensity, name="propensity")
    min_pi = max(finite_float(min_propensity, name="min_propensity"), MIN_PROPENSITY)
    if pi <= 0.0 or pi > 1.0:
        raise ValueError(f"observed local-law propensity must be in (0, 1], got {propensity!r}")
    return float(proxy + (oracle - proxy) / max(min_pi, pi))


@dataclass(frozen=True)
class LocalLawAuditRow:
    """One local-law-targeted audit/evidence row.

    ``propensity`` is the logged design inclusion probability and must be
    positive for every row, regardless of whether ``observed`` is true.
    ``observed`` is only the realized sampling indicator. ``effective_propensity``
    is the clipped numerical value used in denominators and may differ from the
    logged design value only when clipping metadata is recorded by the caller.

    Cross-family row conventions (every built-in statistic follows these):

    - ``proxy_loss`` is any non-negative violation magnitude — a squared
      error for regression-style checks, or a 0/1 indicator for exact-state
      checks (0 = the law holds). ``metadata["check"]`` names the concrete
      statistic. Callers should also record ``metadata["evidence_kind"]`` as
      a semantic witness, separating probe, or readout proxy. Historical
      artifacts may contain C3A/C3B facet names; those are path diagnostics,
      not separate semantic C3 laws.
    - ``depth`` follows the canonical schedule (:mod:`treepo.schedule`) with
      the root at 0; root-level checks correctly carry ``depth=0``.
    - Exact audits (no sampling design) use the degenerate design
      ``observed=True, propensity=1.0, oracle_loss=proxy_loss``, under which
      the corrected estimator equals the plain loss.
    """

    row_id: str
    law_kind: LawKind | str
    proxy_loss: float
    oracle_loss: float | None = None
    observed: bool = False
    propensity: float = 1.0
    effective_propensity: float | None = None
    node_weight: float = 1.0
    depth: int = 0
    influence_weight: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.row_id):
            raise ValueError("local-law row_id is required")
        law_kind = LawKind.from_value(self.law_kind)
        proxy = finite_float(self.proxy_loss, name="proxy_loss")
        oracle = None if self.oracle_loss is None else finite_float(self.oracle_loss, name="oracle_loss")
        prop = finite_float(self.propensity, name="propensity")
        if prop <= 0.0 or prop > 1.0:
            raise ValueError(f"propensity must be in (0, 1], got {self.propensity!r}")
        if bool(self.observed) and oracle is None:
            raise ValueError("observed local-law rows require oracle_loss")
        effective = (
            max(prop, MIN_PROPENSITY)
            if self.effective_propensity is None
            else finite_float(self.effective_propensity, name="effective_propensity")
        )
        if effective <= 0.0 or effective > 1.0:
            raise ValueError(f"effective_propensity must be in (0, 1], got {effective!r}")
        node_weight = finite_float(self.node_weight, name="node_weight")
        if node_weight < 0.0:
            raise ValueError("node_weight must be non-negative")
        influence = (
            node_weight / effective
            if self.influence_weight is None
            else finite_float(self.influence_weight, name="influence_weight")
        )
        if influence < 0.0:
            raise ValueError("influence_weight must be non-negative")
        object.__setattr__(self, "row_id", str(self.row_id))
        object.__setattr__(self, "law_kind", law_kind)
        object.__setattr__(self, "proxy_loss", proxy)
        object.__setattr__(self, "oracle_loss", oracle)
        object.__setattr__(self, "propensity", prop)
        object.__setattr__(self, "effective_propensity", effective)
        object.__setattr__(self, "node_weight", node_weight)
        object.__setattr__(self, "depth", int(self.depth))
        object.__setattr__(self, "influence_weight", influence)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    @classmethod
    def _with_audit_design(
        cls,
        row: "LocalLawAuditRow",
        *,
        observed: bool,
        propensity: float,
        effective_propensity: float,
        policy: str,
        seed: int,
        sample_size: int,
    ) -> "LocalLawAuditRow":
        """Fast-path constructor for applying a validated audit design to an existing row."""
        _sa = object.__setattr__
        obj = object.__new__(cls)
        obs = bool(observed)
        row_meta = row.metadata
        meta = dict(row_meta) if row_meta else {}
        meta["audit_policy"] = policy
        meta["audit_seed"] = seed
        meta["audit_sample_size"] = sample_size
        _sa(obj, "row_id", row.row_id)
        _sa(obj, "law_kind", row.law_kind)
        _sa(obj, "proxy_loss", row.proxy_loss)
        _sa(obj, "oracle_loss", row.oracle_loss if obs else None)
        _sa(obj, "observed", obs)
        _sa(obj, "propensity", propensity)
        _sa(obj, "effective_propensity", effective_propensity)
        _sa(obj, "node_weight", row.node_weight)
        _sa(obj, "depth", row.depth)
        _sa(obj, "influence_weight", row.node_weight / effective_propensity)
        _sa(obj, "metadata", meta)
        return obj

    def corrected_loss(self, *, min_propensity: float = MIN_PROPENSITY) -> float:
        return corrected_local_law_loss(
            proxy_loss=float(self.proxy_loss),
            oracle_loss=self.oracle_loss,
            observed=bool(self.observed),
            propensity=float(self.propensity),
            min_propensity=float(min_propensity),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["law_kind"] = self.law_kind.value
        return payload


@dataclass(frozen=True)
class LocalLawObjectiveSummary:
    objective: float
    objective_mode: str
    row_count: int
    observed_count: int
    weight_sum: float
    effective_observed_weight_sum: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InfluenceWeightedAuditOverlap:
    """All-row influence overlap plus explicitly named observed diagnostics."""

    D_lambda: float
    W_lambda: float
    effective_sample_size: float
    observed_effective_sample_size: float
    max_weight: float
    n_rows: int
    n_observed: int
    n_total: int
    influence_total: float
    observed_influence_total: float
    min_propensity: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _depth_weight(depth: int, *, gamma_depth: float) -> float:
    gamma = finite_float(gamma_depth, name="gamma_depth")
    if gamma < 0.0 or gamma > 1.0:
        raise ValueError(f"gamma_depth must be in [0, 1], got {gamma_depth!r}")
    return float(gamma ** int(depth))


def local_law_objective_summary(
    rows: Sequence[LocalLawAuditRow] | Iterable[LocalLawAuditRow],
    *,
    gamma_depth: float = 1.0,
    objective_mode: str = LOCAL_LAW_OBJECTIVE_CORRECTED,
    min_propensity: float = MIN_PROPENSITY,
) -> LocalLawObjectiveSummary:
    row_list = [row if isinstance(row, LocalLawAuditRow) else _coerce_row(row) for row in rows]
    mode = normalize_local_law_objective_mode(objective_mode)
    if not row_list:
        return LocalLawObjectiveSummary(
            objective=0.0,
            objective_mode=mode,
            row_count=0,
            observed_count=0,
            weight_sum=0.0,
            effective_observed_weight_sum=0.0,
        )
    gamma = finite_float(gamma_depth, name="gamma_depth")
    if gamma < 0.0 or gamma > 1.0:
        raise ValueError(f"gamma_depth must be in [0, 1], got {gamma_depth!r}")
    min_pi = max(finite_float(min_propensity, name="min_propensity"), MIN_PROPENSITY)
    depth_pow: dict[int, float] = {}

    if mode == LOCAL_LAW_OBJECTIVE_SAMPLED_IPW:
        weighted_total = 0.0
        eff_obs_weight = 0.0
        weight_sum = 0.0
        observed_count = 0
        for row in row_list:
            lam = row.node_weight
            weight_sum += lam
            if not row.observed:
                continue
            oracle = row.oracle_loss
            if oracle is None:
                raise ValueError("sampled_ipw observed rows require oracle_loss")
            pi_eff = row.effective_propensity
            if pi_eff is None or pi_eff < min_pi:
                pi_eff = min_pi
            d = row.depth
            disc = depth_pow.get(d)
            if disc is None:
                disc = float(gamma ** d)
                depth_pow[d] = disc
            ipw_w = (lam * disc) / pi_eff
            weighted_total += ipw_w * oracle
            eff_obs_weight += ipw_w
            observed_count += 1
        objective = weighted_total / eff_obs_weight if eff_obs_weight > 0.0 else 0.0
        return LocalLawObjectiveSummary(
            objective=float(objective),
            objective_mode=mode,
            row_count=len(row_list),
            observed_count=observed_count,
            weight_sum=float(weight_sum),
            effective_observed_weight_sum=float(eff_obs_weight),
        )

    weighted_total = 0.0
    weight_sum = 0.0
    eff_obs_weight = 0.0
    observed_count = 0
    for row in row_list:
        d = row.depth
        disc = depth_pow.get(d)
        if disc is None:
            disc = float(gamma ** d)
            depth_pow[d] = disc
        w = row.node_weight * disc
        if row.observed:
            oracle = row.oracle_loss
            if oracle is None:
                raise ValueError("observed corrected local-law rows require oracle_loss")
            pi_corr = row.propensity if row.propensity > min_pi else min_pi
            loss_val = row.proxy_loss + (oracle - row.proxy_loss) / pi_corr
            observed_count += 1
            pi_eff = row.effective_propensity
            if pi_eff is None or pi_eff < min_pi:
                pi_eff = min_pi
            eff_obs_weight += w / pi_eff
        else:
            loss_val = row.proxy_loss
        weighted_total += w * loss_val
        weight_sum += w
    objective = weighted_total / weight_sum if weight_sum > 0.0 else 0.0
    return LocalLawObjectiveSummary(
        objective=float(objective),
        objective_mode=mode,
        row_count=len(row_list),
        observed_count=observed_count,
        weight_sum=float(weight_sum),
        effective_observed_weight_sum=float(eff_obs_weight),
    )


def _local_law_objective_summary_by_law_kind(
    rows: Sequence[LocalLawAuditRow] | Iterable[LocalLawAuditRow],
    *,
    gamma_depth: float = 1.0,
    objective_mode: str = LOCAL_LAW_OBJECTIVE_CORRECTED,
    min_propensity: float = MIN_PROPENSITY,
) -> dict[str, LocalLawObjectiveSummary]:
    by_kind: dict[str, list[LocalLawAuditRow]] = {}
    for row in rows:
        coerced = _coerce_row(row)
        by_kind.setdefault(coerced.law_kind.value, []).append(coerced)
    return {
        kind: local_law_objective_summary(
            kind_rows,
            gamma_depth=gamma_depth,
            objective_mode=objective_mode,
            min_propensity=min_propensity,
        )
        for kind, kind_rows in by_kind.items()
    }


def _make_kind_accum() -> list[float | int]:
    # [0:row_count, 1:obs_count, 2:weighted_total, 3:eff_obs_weight,
    #  4:structural_sum, 5:effective_sum, 6:design_effect, 7:worst,
    #  8:obs_influence_total, 9:ratio_sum, 10:ratio_sq_sum,
    #  11:obs_ratio_sum, 12:obs_ratio_sq_sum]
    return [0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _finalize_kind_accum(
    acc: list[float | int], *, mode: str, min_pi: float
) -> tuple[dict[str, Any], dict[str, Any]]:
    row_count = int(acc[0])
    obs_count = int(acc[1])
    weighted_total = float(acc[2])
    eff_obs_weight = float(acc[3])
    structural_sum = float(acc[4])
    effective_sum = float(acc[5])
    design_effect = float(acc[6])
    worst = float(acc[7])
    obs_inf_total = float(acc[8])
    ratio_sum = float(acc[9])
    ratio_sq_sum = float(acc[10])
    obs_ratio_sum = float(acc[11])
    obs_ratio_sq_sum = float(acc[12])

    if mode == LOCAL_LAW_OBJECTIVE_SAMPLED_IPW:
        objective = weighted_total / eff_obs_weight if eff_obs_weight > 0.0 else 0.0
        w_sum_out = structural_sum
    else:
        objective = weighted_total / effective_sum if effective_sum > 0.0 else 0.0
        w_sum_out = effective_sum

    obj_dict = {
        "objective": float(objective),
        "objective_mode": mode,
        "row_count": row_count,
        "observed_count": obs_count,
        "weight_sum": float(w_sum_out),
        "effective_observed_weight_sum": float(eff_obs_weight),
    }
    ov_dict = {
        "D_lambda": design_effect,
        "W_lambda": worst,
        "effective_sample_size": float((ratio_sum * ratio_sum / ratio_sq_sum) if ratio_sq_sum > 0.0 else 0.0),
        "observed_effective_sample_size": float(
            (obs_ratio_sum * obs_ratio_sum / obs_ratio_sq_sum) if obs_ratio_sq_sum > 0.0 else 0.0
        ),
        "max_weight": worst,
        "n_rows": row_count,
        "n_observed": obs_count,
        "n_total": row_count,
        "influence_total": structural_sum,
        "observed_influence_total": obs_inf_total,
        "min_propensity": float(min_pi),
    }
    return obj_dict, ov_dict


def audit_local_laws(
    rows: Sequence[LocalLawAuditRow | Mapping[str, Any]] | Iterable[LocalLawAuditRow | Mapping[str, Any]],
    *,
    objective_mode: str = LOCAL_LAW_OBJECTIVE_CORRECTED,
    gamma_depth: float = 1.0,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    mode = normalize_local_law_objective_mode(objective_mode)
    gamma = finite_float(gamma_depth, name="gamma_depth")
    if gamma < 0.0 or gamma > 1.0:
        raise ValueError(f"gamma_depth must be in [0, 1], got {gamma_depth!r}")

    min_pi = MIN_PROPENSITY
    is_sampled_ipw = mode == LOCAL_LAW_OBJECTIVE_SAMPLED_IPW
    depth_pow: dict[int, float] = {}
    depth_buckets: dict[int, list[float | int]] = {}
    kind_accums: dict[LawKind, list[float | int]] = {}
    g_acc = _make_kind_accum()

    for item in rows:
        if isinstance(item, LocalLawAuditRow):
            row = item
        elif isinstance(item, Mapping):
            row = LocalLawAuditRow(**dict(item))
        else:
            raise TypeError(
                f"audit rows must be LocalLawAuditRow or mappings; got {type(item).__name__}"
            )

        lam = row.node_weight
        depth = row.depth
        disc = depth_pow.get(depth)
        if disc is None:
            disc = float(gamma ** depth)
            depth_pow[depth] = disc
        w_eff = lam * disc

        pi_eff = row.effective_propensity
        if pi_eff is None or pi_eff < min_pi:
            pi_eff = min_pi
        ratio = lam / pi_eff
        ratio_sq = ratio * ratio
        de_term = lam * ratio

        obs = row.observed
        if is_sampled_ipw:
            if obs:
                oracle = row.oracle_loss
                if oracle is None:
                    raise ValueError("sampled_ipw observed rows require oracle_loss")
                ipw_w = w_eff / pi_eff
                w_loss = ipw_w * oracle
                obs_w = ipw_w
            else:
                w_loss = 0.0
                obs_w = 0.0
        else:
            if obs:
                oracle = row.oracle_loss
                if oracle is None:
                    raise ValueError("observed corrected local-law rows require oracle_loss")
                pi_corr = row.propensity if row.propensity > min_pi else min_pi
                w_loss = w_eff * (row.proxy_loss + (oracle - row.proxy_loss) / pi_corr)
                obs_w = w_eff / pi_eff
            else:
                w_loss = w_eff * row.proxy_loss
                obs_w = 0.0

        # Update global accumulator
        g_acc[0] += 1  # type: ignore[operator]
        g_acc[2] += w_loss  # type: ignore[operator]
        g_acc[4] += lam  # type: ignore[operator]
        g_acc[5] += w_eff  # type: ignore[operator]
        g_acc[6] += de_term  # type: ignore[operator]
        if ratio > g_acc[7]:
            g_acc[7] = ratio
        g_acc[9] += ratio  # type: ignore[operator]
        g_acc[10] += ratio_sq  # type: ignore[operator]
        if obs:
            g_acc[1] += 1  # type: ignore[operator]
            g_acc[3] += obs_w  # type: ignore[operator]
            g_acc[8] += lam  # type: ignore[operator]
            g_acc[11] += ratio  # type: ignore[operator]
            g_acc[12] += ratio_sq  # type: ignore[operator]

        # Update per-law-kind accumulator
        k_acc = kind_accums.get(row.law_kind)  # type: ignore[arg-type]
        if k_acc is None:
            k_acc = _make_kind_accum()
            kind_accums[row.law_kind] = k_acc  # type: ignore[index]
        k_acc[0] += 1  # type: ignore[operator]
        k_acc[2] += w_loss  # type: ignore[operator]
        k_acc[4] += lam  # type: ignore[operator]
        k_acc[5] += w_eff  # type: ignore[operator]
        k_acc[6] += de_term  # type: ignore[operator]
        if ratio > k_acc[7]:
            k_acc[7] = ratio
        k_acc[9] += ratio  # type: ignore[operator]
        k_acc[10] += ratio_sq  # type: ignore[operator]
        if obs:
            k_acc[1] += 1  # type: ignore[operator]
            k_acc[3] += obs_w  # type: ignore[operator]
            k_acc[8] += lam  # type: ignore[operator]
            k_acc[11] += ratio  # type: ignore[operator]
            k_acc[12] += ratio_sq  # type: ignore[operator]

        # Update depth bucket
        d_bkt = depth_buckets.get(depth)
        if d_bkt is None:
            depth_buckets[depth] = [1, lam, w_eff]
        else:
            d_bkt[0] += 1  # type: ignore[operator]
            d_bkt[1] += lam  # type: ignore[operator]
            d_bkt[2] += w_eff  # type: ignore[operator]

    n_rows = int(g_acc[0])
    if n_rows == 0:
        raise ValueError("audit_local_laws requires at least one row")

    global_obj, global_ov = _finalize_kind_accum(g_acc, mode=mode, min_pi=min_pi)
    by_law_kind_out: dict[str, dict[str, Any]] = {}
    weighting_by_kind: dict[str, dict[str, Any]] = {}
    for kind_enum, k_acc in sorted(kind_accums.items(), key=lambda kv: kv[0].value):
        k_name = kind_enum.value
        k_obj, k_ov = _finalize_kind_accum(k_acc, mode=mode, min_pi=min_pi)
        by_law_kind_out[k_name] = {
            "local_law_objective": k_obj,
            "influence_weighted_overlap": k_ov,
        }
        weighting_by_kind[k_name] = {
            "row_count": int(k_acc[0]),
            "structural_weight_sum": float(k_acc[4]),
            "effective_weight_sum": float(k_acc[5]),
        }

    weighting_by_depth = {
        str(d): {
            "row_count": int(bkt[0]),
            "structural_weight_sum": float(bkt[1]),
            "effective_weight_sum": float(bkt[2]),
        }
        for d, bkt in sorted(depth_buckets.items(), key=lambda kv: str(kv[0]))
    }

    payload = {
        "status": "success",
        "local_law_objective": global_obj,
        "influence_weighted_overlap": global_ov,
        "local_law_weighting": {
            "gamma_depth": float(gamma),
            "effective_weight_formula": "node_weight * gamma_depth ** depth",
            "structural_weight_field": "node_weight",
            "depth_field": "depth",
            "propensity_role": "sampling_probability_not_weight",
            "structural_weight_sum": float(g_acc[4]),
            "effective_weight_sum": float(g_acc[5]),
            "by_depth": weighting_by_depth,
            "by_law_kind": weighting_by_kind,
        },
        "by_law_kind": by_law_kind_out,
        "n_rows": n_rows,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "audit_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def triangle_local_law_residual_from_audit(
    audit: Mapping[str, Any] | None = None,
    rows: Sequence[LocalLawAuditRow | Mapping[str, Any]]
    | Iterable[LocalLawAuditRow | Mapping[str, Any]]
    | None = None,
    *,
    objective_mode: str = LOCAL_LAW_OBJECTIVE_CORRECTED,
    gamma_depth: float = 1.0,
    leaf_up_radius: float | None = None,
    radius_multiplier: float = 1.0,
    allow_point_estimate_proxy_radius: bool = False,
    root_down_radius: float = 0.0,
    overidentification_radius: float = 0.0,
    delta: float | None = None,
    source: str = "triangle_local_law_audit",
    artifact_ids: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> "TwoChannelResidual":
    """Package local-law audit evidence into a two-channel residual record.

    ``leaf_up_radius`` must normally be a caller-supplied non-negative bound
    justified by a finite-sample and local-to-root transport argument. The
    audit point objective is only a point estimate on the declared row
    population; it is not automatically a semantic or root-error radius.

    For compatibility and descriptive plots only, callers may explicitly set
    ``allow_point_estimate_proxy_radius=True``. That opt-in uses the point
    objective after ``radius_multiplier`` and marks the output as a proxy, not
    a relational certificate.
    """

    from treepo.certificate import TwoChannelResidual

    audit_payload = dict(audit) if audit is not None else _audit_payload_from_rows(
        rows,
        objective_mode=objective_mode,
        gamma_depth=gamma_depth,
    )
    local_summary = _audit_local_law_summary(audit_payload)
    raw_objective = finite_float(local_summary.get("objective", 0.0), name="local_law_objective")
    multiplier = finite_float(radius_multiplier, name="radius_multiplier")
    if multiplier < 0.0:
        raise ValueError("radius_multiplier must be non-negative")
    if leaf_up_radius is None:
        if not bool(allow_point_estimate_proxy_radius):
            raise ValueError(
                "leaf_up_radius requires a caller-supplied finite-sample/transport "
                "bound; set allow_point_estimate_proxy_radius=True only for an "
                "explicitly labeled descriptive proxy"
            )
        derived_leaf_radius = float(multiplier * raw_objective)
        if derived_leaf_radius < 0.0:
            raise ValueError(
                "derived leaf_up_radius is negative; supply an explicit non-negative "
                "leaf_up_radius from a finite-sample bound"
            )
        leaf_radius = derived_leaf_radius
        leaf_radius_source = "point_estimate_proxy_opt_in"
        transport_source = "local_law_point_estimate_proxy"
        transport_bound_status = "descriptive_proxy_not_semantic_bound"
    else:
        leaf_radius = _nonnegative_radius(leaf_up_radius, name="leaf_up_radius")
        leaf_radius_source = "explicit_leaf_up_radius"
        transport_source = "caller_supplied_local_law_bound"
        transport_bound_status = "caller_supplied_bound_requires_external_justification"

    residual_metadata = {
        "transport_source": transport_source,
        "transport_bound_status": transport_bound_status,
        "semantic_relational_certificate_proved_by_helper": False,
        "root_control_source": "caller_supplied_or_separate_channel",
        "local_law_weighting": _audit_weighting_metadata(
            audit_payload,
            gamma_depth=gamma_depth,
        ),
        "local_law_radius_source": leaf_radius_source,
        "local_law_radius_multiplier": float(multiplier),
        "local_law_objective": dict(local_summary),
        "local_law_objective_mode": str(local_summary.get("objective_mode", "")),
        "local_law_row_count": int(local_summary.get("row_count", audit_payload.get("n_rows", 0)) or 0),
        "local_law_observed_count": int(local_summary.get("observed_count", 0) or 0),
        "by_law_kind": _compact_by_law_kind(audit_payload.get("by_law_kind", {})),
        "influence_weighted_overlap": dict(audit_payload.get("influence_weighted_overlap", {}) or {}),
    }
    residual_metadata.update(dict(metadata or {}))
    return TwoChannelResidual(
        leaf_up_radius=leaf_radius,
        root_down_radius=_nonnegative_radius(root_down_radius, name="root_down_radius"),
        overidentification_radius=_nonnegative_radius(
            overidentification_radius,
            name="overidentification_radius",
        ),
        delta=delta,
        source=str(source),
        artifact_ids=tuple(str(item) for item in artifact_ids),
        metadata=residual_metadata,
    )


def build_triangle_local_law_error_certificate(
    *,
    reported_estimate: float,
    audit: Mapping[str, Any] | None = None,
    rows: Sequence[LocalLawAuditRow | Mapping[str, Any]]
    | Iterable[LocalLawAuditRow | Mapping[str, Any]]
    | None = None,
    objective_mode: str = LOCAL_LAW_OBJECTIVE_CORRECTED,
    gamma_depth: float = 1.0,
    leaf_up_radius: float | None = None,
    radius_multiplier: float = 1.0,
    allow_point_estimate_proxy_radius: bool = False,
    root_down_radius: float = 0.0,
    overidentification_radius: float = 0.0,
    common_mechanism_envelopes: Sequence[Any | Mapping[str, Any]] = (),
    conditional_envelopes: Sequence[Any | Mapping[str, Any]] = (),
    confidence_delta: float | None = None,
    delta: float | None = None,
    source: str = "triangle_local_law_audit",
    artifact_ids: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
    residual_metadata: Mapping[str, Any] | None = None,
    require_common_mechanism_assumptions: bool = True,
    require_conditional_diagnostics: bool = True,
) -> "UnifiedLearningErrorCertificate":
    """Build a component ledger from local-law evidence and supplied bounds.

    The helper records evidence; it does not prove the semantic witness,
    concentration, or local-to-root transport assumptions behind a radius.
    """

    from treepo.certificate import build_two_channel_error_certificate

    residual = triangle_local_law_residual_from_audit(
        audit=audit,
        rows=rows,
        objective_mode=objective_mode,
        gamma_depth=gamma_depth,
        leaf_up_radius=leaf_up_radius,
        radius_multiplier=radius_multiplier,
        allow_point_estimate_proxy_radius=allow_point_estimate_proxy_radius,
        root_down_radius=root_down_radius,
        overidentification_radius=overidentification_radius,
        delta=delta,
        source=source,
        artifact_ids=artifact_ids,
        metadata=residual_metadata,
    )
    certificate_metadata = {
        "transport_certificate_kind": "triangle_local_law",
        "error_estimation_route": "local_law_audit_to_two_channel_certificate",
    }
    certificate_metadata.update(dict(metadata or {}))
    return build_two_channel_error_certificate(
        reported_estimate=reported_estimate,
        residual=residual,
        common_mechanism_envelopes=common_mechanism_envelopes,
        conditional_envelopes=conditional_envelopes,
        confidence_delta=confidence_delta,
        metadata=certificate_metadata,
        require_common_mechanism_assumptions=require_common_mechanism_assumptions,
        require_conditional_diagnostics=require_conditional_diagnostics,
    )


def compute_influence_weighted_overlap(
    rows: Sequence[LocalLawAuditRow] | Iterable[LocalLawAuditRow],
    *,
    min_propensity: float = MIN_PROPENSITY,
) -> InfluenceWeightedAuditOverlap:
    min_pi = max(finite_float(min_propensity, name="min_propensity"), MIN_PROPENSITY)
    n_rows = 0
    design_effect = 0.0
    worst = 0.0
    influence_total = 0.0
    observed_influence_total = 0.0
    observed_count = 0
    ratio_sum = 0.0
    ratio_sq_sum = 0.0
    obs_ratio_sum = 0.0
    obs_ratio_sq_sum = 0.0
    for raw_row in rows:
        row = raw_row if isinstance(raw_row, LocalLawAuditRow) else _coerce_row(raw_row)
        n_rows += 1
        lam = row.node_weight
        pi_eff = row.effective_propensity
        if pi_eff is None or pi_eff < min_pi:
            pi_eff = min_pi
        if lam < 0.0:
            raise ValueError("node_weight (influence weight) must be non-negative")
        if pi_eff <= 0.0 or pi_eff > 1.0:
            raise ValueError("effective propensities must be in (0, 1]")
        ratio = lam / pi_eff
        ratio_sq = ratio * ratio
        ratio_sum += ratio
        ratio_sq_sum += ratio_sq
        design_effect += lam * ratio
        if ratio > worst:
            worst = ratio
        influence_total += lam
        if row.observed:
            obs_ratio_sum += ratio
            obs_ratio_sq_sum += ratio_sq
            observed_influence_total += lam
            observed_count += 1
    return InfluenceWeightedAuditOverlap(
        D_lambda=float(design_effect),
        W_lambda=float(worst),
        effective_sample_size=float((ratio_sum * ratio_sum / ratio_sq_sum) if ratio_sq_sum > 0.0 else 0.0),
        observed_effective_sample_size=float(
            (obs_ratio_sum * obs_ratio_sum / obs_ratio_sq_sum) if obs_ratio_sq_sum > 0.0 else 0.0
        ),
        max_weight=float(worst),
        n_rows=n_rows,
        n_observed=int(observed_count),
        n_total=n_rows,
        influence_total=float(influence_total),
        observed_influence_total=float(observed_influence_total),
        min_propensity=float(min_pi),
    )


def _compute_influence_weighted_overlap_by_law_kind(
    rows: Sequence[LocalLawAuditRow] | Iterable[LocalLawAuditRow],
    *,
    min_propensity: float = MIN_PROPENSITY,
) -> dict[str, InfluenceWeightedAuditOverlap]:
    by_kind: dict[str, list[LocalLawAuditRow]] = {}
    for row in rows:
        coerced = _coerce_row(row)
        by_kind.setdefault(coerced.law_kind.value, []).append(coerced)
    return {
        kind: compute_influence_weighted_overlap(kind_rows, min_propensity=min_propensity)
        for kind, kind_rows in by_kind.items()
    }


def _kish_ess(ratios: Sequence[float]) -> float:
    total = float(sum(ratios))
    denom = float(sum(float(r) * float(r) for r in ratios))
    return float((total * total / denom) if denom > 0.0 else 0.0)


def _coerce_row(row: LocalLawAuditRow | Mapping[str, Any]) -> LocalLawAuditRow:
    if isinstance(row, LocalLawAuditRow):
        return row
    if isinstance(row, Mapping):
        return LocalLawAuditRow(**dict(row))
    raise TypeError(f"local-law row must be LocalLawAuditRow or mapping, got {type(row).__name__}")


def _audit_payload_from_rows(
    rows: Sequence[LocalLawAuditRow | Mapping[str, Any]]
    | Iterable[LocalLawAuditRow | Mapping[str, Any]]
    | None,
    *,
    objective_mode: str,
    gamma_depth: float,
) -> dict[str, Any]:
    if rows is None:
        raise ValueError("provide either an audit payload or local-law rows")
    return audit_local_laws(rows, objective_mode=objective_mode, gamma_depth=gamma_depth)


def _audit_local_law_summary(audit: Mapping[str, Any]) -> Mapping[str, Any]:
    summary = audit.get("local_law_objective")
    if not isinstance(summary, Mapping):
        raise ValueError("audit payload must contain a local_law_objective mapping")
    return summary


def _compact_by_law_kind(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    compact: dict[str, Any] = {}
    for kind, payload in value.items():
        if not isinstance(payload, Mapping):
            continue
        objective = payload.get("local_law_objective")
        overlap = payload.get("influence_weighted_overlap")
        compact[str(kind)] = {
            "local_law_objective": dict(objective) if isinstance(objective, Mapping) else {},
            "influence_weighted_overlap": dict(overlap) if isinstance(overlap, Mapping) else {},
        }
    return compact


def _local_law_weighting_summary(
    rows: Sequence[LocalLawAuditRow],
    *,
    gamma_depth: float,
) -> dict[str, Any]:
    by_depth: dict[str, dict[str, float]] = {}
    by_law_kind: dict[str, dict[str, float]] = {}
    structural_total = 0.0
    effective_total = 0.0
    for row in rows:
        structural = float(row.node_weight)
        depth = int(row.depth)
        discount = _depth_weight(depth, gamma_depth=gamma_depth)
        effective = float(structural * discount)
        structural_total += structural
        effective_total += effective
        depth_bucket = by_depth.setdefault(
            str(depth),
            {
                "row_count": 0.0,
                "structural_weight_sum": 0.0,
                "effective_weight_sum": 0.0,
            },
        )
        depth_bucket["row_count"] += 1.0
        depth_bucket["structural_weight_sum"] += structural
        depth_bucket["effective_weight_sum"] += effective
        kind_bucket = by_law_kind.setdefault(
            row.law_kind.value,
            {
                "row_count": 0.0,
                "structural_weight_sum": 0.0,
                "effective_weight_sum": 0.0,
            },
        )
        kind_bucket["row_count"] += 1.0
        kind_bucket["structural_weight_sum"] += structural
        kind_bucket["effective_weight_sum"] += effective
    return {
        "gamma_depth": float(gamma_depth),
        "effective_weight_formula": "node_weight * gamma_depth ** depth",
        "structural_weight_field": "node_weight",
        "depth_field": "depth",
        "propensity_role": "sampling_probability_not_weight",
        "structural_weight_sum": float(structural_total),
        "effective_weight_sum": float(effective_total),
        "by_depth": _finalize_weight_buckets(by_depth),
        "by_law_kind": _finalize_weight_buckets(by_law_kind),
    }


def _finalize_weight_buckets(buckets: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    return {
        str(key): {
            "row_count": int(value.get("row_count", 0.0)),
            "structural_weight_sum": float(value.get("structural_weight_sum", 0.0)),
            "effective_weight_sum": float(value.get("effective_weight_sum", 0.0)),
        }
        for key, value in sorted(buckets.items(), key=lambda item: str(item[0]))
    }


def _audit_weighting_metadata(
    audit: Mapping[str, Any],
    *,
    gamma_depth: float,
) -> dict[str, Any]:
    weighting = audit.get("local_law_weighting")
    if isinstance(weighting, Mapping):
        return dict(weighting)
    gamma = finite_float(gamma_depth, name="gamma_depth")
    if gamma < 0.0 or gamma > 1.0:
        raise ValueError(f"gamma_depth must be in [0, 1], got {gamma_depth!r}")
    return {
        "gamma_depth": float(gamma),
        "effective_weight_formula": "node_weight * gamma_depth ** depth",
        "structural_weight_field": "node_weight",
        "depth_field": "depth",
        "propensity_role": "sampling_probability_not_weight",
        "source": "fallback_from_residual_builder_argument",
    }


def _nonnegative_radius(value: float, *, name: str) -> float:
    radius = finite_float(value, name=name)
    if radius < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return float(radius)


__all__ = [
    "InfluenceWeightedAuditOverlap",
    "LAW_KIND_ALIASES",
    "LOCAL_LAW_OBJECTIVE_CORRECTED",
    "LOCAL_LAW_OBJECTIVE_MODES",
    "LOCAL_LAW_OBJECTIVE_SAMPLED_IPW",
    "LawKind",
    "LocalLawAuditRow",
    "LocalLawObjectiveSummary",
    "MIN_PROPENSITY",
    "audit_local_laws",
    "build_triangle_local_law_error_certificate",
    "compute_influence_weighted_overlap",
    "corrected_local_law_loss",
    "local_law_objective_summary",
    "normalize_local_law_objective_mode",
    "triangle_local_law_residual_from_audit",
]
