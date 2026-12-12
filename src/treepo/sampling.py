"""Sampling metadata, node-audit designs, and inverse-propensity weighting.

Defines ``SamplingMetadata`` and ``DocumentSamplingRow`` with propensity
normalization and IPW weight computation used by preference/observation
exports, plus ``sample_node_audit``/``apply_node_audit`` for choosing which
nodes of a tree receive oracle labels under a logged design.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from treepo.common import (
    MIN_PROPENSITY,
    AuditPolicyName,
    audit_sample_count,
    finite_float,
)
from treepo.common import (
    jsonable as _jsonable,
)

DEFAULT_PROPENSITY = 1.0
_PROPENSITY_COMPONENTS = (
    "document_propensity",
    "unit_propensity",
    "label_propensity",
)


class ObservationUnitKind(str, Enum):
    DOCUMENT = "document"
    LEAF = "leaf"
    INTERNAL = "internal"
    MERGE = "merge"
    RESUMMARY = "resummary"
    SUBSTITUTION = "substitution"
    PAIR = "pair"


def _normalize_propensity(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(
            f"{name} must be finite and in (0, 1], got {value!r}"
        )
    if value is None:
        return DEFAULT_PROPENSITY
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be finite and in (0, 1], got {value!r}"
        ) from exc
    if not math.isfinite(parsed) or parsed <= 0.0 or parsed > 1.0:
        raise ValueError(f"{name} must be finite and in (0, 1], got {value!r}")
    return parsed


@dataclass(frozen=True)
class ResolvedPropensity:
    """One validated inclusion probability and its authoritative source."""

    propensity: float
    source: str


def resolve_effective_propensity(
    metadata: Mapping[str, Any],
    *,
    default: float = DEFAULT_PROPENSITY,
) -> ResolvedPropensity:
    """Resolve one logged inclusion probability without clipping.

    The resolver follows the package's logged-design precedence rather than
    treating the generic ``propensity`` display field as authoritative:

    1. top-level ``effective_propensity``;
    2. top-level ``joint_propensity`` or ``inclusion_probability``;
    3. nested ``sampling.joint_propensity``;
    4. the product of nested sampling components;
    5. the product of top-level sampling components;
    6. generic top-level or nested ``propensity``;
    7. ``default`` when no propensity is logged.

    Missing components in a component product are neutral (``1.0``).  A
    selected value must be finite and in ``(0, 1]``.  The helper deliberately
    does not apply a propensity floor: callers that require a minimum
    propensity must fail closed or explicitly describe a different estimand.
    """

    if not isinstance(metadata, Mapping):
        raise TypeError("sampling metadata must be a mapping")

    nested_value = metadata.get("sampling")
    if nested_value is None:
        nested: Mapping[str, Any] = {}
    elif isinstance(nested_value, Mapping):
        nested = nested_value
    else:
        raise ValueError("sampling metadata field 'sampling' must be a mapping")

    for scope_name, scope in (("metadata", metadata), ("metadata.sampling", nested)):
        if scope.get("supports_ipw_estimation") is False:
            raise ValueError(
                f"{scope_name}.supports_ipw_estimation=False; "
                "inverse-propensity weighting is unsupported for this row"
            )

    def explicit(
        scope: Mapping[str, Any], prefix: str, *keys: str
    ) -> ResolvedPropensity | None:
        for key in keys:
            value = scope.get(key)
            if value is not None:
                return ResolvedPropensity(
                    propensity=_normalize_propensity(value, key),
                    source=f"{prefix}.{key}",
                )
        return None

    resolved = explicit(metadata, "metadata", "effective_propensity")
    if resolved is not None:
        return resolved

    resolved = explicit(
        metadata,
        "metadata",
        "joint_propensity",
        "inclusion_probability",
    )
    if resolved is not None:
        return resolved

    resolved = explicit(nested, "metadata.sampling", "joint_propensity")
    if resolved is not None:
        return resolved

    def component_product(
        scope: Mapping[str, Any], prefix: str
    ) -> ResolvedPropensity | None:
        present = [key for key in _PROPENSITY_COMPONENTS if scope.get(key) is not None]
        if not present:
            return None
        product = 1.0
        for key in present:
            product *= _normalize_propensity(scope[key], key)
        return ResolvedPropensity(
            propensity=_normalize_propensity(product, "joint component propensity"),
            source=f"{prefix}.component_product[{','.join(present)}]",
        )

    resolved = component_product(nested, "metadata.sampling")
    if resolved is not None:
        return resolved

    resolved = component_product(metadata, "metadata")
    if resolved is not None:
        return resolved

    resolved = explicit(metadata, "metadata", "propensity")
    if resolved is not None:
        return resolved

    resolved = explicit(nested, "metadata.sampling", "propensity")
    if resolved is not None:
        return resolved

    return ResolvedPropensity(
        propensity=_normalize_propensity(default, "default propensity"),
        source="default",
    )


@dataclass(frozen=True)
class SamplingMetadata:
    """Logged design propensities for one observation.

    ``supports_ipw_estimation`` is a downstream logging flag: exporters set
    it ``False`` for units whose design is described but whose weights must
    stay out of IPW estimators (convenience samples, replays); this package
    records and serializes it.
    """

    document_propensity: float = DEFAULT_PROPENSITY
    unit_propensity: float = DEFAULT_PROPENSITY
    label_propensity: float = DEFAULT_PROPENSITY
    joint_propensity: float | None = None
    sampling_scheme: str = ""
    policy_name: str = ""
    unit_kind: ObservationUnitKind | None = None
    supports_ipw_estimation: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_propensity",
            _normalize_propensity(self.document_propensity, "document_propensity"),
        )
        object.__setattr__(
            self,
            "unit_propensity",
            _normalize_propensity(self.unit_propensity, "unit_propensity"),
        )
        object.__setattr__(
            self,
            "label_propensity",
            _normalize_propensity(self.label_propensity, "label_propensity"),
        )
        if self.joint_propensity is not None:
            object.__setattr__(
                self,
                "joint_propensity",
                _normalize_propensity(self.joint_propensity, "joint_propensity"),
            )
        if self.unit_kind is not None and not isinstance(self.unit_kind, ObservationUnitKind):
            object.__setattr__(self, "unit_kind", ObservationUnitKind(str(self.unit_kind)))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    def effective_joint_propensity(self, *, min_propensity: float = MIN_PROPENSITY) -> float:
        if self.joint_propensity is not None:
            joint = float(self.joint_propensity)
        else:
            joint = (
                float(self.document_propensity)
                * float(self.unit_propensity)
                * float(self.label_propensity)
            )
        return max(float(min_propensity), float(joint))

    def ipw_weight(
        self,
        *,
        min_propensity: float = MIN_PROPENSITY,
        max_weight: float | None = None,
    ) -> float:
        weight = 1.0 / self.effective_joint_propensity(min_propensity=min_propensity)
        if max_weight is not None:
            weight = min(weight, float(max_weight))
        return float(weight)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class DocumentSamplingRow:
    """One document-level design row covering the full population.

    ``prediction``, ``predicted_var``, and ``fold_id`` are downstream logging
    fields (model predictions and cross-validation fold assignment recorded
    next to the design); this package validates and serializes them.
    """

    top_level_unit_id: str
    observed: bool
    inclusion_probability: float
    prediction: float | None = None
    predicted_var: float | None = None
    truth: float | None = None
    split: str = ""
    fold_id: str = "0"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.top_level_unit_id):
            raise ValueError("top_level_unit_id is required")
        p = float(self.inclusion_probability)
        if bool(self.observed):
            _normalize_propensity(p, "inclusion_probability")
        elif not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"inclusion_probability must be in [0, 1], got {p!r}")
        object.__setattr__(self, "top_level_unit_id", str(self.top_level_unit_id))
        object.__setattr__(self, "inclusion_probability", p)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    def sampling(self) -> SamplingMetadata:
        return SamplingMetadata(
            document_propensity=max(float(self.inclusion_probability), MIN_PROPENSITY),
            unit_propensity=1.0,
            label_propensity=1.0,
            unit_kind=ObservationUnitKind.DOCUMENT,
            sampling_scheme="document",
        )

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class NodeAuditDesign:
    """A realized uniform node-audit design over one node population.

    ``observed`` marks which nodes receive oracle labels; ``propensity`` is
    the shared inclusion probability ``sample_size / population_size`` every
    row logs, whether or not it was drawn.
    """

    observed: tuple[bool, ...]
    propensity: float
    policy: str
    population_size: int
    sample_size: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def sample_node_audit(
    population_size: int,
    *,
    policy: AuditPolicyName = "all",
    fixed_nodes: int = 0,
    fraction: float = 1.0,
    scale: float = 1.0,
    seed: int = 0,
) -> NodeAuditDesign:
    """Draw a uniform without-replacement node audit under a named policy.

    The policy sets the draw count ``q`` (``all``, ``fixed``, ``fraction``,
    ``sqrt``, ``log2`` via ``audit_sample_count``); every node then has
    inclusion probability ``q / population_size``. Theorem-facing audit rows
    require a positive inclusion probability, so a design that selects zero
    nodes raises.
    """

    n = int(population_size)
    if n <= 0:
        raise ValueError("sample_node_audit requires a positive population_size")
    q = audit_sample_count(
        n, policy=policy, fixed_nodes=fixed_nodes, fraction=fraction, scale=scale
    )
    if q <= 0:
        raise ValueError(
            f"audit policy {policy!r} selected zero of {n} nodes; audit rows "
            "require a positive inclusion probability"
        )
    if q >= n:
        observed = [True] * n
    else:
        rng = random.Random(int(seed))
        drawn = set(rng.sample(range(n), q))
        observed = [idx in drawn for idx in range(n)]
    return NodeAuditDesign(
        observed=tuple(observed),
        propensity=float(q / n),
        policy=str(policy),
        population_size=n,
        sample_size=int(q),
        seed=int(seed),
    )


def apply_node_audit(rows: Sequence[Any], design: NodeAuditDesign) -> tuple[Any, ...]:
    """Apply a node-audit design to fully-labeled local-law audit rows.

    Takes rows that carry oracle losses for every node (for example a
    statistic's ``local_law_rows``) and returns rows that realize the design:
    drawn rows keep their oracle loss and log the design propensity;
    undrawn rows keep only the proxy loss with the same logged propensity.
    Row order must match the design's node population.
    """

    from treepo.local_law import LocalLawAuditRow

    row_list = list(rows or ())
    if len(row_list) != design.population_size:
        raise ValueError(
            f"design covers {design.population_size} nodes, got {len(row_list)} rows"
        )
    prop = finite_float(design.propensity, name="propensity")
    if prop <= 0.0 or prop > 1.0:
        raise ValueError(f"propensity must be in (0, 1], got {design.propensity!r}")
    eff_prop = prop if prop > MIN_PROPENSITY else MIN_PROPENSITY
    policy = design.policy
    seed = design.seed
    sample_size = design.sample_size
    fast_build = LocalLawAuditRow._with_audit_design

    out = []
    append = out.append
    for row, observed in zip(row_list, design.observed):
        if not isinstance(row, LocalLawAuditRow):
            row = LocalLawAuditRow(**dict(row))
        if observed and row.oracle_loss is None:
            raise ValueError(
                f"audit design drew node {row.row_id} but the row has no oracle_loss"
            )
        append(
            fast_build(
                row,
                observed=observed,
                propensity=prop,
                effective_propensity=eff_prop,
                policy=policy,
                seed=seed,
                sample_size=sample_size,
            )
        )
    return tuple(out)


__all__ = [
    "DEFAULT_PROPENSITY",
    "MIN_PROPENSITY",
    "DocumentSamplingRow",
    "NodeAuditDesign",
    "ObservationUnitKind",
    "ResolvedPropensity",
    "SamplingMetadata",
    "apply_node_audit",
    "resolve_effective_propensity",
    "sample_node_audit",
]
