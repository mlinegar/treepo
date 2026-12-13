# Call-Level Auditing (`treepo.audit`) and Design-Based Inference (`treepo.dsl`)

`treepo.audit`, `treepo.dsl`, and `treepo._math_stats` implement the two-stage
statistical auditing and design-based inference framework for frozen C-Trees:

- **Audit 1 (`treepo.audit`)**: exact pathwise first-exit failure accounting,
  Horvitz--Thompson call-audit totals with uncovered-call bias diagnostics,
  finite-sample upper confidence limits (Clopper--Pearson, document-detection,
  single-call Binomial UCL & sample size, exact finite-population hypergeometric
  zero-event UCL & sample size, Hoeffding, empirical Bernstein, Waudby-Smith--Ramdas
  betting, exact binary-tree first-exit upper bound, economic cost-boundary
  ratio, minimax floor), label-free cross-tree disagreement lower bounds, and
  per-document call-audit sampling over `FitResult` or persisted trace/audit
  artifacts.
- **Audit 2 (`treepo.dsl`)**: finite-population design-based statistical
  inference (generalized difference / DSL and PPI++ / GREG) pairing frozen
  C-Tree predictions over all $N$ documents with a probability sample of $n$
  gold-labeled documents — covering means, subgroup contrasts, K-fold cross-fit
  PPI++, disagreement-stratified estimation (with optional per-stratum power
  tuning), moment-equation OLS (Case A outcome, Case B covariate, and Both)
  with optional power tuning (`lambda_weight`), exact Frisch--Waugh--Lovell
  (FWL) fixed effects, and cluster-robust sandwich standard errors, debiased
  just-identified & over-identified 2SLS/IV (`dsl_iv_2sls`), plus a
  finite-population gold sample-size calculator with noisy-gold reliability
  ceilings.
- **Zero-SciPy core (`treepo._math_stats`)**: pure-Python exact regularized
  incomplete beta, Acklam + Halley `norm_ppf` (preserving lower-tail symmetry
  down to $10^{-100}$), AS109 + Halley `beta_ppf`, and Cornish--Fisher
  warm-started Halley `t_ppf` for arbitrary real `df > 0`. All three modules
  are **core-light** (Python stdlib + `numpy` only).

---

## Notation Bridge Across Paper 1 and `treepo`

Paper 1 and the package's two audit surfaces use consistent internal naming;
note the Greek-letter distinction between `treepo.audit`/`treepo.dsl` and
`treepo.local_law`:

| Concept | Paper 1 symbol | `treepo.audit` / `treepo.dsl` | `treepo.local_law` / `docs/semantic_forests.md` |
|---|---|---|---|
| Audit 1 call inclusion probability | $\rho_{iu} \in [0, 1]$ (`rho_min`) | `inclusion_probs`, `rho_min` (`treepo.audit`) | `propensity` (logged sampling probability $\in (0, 1]$) |
| Audit 2 document gold inclusion probability | $\pi_i \in (0, 1]$ (`pi_min`) | `pi_all`, `pi_min` (`treepo.dsl`) | `document_propensity` (`treepo.sampling`) |
| Structural row weight (not a probability) | — | — | `node_weight` (written $\rho_u$ in `docs/semantic_forests.md`) |
| Tree position coordinate | Height $h \in \{0, \dots, H\}$ ($0 =$ leaf) | `NodeCallTrace.height` ($0 =$ leaf) and `.depth` ($0 =$ root) | `LocalLawAuditRow.depth` ($0 =$ root; discount $\gamma^{\text{depth}}$) |
| Deployment whole-tree insufficiency risk | $\delta_T = \Pr(Z \not\sim_\varepsilon X)$ | Upper bounds $\delta^+_{\mathrm{det}}$, $\delta^+_{\mathrm{H}}$, etc. | Not conflated with statistical tail level |
| Statistical confidence / tail level | $1 - \alpha$ (tail $\alpha$) | `alpha=0.05` across `audit` and `dsl` | Legacy `delta` / `confidence_delta` on `treepo.certificate` |

---

## Semantic Boundary (Agarwal Alignment)

Per the canonical semantic contract, task sufficiency $s \sim_\varepsilon X$ is
a primitive contextual relation; scalar readout agreement
$|f^*(s) - f^*(X)| \le \varepsilon$ is a one-way consequence (readout honesty),
not an equivalence:

- `treepo.audit.CallNode.sufficient: bool` is caller-supplied. When backed by a
  **faithful state witness** (such as the additive $(\Delta, M)$ state for
  Manifesto RILE) or a calibrated separating probe family, `compute_first_exit_indicators`
  and the finite-sample UCLs certify contextual sufficiency.
- When `build_call_audit_records(..., sufficiency_eps=...)` marks `sufficient`
  from scalar readout error alone, rows are explicitly tagged
  `evidence_kind="realized_call_trace"` (a readout proxy) rather than universal
  relational closure. Passing a faithful exact additive operator tags rows as
  `"exact_additive_merge"`.

---

## Audit 1: Call-Level First-Exit Auditing (`treepo.audit`)

### 1. Pathwise First-Exit Indicators (`compute_first_exit_indicators`)

Given a tree of `CallNode` objects (leaves with `children=()`, binary merges
including the root merge with `len(children) == 2`, and optional unary C2
resummaries with `len(children) == 1`), `compute_first_exit_indicators(nodes, *, verify_identity=True)`
computes the exact first-exit failure indicators:

- For a leaf $u$: $E_u = 1$, $V_u = \mathbf{1}\{s_u \not\sim_\varepsilon X_u\}$.
- For a binary merge $u$ with children $(L, R)$:
  $E_u = \mathbf{1}\{s_L \sim_\varepsilon X_L \text{ and } s_R \sim_\varepsilon X_R\}$,
  $V_u = E_u \cdot \mathbf{1}\{s_u \not\sim_\varepsilon X_u\}$.
- For a unary C2 resummary $u$ with child $c$:
  $E_u = \mathbf{1}\{s_c \sim_\varepsilon X_c\}$,
  $V_u = E_u \cdot \mathbf{1}\{s_u \not\sim_\varepsilon X_u\}$.

The tree failure count is $F_T = \sum_{u \in T} V_u = F_{\text{leaf}} + F_{\text{merge}} + F_{\text{resummary}}$.
When `verify_identity=True` (the default), the function asserts the exact
pathwise theorem on every tree:

$$\mathbf{1}\{Z \not\sim_\varepsilon X\} \le \mathbf{1}\{F_T \ge 1\} \le F_T.$$

The returned `FirstExitResult` exposes `root_insufficient`, `root_sufficient`,
`f_total`, `f_leaf`, `f_merge`, `f_resummary`, `by_height`,
`eligible_indicators`, `v_indicators`, `repaired_after_failure`, and
`pathwise_identity_holds`. Duplicate child edges, cycles, missing children,
and missing/multiple roots are rejected loudly.

### 2. Horvitz--Thompson Call-Audit Total (`ht_document_failure_total`)

For one document tree with call-level first-exit indicators $V_{iu}$, sampling
indicators $A_{iu} \in \{0, 1\}$, and logged call inclusion probabilities
$\rho_{iu} \in [0, 1]$:

$$\widehat{F}_i = \sum_{u : \rho_{iu} > 0} \frac{A_{iu}}{\rho_{iu}} V_{iu}.$$

Calls with $\rho_{iu} = 0$ are explicitly tracked as uncovered calls, returning
the exact Proposition 1 bias term `prop1_bias = -uncovered_true_failures`
($-\sum_{u : \rho_{iu} = 0} V_{iu}$) alongside `f_hat`, `min_positive_rho`,
`max_weight`, and `mean_sampled_weight`.

### 3. Sampling Tree Calls (`sample_tree_call_audit`)

`sample_tree_call_audit(fit_or_traces, *, n_calls=10, seed=0, include_bypassed=True)`
draws a uniform without-replacement call sample of size $m_i = \min(n_{\text{calls}}, K_i)$
within each document tree directly from a `FitResult`, a sequence of
`TreeExecutionTrace` objects, or persisted `audit_records/*.jsonl` /
`tree_traces/*.jsonl[.gz]` paths. Every sampled row logs `sampled=True` and its
exact design probability `inclusion_prob = m_i / K_i`.

*(Use `treepo.audit.sample_tree_call_audit` for Audit 1 call sampling over
`FitResult` traces; `treepo.sampling.sample_node_audit(population_size, ...)`
is the lower-level uniform node-design primitive over integer populations.)*

### 4. Finite-Sample Upper Confidence Limits

All UCL helpers are strictly finite-sample (no asymptotic normal
approximation) and reject non-finite inputs:

| Function | Bound Target | Formula / Method |
|---|---|---|
| `clopper_pearson_upper(x, n, alpha=0.05)` | Binomial rate $p$ | $1 - \alpha^{1/n}$ at $x=0$; $1$ at $x=n$; exact `beta_ppf(1 - alpha, x + 1, n - x)` otherwise. |
| `detection_ucl(x, n, rho_min, alpha=0.05)` | $\Pr(F_T \ge 1)$ | $\delta^+_{\mathrm{det}} = \min\!\bigl(1,\, p^+(x, n, \alpha) / \rho_{\min}\bigr)$ where $x$ is the number of audited docs with $\ge 1$ detected failure and every potentially failing call has $\rho_{iu} \ge \rho_{\min} > 0$. |
| `hoeffding_ucl(f_hats, kappa, alpha=0.05)` | $\mathbb{E}[F_T]$ | $\bar{\widehat{F}} + \kappa \sqrt{\log(1/\alpha) / (2n)}$ for $0 \le \widehat{F}_i \le \kappa$ (callers clamp with `min(1.0, ucl)` when bounding probability $\delta_T$). |
| `empirical_bernstein_ucl(values, upper_bound, alpha=0.05)` | Mean in $[0, B]$ | Maurer--Pontil (2009, Thm. 4): $\min\!\bigl(B,\, \bar{X} + \sqrt{2 s^2 \log(2/\alpha)/n} + \tfrac{7 B \log(2/\alpha)}{3(n-1)}\bigr)$. |
| `wsr_betting_ucl(values, upper_bound, alpha=0.05, *, population_size=None)` | Mean in $[0, B]$ | Waudby-Smith--Ramdas (2024, JRSS-B) predictable-mixture betting martingale inverted via safeguarded Brent root-finding; supports exact finite-population without-replacement sampling when `population_size=N` (enforcing the deterministic ceiling $(\sum X_i + (N - n)B)/N$). |
| `single_call_binomial_ucl(n_failures, n_docs, max_auditable_calls, alpha=0.05)` | $\mathbb{E}[F_T]$ ($\bar{F}$) | Exact 1-call-per-doc Binomial UCL: $\min\!\bigl(M,\, M \cdot p^+(x, n, \alpha)\bigr)$ when each audited doc inspects 1 call drawn uniformly from at most $M =$ `max_auditable_calls` auditable calls. |
| `single_call_zero_event_sample_size(max_auditable_calls, target_delta, alpha=0.05)` | Required $n$ | Smallest $n$ with `single_call_binomial_ucl(0, n, M, alpha) <= target_delta`, attaining the Prop. 2(iii) minimax floor (e.g., `1916` for $M=64$ exact-merge trees and `3804` for $M=127$ general binary trees at $\delta=0.10, \alpha=0.05$). |
| `hypergeometric_zero_event_ucl(n_docs, population_size, alpha=0.05)` | Finite-pop $D/N$ | Exact WOR root-checking UCL at $x = 0$: $D^+/N$ where $D^+$ is the largest failure count with $\Pr(\text{HyperGeom}(N, D^+, n) = 0) > \alpha$. |
| `hypergeometric_zero_event_sample_size(population_size, target_delta, alpha=0.05)` | Required WOR $n$ | Smallest SRSWOR $n$ with `hypergeometric_zero_event_ucl(n, N, alpha) <= target_delta` (e.g., `27` docs for $N=235, \delta=0.10, \alpha=0.05$ vs. `29` i.i.d.). |
| `max_first_exit_bound(n_leaves, *, allow_repair=True)` | Max $F_T$ | Exact worst-case $F_T$ on any binary tree with $L$ leaves: $L$ when `allow_repair=False` (antichain / exact-merge bound) and $\lfloor (4L - 1) / 3 \rfloor$ when `allow_repair=True` (max independent set, e.g., `85` for $L=64$). |
| `economic_cost_boundary_ratio(rho, target_delta, audit_cost_per_doc, root_cost)` | Cost ratio | $\psi(\rho; \delta) \cdot (C_{\mathrm{aud}} / c_{\mathrm{root}})$ with $\psi(\rho; \delta) = \frac{\rho \ln(1 / (1 - \delta))}{\ln(1 / (1 - \rho \delta))}$; values $< 1$ indicate call-level auditing beats direct root checking at target $\delta$. |
| `zero_failure_minimax_floor(f_max, n, alpha=0.05)` | Minimax floor | $F_{\max}(1 - \alpha^{1/n})$: sharp lower bound on any valid $(1-\alpha)$ zero-failure UCL for $\mathbb{E}[F_T]$ on $[0, F_{\max}]$. |

### 5. Label-Free Cross-Tree Disagreement Lower Bound (`cross_tree_disagreement_bound`)

Given two frozen tree configurations' predictions $(a_i, b_i)$ on the same $N$
documents (e.g., 4K vs. 16K leaf partitions from `treepo.chunking`) and
tolerance $\varepsilon \ge 0$, Corollary 1 gives the label-free lower bound on
average root insufficiency:

$$\widehat{L}(\varepsilon) = \frac{1}{2} \widehat{\Pr}\bigl(|a_i - b_i| > 2\varepsilon\bigr),$$

together with a paired percentile bootstrap confidence interval over documents
or document clusters (`doc_clusters=`, default `n_boot=2000`).

---

## Audit 2: Design-Based Inference (`treepo.dsl`)

Every `treepo.dsl` routine treats the C-Tree predictions $\widehat{Y}_1, \dots, \widehat{Y}_N$
as **frozen** before gold sampling.

### 1. SRSWOR Difference & Subgroup Contrast

- `difference_estimate_srswor(y_hat_all, y_gold_sampled, sampled_idx, alpha=0.05)`:
  Computes the exact SRSWOR generalized difference (DSL) mean:
  $$\widehat{\mu}_{\mathrm{DSL}} = \frac{1}{N}\sum_{i=1}^N \widehat{Y}_i + \frac{1}{n}\sum_{i \in S} (Y_i - \widehat{Y}_i), \qquad \widehat{\mathrm{Var}}(\widehat{\mu}_{\mathrm{DSL}}) = \left(1 - \frac{n}{N}\right)\frac{s_e^2}{n},$$
  returning both normal and $t_{n-1}$ CIs, gold-only baseline, residual variance
  ratio $s_e^2 / s_Y^2$, label savings $1 - s_e^2 / s_Y^2$, and ESS multiplier.
- `subgroup_contrast_srswor(y_hat_all, group_a_mask, group_b_mask, y_gold_sampled, sampled_idx, alpha=0.05)`:
  Design-unbiased subgroup difference $\mu_A - \mu_B$ via the linear transform
  $\phi_i = N(\mathbf{1}_{i \in A}/N_A - \mathbf{1}_{i \in B}/N_B) Y_i$.

### 2. Cross-Fit Power-Tuned PPI++ / GREG (`power_tuned_ppi_srswor`)

`power_tuned_ppi_srswor(y_hat_all, y_gold_sampled, sampled_idx, alpha=0.05, clip_lambda=True, crossfit=False, n_folds=5, seed=0)`
tunes the weight $\lambda$ on the frozen prediction:

$$\widehat{\lambda} = \frac{\widehat{\mathrm{Cov}}(Y, \widehat{Y})}{\widehat{\mathrm{Var}}(\widehat{Y})},$$

clipped to $[0, 1]$ by default (`clip_lambda=True`; set `clip_lambda=False`
for unconstrained GREG).

**Exact finite-population unbiasedness under `crossfit=True`:**
In $K$-fold cross-fitting, fold $k$'s training subset $S_{-k}$ of size
$n_{\text{train}}$ fits $\widehat{\lambda}_k$. Because the held-out fold $S_k$
is drawn without replacement from $\{1, \dots, N\} \setminus S_{-k}$ rather
than the full corpus, `power_tuned_ppi_srswor` centers each held-out unit
$i \in S_k$ against the **leave-training-fold-out corpus mean**:

$$\mu_{\mathrm{rem},k}(\widehat{Y}) = \frac{\sum_{j=1}^N \widehat{Y}_j - \sum_{j \in S_{-k}} \widehat{Y}_j}{N - n_{\text{train}}}, \qquad \tilde{z}_i = Y_i + \widehat{\lambda}_k \cdot \frac{N - n_{\text{train}}}{N}\bigl(\mu_{\mathrm{rem},k}(\widehat{Y}) - \widehat{Y}_i\bigr),$$

and returns $\widehat{\mu}_{\mathrm{cf}} = \frac{1}{n}\sum_{i \in S} \tilde{z}_i$.
Exact finite-population unbiasedness holds provided the fold assignment is
exchangeable with respect to the unordered sampled subset (pass `sampled_idx`
in random draw order, vary `seed` across draws, or pass `seed=None` when
`sampled_idx` is sorted). Variance is computed from out-of-fold residuals
$r_{\mathrm{cf}, i} = Y_i + \widehat{\lambda}_k(\bar{\widehat{Y}} - \widehat{Y}_i)$
(asymptotically valid with FPC and $t_{n-1}$ calibration).

### 3. Disagreement-Stratified Allocation & Estimation

- `allocate_disagreement_strata(disagreement_scores, n_total, n_strata=2, *, strategy="neyman_proxy", pi_min=0.05, quantiles=None, high_stratum_multiplier=2.0)`:
  Splits documents by cross-tree disagreement quantiles into $H$ strata and
  allocates gold budget $n$ using `"neyman_proxy"`
  ($n_h \propto N_h \max(\mathrm{RMS}_h(D), 0.25\,\mathrm{RMS}_{\mathrm{all}}(D), 10^{-6})$),
  `"proportional"`, or `"oversample_high"`, enforcing $n_h \ge 2$ and the
  minimum inclusion probability floor $\pi_h \ge \pi_{\min}$. Call
  `alloc.sample_indices(rng)` to draw a stratified SRSWOR sample and
  `alloc.pi_all()` for the per-document inclusion probabilities $\pi_i$.
- `stratified_difference_estimate(y_hat_all, strata_all, y_gold_sampled, sampled_idx, alpha=0.05, *, power_tune=False, crossfit=True, clip_lambda=True, n_folds=5, seed=0)`:
  Computes the stratified SRSWOR mean across strata $h = 1, \dots, H$ with
  stratum weights $W_h = N_h / N$, exact per-stratum finite-population
  correction $(1 - n_h / N_h)$, and Welch--Satterthwaite degrees of freedom
  `df_satterthwaite` for `ci_t`:
  - **Default (`power_tune=False`)**: fixes $\lambda_h \equiv 1$ in every
    stratum (exact plain stratified difference with exact finite-sample
    variance).
  - **Per-stratum power tuning (`power_tune=True`)**: estimates a separate
    $\widehat{\lambda}_h$ per stratum (using finite-population-exact
    leave-training-fold-out centering within each stratum when `crossfit=True`
    and $n_h \ge 4$), protecting against heteroskedastic strata where the frozen
    proxy is noisy ($\lambda_h \to 0$) while preserving full variance reduction
    in accurate strata ($\lambda_h \to 1$). Inside Monte Carlo loops with sorted
    indices (such as `alloc.sample_indices(rng)`), pass `seed=None` or a fresh
    per-draw `seed` to keep fold assignments exchangeable.
- `dsl_ppipp_estimate(y_hat_all, y_gold_sampled, sampled_idx, *, strata_all=None, alpha=0.05, power_tune=False, clip_lambda=True, crossfit=True, n_folds=5, seed=0)`:
  Dispatches cleanly by sampling design: when `strata_all is not None`, routes
  to `stratified_difference_estimate` (forwarding `power_tune`, `crossfit`,
  `clip_lambda`, `n_folds`, `seed`); when `strata_all is None`, routes to
  `power_tuned_ppi_srswor`. **Never pass unequal-probability stratified indices
  into SRSWOR `power_tuned_ppi_srswor` without `strata_all`.**

### 4. Debiased Moment-Equation OLS, Exact FWL Fixed Effects, Power Tuning, and Cluster-Robust SEs (`dsl_ols_regression`)

`dsl_ols_regression(X_all, y_all_hat, y_gold_sampled, sampled_idx, X_gold_sampled=None, pi_all=None, alpha=0.05, *, add_intercept=True, lambda_weight=1.0, fpc=True, strata_all=None, fe_groups=None, clusters=None, feature_names=None, non_psd_fallback="shrink_to_gold")`
solves the power-tuned debiased linear moment equation

$$\frac{1}{N}\sum_{i=1}^N \lambda \widehat{\psi}_i(\beta) + \frac{1}{N}\sum_{i \in S} \frac{1}{\pi_i}\bigl(\psi_i(\beta) - \lambda \widehat{\psi}_i(\beta)\bigr) = 0$$

across three error regimes:

- **Case A (`case="outcome"`, `X_gold_sampled=None`)**: compressed outcome
  $\widehat{Y}$, exact covariates $X$.
- **Case B (`case="covariate"`, `y_gold_sampled=None`)**: compressed covariates
  $\widehat{X}$, exact outcome $Y$.
- **Both (`case="both"`)**: both $\widehat{X}$ and $\widehat{Y}$ carry
  compression error.

Setting `lambda_weight=1.0` (the default) recovers standard DSL; setting
`lambda_weight=0.0` recovers gold-only IPW OLS.

Key statistical features:

1. **Exact FWL fixed effects (`fe_groups=`)**: projects out group dummies via
   exact within-group demeaning and adds the exact second-order Horvitz--Thompson
   $U$-statistic correction ($T_{3,xx}$, $T_{3,xy}$) and Hájek leave-one-out
   influence projection in $O(N + n k^2)$ time using algebraic sum identities.
   Pairwise inclusion probabilities $\pi_{ij}$ are exact under both uniform
   SRSWOR (`pi_all` constant and equal to $n/N$; constant-$\pi$ Poisson samples
   with $n/N \neq \pi_0$ automatically stay on the unequal/Poisson path) and
   arbitrary stratified SRSWOR (`strata_all` provided, including
   group-stratified designs from `allocate_group_stratified_sample(fe_groups, n_total, min_per_group=2)`
   as well as sub-group or cross-cutting strata). When `X` has error, any
   non-singleton stratum with $n_h = 1 < N_h$ raises `ValueError` (violating
   pairwise positivity $\pi_{ij} > 0$). When `strata_all` aligns with or refines
   `fe_groups` (fixed $n_g$ per FE group), $T_3$ and its variance are computed
   with shift-invariant within-group-centered residuals (exact finite-population
   jackknife for $n_g \ge 3$ and shift-invariant group-level variance for
   $n_g = 2$), eliminating $O(\mu_c)$ and $O(\mu_c^4)$ SE inflation under
   group-level proxy bias $\mu_c$. In unstratified / non-refining designs, the
   degree-2 $U$-statistic off-diagonal double-count is centered per group so
   $\sum_{i=1}^N \tilde{\psi}_i(\widehat{\beta}) = 0$ identically before forming
   `se_superpop` and non-uniform unstratified HT meat. Always pass `strata_all`
   whenever gold sampling is stratified.
2. **Non-PD / near-singular Case B Gram safeguard (`non_psd_fallback`)**: in
   small gold samples with noisy compressed covariates, the debiased Gram matrix
   $\widetilde{G}$ can become indefinite or near-singular
   ($\lambda_{\min}(\widetilde{G}) \le \text{tol}$ or
   $< 0.05\,\lambda_{\min}(\widetilde{G}_{\text{gold,IPW}})$). The default
   `non_psd_fallback="shrink_to_gold"` finds the largest $\tau \in [0, 1]$ such
   that $(1-\tau)\widetilde{G}_{\text{gold,IPW}} + \tau\widetilde{G}$ has
   minimum eigenvalue $\ge 0.25\,\lambda_{\min}(\widetilde{G}_{\text{gold,IPW}})$,
   applies the same $\tau$ to $\widetilde{b}$ and the sandwich influence
   vectors, emits a `RuntimeWarning`, and records `fallback_used=True` and
   `warning_message` on `DSLOlsResult`. Alternatives: `"gold_ols"` ($\tau=0$)
   and `"eigen_clip"`.
3. **Cluster-robust sandwich covariance (`clusters=`)**: pass a length-$N$
   cluster-identifier sequence (e.g., party or country IDs when platforms
   repeat within parties/countries) to sum score/influence vectors within each
   cluster before forming both `se_finite_pop` and `se_superpop` sandwich meat
   matrices, with small-cluster degrees-of-freedom scaling $C / (C - 1)$ and
   $t$-CIs calibrated at `df = max(1, n_clusters - 1)` (`DSLOlsResult.n_clusters`
   records the number of sampled clusters). Works seamlessly both with and
   without `fe_groups` and `strata_all`, and reduces identically to unclustered
   finite-population SEs when each unit is its own cluster.
4. **Finite-population vs. superpopulation SEs**: `fpc=True` (default) sets
   `se = se_finite_pop` (variance over gold-sample selection conditional on the
   finite corpus of $N$ documents); `fpc=False` sets `se = se_superpop` (total
   superpopulation + sampling variance). Both vectors are always reported on
   `DSLOlsResult`.

### 5. Debiased 2SLS / Instrumental Variables (`dsl_iv_2sls`)

`dsl_iv_2sls(X_all, y_all_hat, Z_inst, y_gold_sampled, sampled_idx, X_gold_sampled=None, pi_all=None, alpha=0.05, *, add_intercept=True, lambda_weight=1.0, fpc=True, strata_all=None, clusters=None, feature_names=None)`
implements exact linear moment debiasing for just-identified ($L = p$) and
over-identified ($L > p$) 2SLS/IV regressions when outcomes, endogenous
regressors, or both are measured from compressed trees and external instruments
`Z_inst` are exact on all $N$ documents:

$$\widetilde{M}_{ZX} = \lambda \widehat{M}_{ZX} + \frac{1}{N}\sum_{i \in S}\frac{1}{\pi_i} Z_i(X_i - \lambda \widehat{X}_i)^\top, \qquad \widetilde{M}_{Zy} = \lambda \widehat{M}_{Zy} + \frac{1}{N}\sum_{i \in S}\frac{1}{\pi_i} Z_i(Y_i - \lambda \widehat{Y}_i),$$

$$\widehat{\beta}_{\mathrm{IV}} = \bigl(\widetilde{M}_{ZX}^\top W \widetilde{M}_{ZX}\bigr)^{-1}\widetilde{M}_{ZX}^\top W \widetilde{M}_{Zy}, \qquad W = \left(\frac{1}{N} Z^\top Z\right)^{-1}.$$

Because `Z_inst` is exact, both cross-moments are linear (zero quadratic error
and a guaranteed positive-semidefinite 2SLS bread), eliminating bias even under
instrument-correlated non-classical measurement error. The returned `DSLIvResult`
provides finite-population, superpopulation, stratified, and cluster-robust
sandwich SEs, `n_instruments`, `overidentified`, and gold-only / naive-plugin
2SLS baselines.

### 6. Gold Sample-Size Calculator (`gold_sample_size`)

`gold_sample_size(S_e_sq, N, target_se=None, target_me=None, alpha=0.05, *, S_y_sq=None, sigma_gold_sq=0.0, reliability=None)`
(also aliased as `gold_sample_size_calculator`) computes the exact finite-population
SRSWOR gold budget:

$$n_{\mathrm{req}} = \left\lceil \frac{n_0}{1 + n_0 / N} \right\rceil, \qquad n_0 = \frac{S_e^2}{\text{target\_se}^2},$$

plus `n_required_t` (iteratively calibrated to the $t_{n-1}$ critical value)
and, when `S_y_sq` is supplied, `n_gold_only`, `labels_saved`, and
`pct_labels_saved`. Passing optional gold-label noise variance `sigma_gold_sq`
($\bar{\sigma}_{\mathrm{gold}}^2 \ge 0$) or gold reliability `reliability`
($\rho_{\mathrm{rel}} \in (0, 1]$) additionally reports
`max_achievable_savings` ($\rho_{\mathrm{rel}} = 1 - \bar{\sigma}_{\mathrm{gold}}^2 / S_Y^2$)
and the irreducible latent-truth variance floor
`latent_variance_floor` ($\bar{\sigma}_{\mathrm{gold}}^2 / N$).

---

## End-to-End Workflow Example

```python
import numpy as np
import treepo
from treepo.audit import cross_tree_disagreement_bound, sample_tree_call_audit
from treepo.chunking import chunk_batch_to_tree_records
from treepo.dsl import (
    allocate_disagreement_strata,
    dsl_ols_regression,
    power_tuned_ppi_srswor,
    stratified_difference_estimate,
)

# 1. Label-free cross-tree disagreement diagnostic across two leaf sizes
corpus_4k = chunk_batch_to_tree_records(doc_ids, docs, target_size=4000)
corpus_16k = chunk_batch_to_tree_records(doc_ids, docs, target_size=16000)
preds_4k = treepo.predict(corpus_4k, fit_result)
preds_16k = treepo.predict(corpus_16k, fit_result)

disagreement = np.abs(preds_4k.scores - preds_16k.scores)
lb = cross_tree_disagreement_bound(preds_4k.scores, preds_16k.scores, eps=0.5)

# 2. Audit 1 (calls): sample internal C1/C3 calls with logged propensities
call_audit = sample_tree_call_audit(preds_4k, n_calls=10, seed=0)

# 3. Audit 2 (documents): stratified design with optional per-stratum power tuning
strata = allocate_disagreement_strata(disagreement, n_total=50, n_strata=2, pi_min=0.05)
strat_idx = strata.sample_indices(np.random.default_rng(0))
strat_res = stratified_difference_estimate(
    preds_4k.scores,
    strata.strata_all,
    gold_labels[strat_idx],
    strat_idx,
    power_tune=True,
    crossfit=True,
)

# Or under SRSWOR: cross-fit PPI++
srs_idx = np.random.default_rng(0).choice(len(docs), size=50, replace=False)
ppi_res = power_tuned_ppi_srswor(
    preds_4k.scores, gold_labels[srs_idx], srs_idx, crossfit=True, seed=None
)

# Downstream OLS with fixed effects and party-level cluster-robust SEs
ols_res = dsl_ols_regression(
    X_all,
    preds_4k.scores,
    gold_labels[strat_idx],
    strat_idx,
    pi_all=strata.pi_all(),
    strata_all=strata.strata_all,
    fe_groups=country_ids,
    clusters=party_ids,
)
```
