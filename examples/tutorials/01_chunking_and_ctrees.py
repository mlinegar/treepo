#!/usr/bin/env python3
"""Tutorial 01: Fast Structure-Aware Document Partitioning & Canonical C-Trees.

Demonstrates ``treepo.chunking`` and ``treepo.viz`` on a realistic multi-chapter
policy manifesto featuring Markdown chapters, subsections, explicit page breaks,
legal/academic abbreviations (``U.S.``, ``Art. 4``, ``Dr. Müller``), and
multilingual UTF-8 accents.

What you will see:
1. All 4 label-free chunking algorithms compared side-by-side:
   ``balanced_dp``, ``greedy_hierarchy``, ``structure_aligned``, ``lexical_cohesion``.
2. Exact char-for-char lossless reconstruction (``"".join(c.text) == doc``) across
   all algorithms, plus leaf-size CV and orphan-tail elimination by ``balanced_dp``.
3. Strict ``atomic_spans`` indivisibility (e.g., quasi-sentences or statutory
   clauses that must never be split internally).
4. Canonical balanced binary ``TreeRecord`` construction via
   ``chunk_to_tree_record`` with exact ``2L - 1`` nodes and lossless span rollups.
5. Standalone interactive HTML tree export via ``write_tree_visualization_html``.

Run:
    uv run python examples/tutorials/01_chunking_and_ctrees.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

# Ensure local tutorial helper imports cleanly from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _offline_mock import write_json

from treepo.chunking import (
    BoundaryLevel,
    ChunkingConfig,
    chunk_document,
    chunk_to_tree_record,
    index_structural_boundaries,
)
from treepo.viz import write_tree_visualization_html


def build_synthetic_manifesto() -> str:
    """Build a realistic multi-chapter policy manifesto with rich structure."""

    return (
        "# Chapter 1: Fiscal Policy & Trade Architecture\n\n"
        "### Section 1.1: Budgetary Discipline and Progressive Taxation\n"
        "Our coalition commits to transparent fiscal stewardship across the E.U. and "
        "bilateral trade partnerships with the U.S. administration. Under Art. 4 of the "
        "Municipal Finance Charter, capital investment budgets must remain ring-fenced "
        "from cyclical operating deficits. As Dr. Müller noted in the 2026 Zürich review, "
        "predictable corporate tax rules encourage domestic R&D without eroding public "
        "revenues.\n\n"
        "We propose a three-tier marginal schedule indexed automatically to inflation, "
        "paired with simplified compliance filings for cooperative enterprises and "
        "family-owned workshops. Payroll surcharges on apprentices and rural clinics "
        "will be phased out over four fiscal years, financed through closing cross-border "
        "profit-shifting loopholes (cf. Sec. 12, Annex B) and modernizing customs audits.\n\n"
        "### Section 1.2: Industrial Competitiveness and Supply Chains\n"
        "Strategic manufacturing requires reliable rail freight, open procurement portals, "
        "and targeted credit guarantees for mid-sized exporters. Rather than blanket "
        "tariffs that raise household prices, we support reciprocal green-steel standards "
        "and joint semiconductor metrology labs across partner regions. Export-credit "
        "agencies will publish quarterly impact dashboards covering job creation, regional "
        "wage convergence, and carbon intensity per euro of output.\n\n"
        "--- PAGE 2 ---\n\n"
        "# Chapter 2: Environmental Transition & Energy Security\n\n"
        "### Section 2.1: Grid Decarbonization and Storage Deployment\n"
        "Rapid electrification of heating, freight, and light industry depends on modern "
        "high-voltage interconnectors and utility-scale battery storage. By 2032, permit "
        "reviews for onshore wind repowering and geothermal district heating will follow "
        "a strict 120-day statutory clock under Art. 9 of the Clean Grid Act. Municipal "
        "utilities may issue tax-exempt transition bonds to upgrade neighborhood substations "
        "and deploy smart demand-response meters.\n\n"
        "Agricultural policy will reward soil carbon sequestration, wetland restoration, "
        "and precision irrigation rather than acreage alone. Farmers participating in "
        "watershed coöperation agreements receive multi-year payment certainty and free "
        "agronomic advisory clinics coordinated through regional agricultural institutes.\n\n"
        "### Section 2.2: Circular Economy and Urban Mobility\n"
        "Public transit networks will expand off-peak regional rail frequency by thirty "
        "percent while integrating unified fare cards across municipal and intercity lines. "
        "Right-to-repair guarantees for consumer electronics, modular battery standards, "
        "and deposit-return packaging targets will reduce landfill tonnage while creating "
        "skilled refurbishment apprenticeships in post-industrial towns.\n\n"
        "--- PAGE 3 ---\n\n"
        "# Chapter 3: Institutional Reform & Regional Governance\n\n"
        "### Section 3.1: Subsidiarity and Ländergemeinschaft Autonomy\n"
        "Decisions affecting schools, preventive healthcare, and local land-use planning "
        "belong as close to citizens as practical. We will strengthen fiscal equalization "
        "formulas so rural municipalities can maintain libraries, emergency broadband, "
        "and elder-care centers without ad hoc central grants. Constitutional safeguards "
        "under Art. 14 protect minority-language curricula and cross-border cultural "
        "exchanges.\n\n"
        "### Section 3.2: Digital Public Infrastructure and Accountability\n"
        "Every national procurement contract exceeding fifty thousand euros will appear "
        "in a machine-readable open ledger within fifteen days of award. Algorithmic "
        "risk-scoring tools deployed by public agencies must undergo independent external "
        "audits, publish error-rate disaggregations, and preserve a human right of appeal. "
        "This résumé of institutional commitments anchors our economía in verifiable "
        "evidence, civic trust, and durable democratic oversight.\n"
    )


def extract_paragraph_atomic_spans(text: str) -> list[tuple[int, int]]:
    """Return non-overlapping ``(start, end)`` spans covering each paragraph unit.

    In comparative politics workflows (e.g., Manifesto Project quasi-sentences or
    statutory clauses), atomic spans ensure no coded unit is ever split across
    two C-Tree leaves.
    """

    spans: list[tuple[int, int]] = []
    for match in re.finditer(r"[^\n]+(?:\n[^\n]+)*", text):
        spans.append((match.start(), match.end()))
    return spans


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/tutorials/01_chunking_and_ctrees"),
        help="Directory for HTML tree visualization and JSON summary outputs.",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=900,
        help="Target leaf chunk size in characters.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    doc = build_synthetic_manifesto()

    print("=" * 78)
    print("Tutorial 01: Structure-Aware Document Partitioning & Canonical C-Trees")
    print("=" * 78)
    print(f"Document length: {len(doc):,} chars")

    # Inspect Tier-1 structural index (headings, chapters, sections, page breaks)
    sidx = index_structural_boundaries(doc)
    print(
        f"Detected structural headings: {len(sidx.heading_texts)} "
        f"(total coarse boundaries: {len(sidx.positions)})"
    )
    for heading in sidx.heading_texts[:5]:
        print(f"  - {heading}")
    if len(sidx.heading_texts) > 5:
        print(f"  ... (+{len(sidx.heading_texts) - 5} more)")

    # -----------------------------------------------------------------------
    # Step 1: Compare all 4 label-free chunking algorithms
    # -----------------------------------------------------------------------
    algorithms = ("balanced_dp", "greedy_hierarchy", "structure_aligned", "lexical_cohesion")
    comparison_rows: list[dict[str, object]] = []
    print(f"\n[Step 1] Comparing all 4 chunking algorithms at target_size={args.target_size} chars:")
    header = (
        f"{'Algorithm':<19} {'Chunks':>6} {'Min':>5} {'Max':>5} "
        f"{'Mean':>6} {'CV':>6} {'Tail/Mean':>10} {'Clean%':>7} {'Lossless':>9}"
    )
    print(header)
    print("-" * len(header))

    chunks_by_algo = {}
    for algo in algorithms:
        cfg = ChunkingConfig(algorithm=algo, target_size=args.target_size, unit="chars")
        chunks = chunk_document(doc, config=cfg)
        chunks_by_algo[algo] = chunks

        # Exact char-for-char lossless reconstruction invariant (overlap == 0)
        lossless = "".join(c.text for c in chunks) == doc
        assert lossless, f"Lossless reconstruction failed for {algo}"

        lengths = np.array([c.char_len for c in chunks], dtype=float)
        mean_len = float(np.mean(lengths))
        cv = float(np.std(lengths) / mean_len) if mean_len > 0 else 0.0
        tail_ratio = float(lengths[-1] / mean_len) if mean_len > 0 else 0.0
        interior = chunks[:-1]
        clean_pct = (
            100.0
            * sum(1 for c in interior if int(c.boundary_level) <= int(BoundaryLevel.SENTENCE))
            / max(1, len(interior))
        )

        row = {
            "algorithm": algo,
            "n_chunks": len(chunks),
            "min_len": int(lengths.min()),
            "max_len": int(lengths.max()),
            "mean_len": round(mean_len, 1),
            "cv": round(cv, 4),
            "tail_ratio": round(tail_ratio, 3),
            "clean_boundary_pct": round(clean_pct, 1),
            "lossless": lossless,
        }
        comparison_rows.append(row)
        print(
            f"{algo:<19} {row['n_chunks']:>6} {row['min_len']:>5} {row['max_len']:>5} "
            f"{row['mean_len']:>6.1f} {row['cv']:>6.3f} {row['tail_ratio']:>10.3f} "
            f"{row['clean_boundary_pct']:>6.1f}% {'YES':>9}"
        )

    # -----------------------------------------------------------------------
    # Step 2: Demonstrate atomic_spans indivisibility
    # -----------------------------------------------------------------------
    spans = extract_paragraph_atomic_spans(doc)
    atomic_chunks = chunk_document(
        doc,
        algorithm="balanced_dp",
        target_size=args.target_size,
        atomic_spans=spans,
    )
    assert "".join(c.text for c in atomic_chunks) == doc
    cut_positions = {c.end_char for c in atomic_chunks[:-1]}
    interior_violations = [
        (s, e) for (s, e) in spans if any(s < pos < e for pos in cut_positions)
    ]
    assert not interior_violations, f"Atomic spans violated: {interior_violations}"
    covered_ranges = [c.atomic_span_range for c in atomic_chunks]
    print(f"\n[Step 2] Atomic-span indivisibility ({len(spans)} indivisible paragraph units):")
    print(f"  Produced {len(atomic_chunks)} chunks with {len(interior_violations)} interior splits.")
    print(f"  Contiguous atomic_span_range per leaf: {covered_ranges}")

    # -----------------------------------------------------------------------
    # Step 3: Build a canonical balanced binary TreeRecord (2L - 1 nodes)
    # -----------------------------------------------------------------------
    tree = chunk_to_tree_record(
        tree_id="manifesto_2026_coalition",
        text=doc,
        algorithm="balanced_dp",
        target_size=args.target_size,
        root_label=0.35,
        split="demo",
        metadata={"country": "DemoLand", "year": 2026},
    )
    leaves = tree.leaves()
    n_leaves = len(leaves)
    n_nodes = len(tree.nodes)
    assert n_nodes == 2 * n_leaves - 1, f"Expected 2L-1={2 * n_leaves - 1}, got {n_nodes}"
    root = tree.root()
    assert root is not None and root.text == doc

    print(f"\n[Step 3] Canonical balanced binary TreeRecord ('{tree.tree_id}'):")
    print(f"  Leaves L = {n_leaves}, merges M = {n_leaves - 1}, total nodes = {n_nodes} (2L - 1 exact)")
    print(f"  Root text equals full document losslessly: {root.text == doc}")
    for leaf in leaves:
        meta = dict(leaf.metadata or {})
        print(
            f"  {leaf.node_id:<8} chars=[{meta['char_start']:>4}, {meta['char_end']:>4}) "
            f"len={meta['char_len']:>4}  boundary={meta['boundary_level']:<10}  "
            f"heading={meta.get('section_heading') or '-'}"
        )

    # -----------------------------------------------------------------------
    # Step 4: Export interactive standalone HTML tree visualization
    # -----------------------------------------------------------------------
    html_path = args.output_dir / "policy_manifesto_ctree.html"
    write_tree_visualization_html(
        [tree],
        html_path,
        title="Tutorial 01: Policy Manifesto Balanced Binary C-Tree",
    )
    summary_path = args.output_dir / "tutorial_01_summary.json"
    summary = {
        "status": "success",
        "doc_chars": len(doc),
        "n_headings": len(sidx.heading_texts),
        "target_size": int(args.target_size),
        "algorithm_comparison": comparison_rows,
        "atomic_spans": {
            "n_spans": len(spans),
            "n_chunks": len(atomic_chunks),
            "interior_violations": len(interior_violations),
            "ranges": [list(r) if r is not None else None for r in covered_ranges],
        },
        "tree": {
            "tree_id": tree.tree_id,
            "n_leaves": n_leaves,
            "n_merges": n_leaves - 1,
            "n_nodes": n_nodes,
            "exact_2l_minus_1": n_nodes == 2 * n_leaves - 1,
            "root_reconstructs_doc": root.text == doc,
        },
        "files": {
            "html": str(html_path),
            "summary": str(summary_path),
        },
    }
    write_json(summary_path, summary)

    print("\n[Step 4] Artifacts written:")
    print(f"  Interactive HTML tree: {html_path}")
    print(f"  Summary JSON:          {summary_path}")
    print(f"status=success leaves={n_leaves} nodes={n_nodes} html={html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
