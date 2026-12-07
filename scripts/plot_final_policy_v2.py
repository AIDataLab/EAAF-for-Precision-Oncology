#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SUBTYPE_ORDER = ["Basal-like", "HER2-enriched", "Luminal A", "Luminal B"]
SUBTYPE_COLORS = {
    "Basal-like": "#456F86",
    "HER2-enriched": "#78B6C8",
    "Luminal A": "#E7CF83",
    "Luminal B": "#E48779",
}
INK = "#242424"
MUTED = "#6E777B"
GRID = "#E6E9E9"
IDENTITY = "#899397"

def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9.2,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#454545",
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

def add_panel_heading(ax, letter, title):
    ax.text(-0.14, 1.105, letter, transform=ax.transAxes,
            fontsize=13, fontweight="bold", ha="left", va="top",
            color="black", clip_on=False)
    ax.set_title(title, loc="left", pad=7, fontsize=9.2,
                 fontweight="medium", color=INK)

def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, width=0.65, color="#555555")
    ax.set_axisbelow(True)

def load_and_validate(input_dir):
    input_dir = Path(input_dir)
    edges_path = input_dir / "01_edge_replication_long.csv"
    audit_path = input_dir / "00_audit_transportability_primary.csv"
    comparison_path = input_dir / "02_audit_vs_raw_contextual_comparison.csv"
    manifest_path = input_dir / "run_manifest.json"

    for path in [edges_path, audit_path, comparison_path, manifest_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Required Step420D Policy-v2 result file not found: {path}")

    manifest = pd.read_json(manifest_path, typ="series")
    if manifest.get("protocol") != "BRCA_STEP420D_INDEPENDENT_TRANSPORTABILITY_POLICY_V2_V1_0":
        raise RuntimeError("Input directory is not a PASS Step420D Policy-v2 v1.0 result.")
    if manifest.get("status") != "PASS":
        raise RuntimeError("Step420D result manifest does not report PASS.")
    source = manifest.get("candidate_source", {})
    if source.get("policy_v2_frozen_sha256") != "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49":
        raise RuntimeError("Step420D result does not carry the expected frozen Policy-v2 SHA256.")

    edges = pd.read_csv(edges_path)
    audit = pd.read_csv(audit_path)
    comparison = pd.read_csv(comparison_path)

    required_edge = {
        "subtype_name", "subtype", "K", "strategy",
        "skeleton_key", "gene_a", "gene_b", "tcga_delta_z", "metabric_delta_z",
    }
    required_audit = {
        "subtype_name", "subtype", "K", "strategy",
        "n_selected", "n_evaluable", "tcga_metabric_spearman", "tcga_metabric_pearson",
    }
    required_comp = {
        "subtype_name", "subtype", "K",
        "raw_direction_concordance_rate", "audit_direction_concordance_rate",
        "raw_tcga_metabric_spearman", "audit_tcga_metabric_spearman",
    }
    for label, frame, required in [
        ("edge table", edges, required_edge),
        ("EAAF summary", audit, required_audit),
        ("Raw/EAAF comparison", comparison, required_comp),
    ]:
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{label} is missing required columns: {missing}")

    edges["K"] = pd.to_numeric(edges["K"], errors="raise").astype(int)
    audit["K"] = pd.to_numeric(audit["K"], errors="raise").astype(int)
    comparison["K"] = pd.to_numeric(comparison["K"], errors="raise").astype(int)

    # Main case study: four major subtypes, K=50, frozen EAAF Policy-v2 edges.
    panel_a = edges[
        edges["K"].eq(50)
        & edges["strategy"].eq("EAAF_POLICY_V2")
        & edges["subtype_name"].isin(SUBTYPE_ORDER)
    ].copy()

    counts = panel_a.groupby("subtype_name").size().to_dict()
    expected = {name: 50 for name in SUBTYPE_ORDER}
    if counts != expected or len(panel_a) != 200:
        raise ValueError(
            f"Panel A should contain 200 frozen EAAF Top-50 edges (50 per subtype); got {counts}"
        )
    if panel_a.duplicated(["subtype_name", "skeleton_key"]).any():
        raise ValueError("Duplicate EAAF candidate edge found in Panel A.")

    audit50 = audit[
        audit["K"].eq(50)
        & audit["strategy"].eq("EAAF_POLICY_V2")
        & audit["subtype_name"].isin(SUBTYPE_ORDER)
    ].copy()
    audit50 = audit50.set_index("subtype_name").loc[SUBTYPE_ORDER].reset_index()

    comparison50 = comparison[
        comparison["K"].eq(50)
        & comparison["subtype_name"].isin(SUBTYPE_ORDER)
    ].copy()
    comparison50 = comparison50.set_index("subtype_name").loc[SUBTYPE_ORDER].reset_index()

    if len(audit50) != 4 or len(comparison50) != 4:
        raise ValueError("Expected four subtype-level K=50 EAAF and Raw/EAAF summary rows.")

    # Recalculate only the correlations already defined by the analysis,
    # to verify that the edge-level table reproduces the frozen summary.
    from scipy.stats import spearmanr, pearsonr
    for subtype in SUBTYPE_ORDER:
        d_all = panel_a[panel_a["subtype_name"].eq(subtype)]
        d = d_all[
            np.isfinite(pd.to_numeric(d_all["tcga_delta_z"], errors="coerce"))
            & np.isfinite(pd.to_numeric(d_all["metabric_delta_z"], errors="coerce"))
        ].copy()
        row = audit50[audit50["subtype_name"].eq(subtype)].iloc[0]

        if int(row["n_selected"]) != 50:
            raise ValueError(
                f"EAAF summary selected-edge count is not 50 for {subtype}: "
                f"{int(row['n_selected'])}"
            )
        if len(d) != int(row["n_evaluable"]):
            raise ValueError(
                f"Evaluable edge count mismatch for {subtype}: "
                f"edge table={len(d)}, summary={int(row['n_evaluable'])}"
            )

        if len(d) >= 3:
            rho = spearmanr(d["tcga_delta_z"], d["metabric_delta_z"]).statistic
            r = pearsonr(d["tcga_delta_z"], d["metabric_delta_z"]).statistic
        else:
            rho, r = np.nan, np.nan

        expected_rho = float(row["tcga_metabric_spearman"])
        expected_r = float(row["tcga_metabric_pearson"])
        if np.isfinite(expected_rho) and not np.isclose(rho, expected_rho, atol=1e-5):
            raise ValueError(f"Spearman validation failed for {subtype}: {rho} != {expected_rho}")
        if np.isfinite(expected_r) and not np.isclose(r, expected_r, atol=1e-5):
            raise ValueError(f"Pearson validation failed for {subtype}: {r} != {expected_r}")

    return panel_a, audit50, comparison50, manifest

def draw_panel_a(ax, panel_a, audit50):
    for subtype in SUBTYPE_ORDER:
        d = panel_a[panel_a["subtype_name"] == subtype]
        rho = float(
            audit50.loc[audit50["subtype_name"] == subtype,
                        "tcga_metabric_spearman"].iloc[0]
        )
        ax.scatter(
            d["tcga_delta_z"], d["metabric_delta_z"],
            s=21, color=SUBTYPE_COLORS[subtype], alpha=0.78,
            edgecolors="white", linewidths=0.35,
            label=f"{subtype} (ρ = {rho:.2f})",
            zorder=3,
        )

    vals = pd.concat(
        [pd.to_numeric(panel_a["tcga_delta_z"], errors="coerce"),
         pd.to_numeric(panel_a["metabric_delta_z"], errors="coerce")],
        ignore_index=True,
    ).dropna()
    if vals.empty:
        raise ValueError("No finite edge-level Δz values are available for Panel A.")
    lim = max(float(np.nanmax(np.abs(vals))) * 1.08, 0.15)
    ax.plot([-lim, lim], [-lim, lim], color=IDENTITY,
            linewidth=1.0, linestyle=(0, (3, 2)), zorder=1)
    ax.axhline(0, color="#D8DDDE", linewidth=0.65, zorder=0)
    ax.axvline(0, color="#D8DDDE", linewidth=0.65, zorder=0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("TCGA-BRCA Δz")
    ax.set_ylabel("METABRIC Δz")
    add_panel_heading(ax, "A", "Cross-cohort replication of EAAF-prioritized edge effects")
    ax.legend(
        loc="upper left", ncol=2, frameon=False,
        title="EAAF Policy-v2-prioritized edges · 50 selected per subtype",
        title_fontsize=6.6, fontsize=6.5,
        borderaxespad=0.25, handletextpad=0.35,
        columnspacing=0.75, labelspacing=0.3,
        markerscale=0.9,
    )
    clean_axes(ax)

def draw_diagonal_panel(
    ax, letter, title, xcol, ycol, xlabel, ylabel,
    comparison50, axis_limits, ticks, label_offsets, reference=None
):
    lo, hi = axis_limits
    add_panel_heading(ax, letter, title)
    ax.plot([lo, hi], [lo, hi], linestyle=(0, (3, 2)), color=IDENTITY,
            linewidth=1.0, zorder=1)

    if reference is not None:
        ax.axvline(reference, color="#D9DDDE", linewidth=0.65,
                   linestyle=":", zorder=0)
        ax.axhline(reference, color="#D9DDDE", linewidth=0.65,
                   linestyle=":", zorder=0)

    for _, row in comparison50.iterrows():
        subtype = row["subtype_name"]
        x = float(row[xcol])
        y = float(row[ycol])
        ax.scatter(
            x, y, s=62, color=SUBTYPE_COLORS[subtype],
            edgecolor="white", linewidth=0.8, zorder=3
        )
        dx, dy, ha, va = label_offsets[subtype]
        ax.annotate(
            subtype, (x, y), xytext=(dx, dy),
            textcoords="offset points", ha=ha, va=va,
            fontsize=6.5, color=INK, zorder=4,
            annotation_clip=False,
        )

    ax.set_xlim(axis_limits)
    ax.set_ylim(axis_limits)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    clean_axes(ax)


def _dynamic_axis(values, reference, lower_bound=None, upper_bound=None, min_span=0.06):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("Cannot derive axis limits from empty/non-finite values.")
    lo = min(float(arr.min()), float(reference))
    hi = max(float(arr.max()), float(reference))
    span = max(hi - lo, min_span)
    pad = max(span * 0.12, min_span * 0.12)
    lo -= pad
    hi += pad
    if lower_bound is not None:
        lo = max(float(lower_bound), lo)
    if upper_bound is not None:
        hi = min(float(upper_bound), hi)
    if hi - lo < min_span:
        mid = (hi + lo) / 2
        lo, hi = mid - min_span / 2, mid + min_span / 2
        if lower_bound is not None:
            lo = max(float(lower_bound), lo)
        if upper_bound is not None:
            hi = min(float(upper_bound), hi)
    ticks = np.linspace(lo, hi, 4)
    return (lo, hi), np.round(ticks, 2)

def make_figure(input_dir, output_dir, dpi=600):
    panel_a, audit50, comparison50, run_manifest = load_and_validate(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(10.8, 7.0))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.34, 1.0],
        height_ratios=[1.0, 1.0],
        left=0.075, right=0.985, top=0.91, bottom=0.145,
        wspace=0.24, hspace=0.43,
    )
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    draw_panel_a(ax_a, panel_a, audit50)

    # Label offsets are deliberately separated to avoid subtype-name overlap.
    offsets_b = {
        "Basal-like": (-8, -12, "right", "top"),
        "HER2-enriched": (8, -12, "left", "top"),
        "Luminal A": (8, 8, "left", "bottom"),
        "Luminal B": (-8, -13, "right", "top"),
    }
    draw_diagonal_panel(
        ax_b, "B", "Subtype-effect sign concordance",
        "raw_direction_concordance_rate",
        "audit_direction_concordance_rate",
        "Raw subtype-effect concordance",
        "EAAF subtype-effect concordance",
        comparison50,
        *_dynamic_axis(
            list(comparison50["raw_direction_concordance_rate"])
            + list(comparison50["audit_direction_concordance_rate"]),
            reference=0.50, lower_bound=0.0, upper_bound=1.0, min_span=0.08,
        ),
        offsets_b, reference=0.50,
    )

    offsets_c = {
        "Basal-like": (8, -12, "left", "top"),
        "HER2-enriched": (8, 8, "left", "bottom"),
        "Luminal A": (8, 7, "left", "bottom"),
        "Luminal B": (8, -12, "left", "top"),
    }
    draw_diagonal_panel(
        ax_c, "C", "Cross-cohort effect-size rank concordance",
        "raw_tcga_metabric_spearman",
        "audit_tcga_metabric_spearman",
        "Raw Spearman ρ",
        "EAAF Spearman ρ",
        comparison50,
        *_dynamic_axis(
            list(comparison50["raw_tcga_metabric_spearman"])
            + list(comparison50["audit_tcga_metabric_spearman"]),
            reference=0.0, min_span=0.12,
        ),
        offsets_c, reference=0.0,
    )

    caption = (
        "Top-50 EAAF Policy-v2-prioritized candidate edges are shown for the four major BRCA subtypes "
        "(50 selected per subtype). Δz denotes the subtype-versus-rest Fisher z-transformed "
        "correlation difference. Panels B and C compare Raw-ranking and EAAF summary values; "
        "points above the diagonal indicate higher EAAF values. Cross-cohort agreement "
        "reflects reproducibility of expression coupling, not causal regulation."
    )
    fig.text(
        0.52, 0.045, caption, ha="center", va="center",
        fontsize=6.35, color="#555555", wrap=True,
    )

    stem = output_dir / "Figure420D_main_policy_v2_v1_0"
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # Export the exact values shown in Panels B and C.
    keep = [
        "subtype_name",
        "raw_direction_concordance_rate",
        "audit_direction_concordance_rate",
        "raw_tcga_metabric_spearman",
        "audit_tcga_metabric_spearman",
    ]
    comparison50[keep].to_csv(output_dir / "Figure420D_panelBC_values_policy_v2_v1_0.csv", index=False)

    # Export the exact 200 edge-level records used in Panel A.
    panel_a.to_csv(output_dir / "Figure420D_panelA_edges_policy_v2_v1_0.csv", index=False)

    figure_manifest = {
        "protocol": "BRCA_STEP420D_POLICY_V2_FINAL_FIGURE_V1_0",
        "status": "PASS",
        "input_run_protocol": run_manifest.get("protocol"),
        "policy_v2_frozen_sha256": run_manifest["candidate_source"]["policy_v2_frozen_sha256"],
        "n_panel_a_edges": int(len(panel_a)),
        "n_edges_per_subtype": panel_a.groupby("subtype_name").size().to_dict(),
        "output_stem": stem.name,
        "interpretation_boundary": "Cross-cohort agreement reflects reproducibility of expression coupling, not causal regulation.",
    }
    import json
    (output_dir / "Figure420D_plot_manifest_policy_v2.json").write_text(
        json.dumps(figure_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("[PASS] 200 EAAF Policy-v2 Panel A edges validated (50 per subtype).")
    print("[PASS] Panel A Spearman and Pearson values reproduce the frozen result table.")
    print("[PASS] Panels B/C use dynamic limits while preserving the V1 diagonal-comparison design.")
    print(f"[OUTPUT] {stem}.png / .pdf / .svg")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    set_style()
    make_figure(args.input_dir, args.output_dir, args.dpi)
