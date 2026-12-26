"""Generate high-resolution static charts for README and executive reporting."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

from src.clustering import SEGMENT_ORDER, run_segmentation_pipeline
from src.data_prep import AGE_LABELS, LONG_CLAIM_CUTOFF, REPO_ROOT, load_claims

ASSETS_DIR = REPO_ROOT / "assets"

PALETTE = {
    "primary": "#1f4e79",
    "secondary": "#e07a5f",
    "accent": "#2a9d8f",
    "muted": "#6c757d",
    "highlight": "#d62828",
    "bg_grid": "#e9ecef",
}

SEGMENT_COLORS = {
    "Long-Term Claimants": "#d62828",
    "High-Annuity Short-Term": "#e07a5f",
    "Repeat Claimants": "#f4a261",
    "Short-Term Low-Cost": "#2a9d8f",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cccccc",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def plot_duration_distribution(claims: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    counts = claims["Duration"].value_counts().sort_index()
    colors = [
        PALETTE["secondary"] if d >= LONG_CLAIM_CUTOFF else PALETTE["primary"]
        for d in counts.index
    ]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", width=0.82)
    ax.axvline(LONG_CLAIM_CUTOFF - 0.5, color=PALETTE["highlight"], linestyle="--", linewidth=1.6)
    ax.text(
        LONG_CLAIM_CUTOFF - 0.2,
        counts.max() * 0.88,
        f"Long-Claim Threshold (>= {LONG_CLAIM_CUTOFF} yrs)\n"
        f"{claims['Long_claim'].mean() * 100:.1f}% of all claims",
        color=PALETTE["highlight"],
        fontsize=10,
        fontweight="bold",
        va="top",
    )

    ax.set_title("Distribution of Disability Claim Duration (Years)")
    ax.set_xlabel("Claim Duration (Years)")
    ax.set_ylabel("Number of Claims")
    ax.set_xticks(range(1, int(counts.index.max()) + 1))
    ax.grid(axis="x", visible=False)
    ax.bar_label(bars, fmt="%d", fontsize=8, padding=2)
    ax.margins(y=0.12)

    out_path = out_dir / "01_duration_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_long_claims_by_age_sex(claims: pd.DataFrame, out_dir: Path) -> Path:
    age_sex_pct = (
        claims.groupby(["Age_group", "Sex_label"], observed=True)["Long_claim"]
        .mean()
        .mul(100)
        .unstack()
        .reindex(index=AGE_LABELS, columns=["Male", "Female"])
    )

    fig, ax = plt.subplots(figsize=(9.5, 5))
    age_sex_pct.plot.bar(
        color=[PALETTE["primary"], PALETTE["secondary"]],
        width=0.72,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)

    ax.set_title("Long-Duration Claim Rate (>= 10 Years) by Age at Claim Start and Sex")
    ax.set_xlabel("Age Group at Claim Start")
    ax.set_ylabel("Long-Claim Rate (%)")
    ax.tick_params(axis="x", labelrotation=0)
    ax.legend(title="Sex", frameon=True)
    ax.set_ylim(0, age_sex_pct.max().max() * 1.18)
    ax.grid(axis="x", visible=False)

    out_path = out_dir / "02_long_claims_by_age_sex.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_district_and_broker_rates(claims: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Left: District
    district_pct = (
        claims.groupby("District")["Long_claim"]
        .mean()
        .mul(100)
        .sort_values(ascending=True)
    )
    bars_d = axes[0].barh(district_pct.index, district_pct.values, color=PALETTE["primary"])
    axes[0].bar_label(bars_d, fmt="%.1f%%", padding=3, fontsize=9)
    axes[0].set_title("Long-Claim Rate by District")
    axes[0].set_xlabel("Long-Claim Rate (%)")
    axes[0].set_xlim(0, district_pct.max() * 1.2)
    axes[0].grid(axis="y", visible=False)

    # Right: Top 15 Brokers + Direct / Unassigned benchmark
    broker_only = claims[claims["Broker_ID"] != "Direct / Unassigned"]
    top15 = (
        broker_only.groupby("Broker_ID")["Long_claim"]
        .agg(total_claims="size", long_rate="mean")
        .nlargest(15, "total_claims")
    )
    direct_rate = claims.loc[claims["Broker_ID"] == "Direct / Unassigned", "Long_claim"].mean()
    combined = pd.concat(
        [
            top15["long_rate"].mul(100),
            pd.Series({"Direct / Unassigned": direct_rate * 100}),
        ]
    ).sort_values(ascending=True)

    bar_colors = [
        PALETTE["muted"]
        if idx == "Direct / Unassigned"
        else (PALETTE["highlight"] if val >= 35 else PALETTE["primary"])
        for idx, val in combined.items()
    ]
    bars_b = axes[1].barh(combined.index, combined.values, color=bar_colors)
    axes[1].bar_label(bars_b, fmt="%.1f%%", padding=3, fontsize=8.5)
    axes[1].set_title("Long-Claim Rate: Top 15 Brokers vs. Direct Channel")
    axes[1].set_xlabel("Long-Claim Rate (%)")
    axes[1].set_xlim(0, combined.max() * 1.18)
    axes[1].grid(axis="y", visible=False)

    fig.tight_layout()
    out_path = out_dir / "03_long_claims_by_district_and_broker.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_age_adjusted_heatmaps(claims: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    # Top 15 brokers
    broker_only = claims[claims["Broker_ID"] != "Direct / Unassigned"]
    top15_ids = broker_only["Broker_ID"].value_counts().nlargest(15).index
    broker_sub = broker_only[broker_only["Broker_ID"].isin(top15_ids)]
    b_grp = broker_sub.groupby(["Broker_ID", "Age_group"], observed=True)["Long_claim"]
    b_rates = b_grp.mean().unstack().reindex(columns=AGE_LABELS) * 100
    b_counts = b_grp.size().unstack().reindex(columns=AGE_LABELS)
    b_rates = b_rates.where(b_counts >= 10)
    # Sort brokers by overall long-claim rate descending
    order_b = broker_sub.groupby("Broker_ID")["Long_claim"].mean().sort_values(ascending=False).index
    b_rates = b_rates.reindex(order_b)

    sns.heatmap(
        b_rates,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=80,
        linewidths=0.4,
        cbar_kws={"label": "Long-Claim Rate (%)"},
        ax=axes[0],
    )
    axes[0].set_title("Top 15 Brokers × Age Group\n(Blank = fewer than 10 claims)")
    axes[0].set_xlabel("Age at Claim Start")
    axes[0].set_ylabel("Broker ID (sorted by overall risk)")
    axes[0].tick_params(axis="y", labelrotation=0)

    # Districts
    d_grp = claims.groupby(["District", "Age_group"], observed=True)["Long_claim"]
    d_rates = d_grp.mean().unstack().reindex(columns=AGE_LABELS) * 100
    d_counts = d_grp.size().unstack().reindex(columns=AGE_LABELS)
    d_rates = d_rates.where(d_counts >= 10)
    order_d = claims.groupby("District")["Long_claim"].mean().sort_values(ascending=False).index
    d_rates = d_rates.reindex(order_d)

    sns.heatmap(
        d_rates,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=80,
        linewidths=0.4,
        cbar_kws={"label": "Long-Claim Rate (%)"},
        ax=axes[1],
    )
    axes[1].set_title("District × Age Group\n(Blank = fewer than 10 claims)")
    axes[1].set_xlabel("Age at Claim Start")
    axes[1].set_ylabel("District (sorted by overall risk)")
    axes[1].tick_params(axis="y", labelrotation=0)

    fig.tight_layout()
    out_path = out_dir / "04_age_adjusted_risk_heatmaps.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_cluster_diagnostics(k_metrics: pd.DataFrame, linkage_matrix: np.ndarray, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. Standard Elbow (WCSS Inertia)
    axes[0].plot(k_metrics["k"], k_metrics["inertia"], marker="o", color=PALETTE["primary"], linewidth=2)
    axes[0].axvline(4, color=PALETTE["highlight"], linestyle="--", linewidth=1.3)
    axes[0].set_title("K-Means Elbow Method (Total WCSS)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    axes[0].set_xticks(k_metrics["k"])

    # 2. Silhouette Score
    sil_df = k_metrics.dropna(subset=["silhouette"])
    axes[1].plot(sil_df["k"], sil_df["silhouette"], marker="s", color=PALETTE["accent"], linewidth=2)
    axes[1].axvline(4, color=PALETTE["highlight"], linestyle="--", linewidth=1.3, label="Selected k = 4")
    for _, row in sil_df.iterrows():
        axes[1].annotate(
            f"{row['silhouette']:.2f}",
            (row["k"], row["silhouette"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8.5,
        )
    axes[1].set_title("Silhouette Score by Cluster Count")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score (higher = better)")
    axes[1].set_xticks(sil_df["k"])
    axes[1].set_ylim(0, sil_df["silhouette"].max() * 1.2)
    axes[1].legend(frameon=True)

    # 3. Ward Dendrogram
    cutoff = (linkage_matrix[-4, 2] + linkage_matrix[-3, 2]) / 2
    dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=16,
        show_leaf_counts=True,
        color_threshold=cutoff,
        ax=axes[2],
    )
    axes[2].axhline(y=cutoff, color="black", linestyle="--", linewidth=1.2, label=f"4-cluster cut ({cutoff:.1f})")
    axes[2].set_title("Ward Hierarchical Dendrogram (Top 16 Merges)")
    axes[2].set_xlabel("Merged Customer Nodes")
    axes[2].set_ylabel("Ward Linkage Distance")
    axes[2].legend(frameon=True, fontsize=9)
    axes[2].grid(axis="x", visible=False)

    fig.tight_layout()
    out_path = out_dir / "05_cluster_validation_and_dendrogram.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_segment_overview(kmeans_profile: pd.DataFrame, agreement_matrix: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Left: Customer Share vs Estimated Payout Share
    prof = kmeans_profile.reindex(SEGMENT_ORDER)
    y_pos = np.arange(len(prof))
    height = 0.36
    b1 = axes[0].barh(y_pos - height / 2, prof["Customer_Pct"], height=height, label="% of Customers", color=PALETTE["primary"])
    b2 = axes[0].barh(y_pos + height / 2, prof["Payout_Share_Pct"], height=height, label="% of Est. Total Payout", color=PALETTE["secondary"])
    axes[0].bar_label(b1, fmt="%.1f%%", padding=3, fontsize=9)
    axes[0].bar_label(b2, fmt="%.1f%%", padding=3, fontsize=9)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(prof.index)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Share of Portfolio (%)")
    axes[0].set_title("K-Means Segments: Customer Count vs. Financial Exposure")
    axes[0].set_xlim(0, max(prof["Customer_Pct"].max(), prof["Payout_Share_Pct"].max()) * 1.2)
    axes[0].legend(frameon=True)
    axes[0].grid(axis="y", visible=False)

    # Right: K-Means vs Ward Hierarchical Agreement Heatmap
    sns.heatmap(
        agreement_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5,
        cbar_kws={"label": "Number of Customers"},
        ax=axes[1],
    )
    axes[1].set_title("Method Stability: K-Means vs. Ward Hierarchical Assignment")
    axes[1].set_xlabel("Ward Hierarchical Segment")
    axes[1].set_ylabel("K-Means Segment")
    axes[1].tick_params(axis="x", labelrotation=20)
    axes[1].tick_params(axis="y", labelrotation=0)

    fig.tight_layout()
    out_path = out_dir / "06_customer_segments_overview.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_charts(out_dir: Path = ASSETS_DIR) -> list[Path]:
    """Generate and save all static portfolio charts."""
    _configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    claims = load_claims()
    seg = run_segmentation_pipeline(claims, n_clusters=4, random_state=42)

    paths = [
        plot_duration_distribution(claims, out_dir),
        plot_long_claims_by_age_sex(claims, out_dir),
        plot_district_and_broker_rates(claims, out_dir),
        plot_age_adjusted_heatmaps(claims, out_dir),
        plot_cluster_diagnostics(seg.k_metrics, seg.linkage_matrix, out_dir),
        plot_segment_overview(seg.kmeans_profile, seg.agreement_matrix, out_dir),
    ]
    return paths


if __name__ == "__main__":
    saved = generate_all_charts()
    for p in saved:
        print(f"Saved chart: {p}")
