"""Customer segmentation using K-Means and Ward Hierarchical Clustering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data_prep import CUSTOMERS_CSV, aggregate_customer_data, get_mode, load_claims

CLUSTER_FEATURES = [
    "Claims_Count",
    "Avg_Duration",
    "Avg_Annuity",
    "Total_Annuity",
    "Avg_Cumulative_Disability",
]

SEGMENT_ORDER = [
    "Long-Term Claimants",
    "High-Annuity Short-Term",
    "Repeat Claimants",
    "Short-Term Low-Cost",
]


@dataclass
class SegmentationResults:
    customers: pd.DataFrame
    X_scaled: pd.DataFrame
    k_metrics: pd.DataFrame
    linkage_matrix: np.ndarray
    kmeans_profile: pd.DataFrame
    hierarchical_profile: pd.DataFrame
    agreement_matrix: pd.DataFrame
    feature_corr: pd.DataFrame


def prepare_clustering_matrix(customers: pd.DataFrame) -> pd.DataFrame:
    """Log-transform skewed monetary features and standardize all clustering variables."""
    features = customers[CLUSTER_FEATURES].copy()
    features[["Avg_Annuity", "Total_Annuity"]] = np.log1p(
        features[["Avg_Annuity", "Total_Annuity"]]
    )
    scaler = StandardScaler()
    scaled = pd.DataFrame(
        scaler.fit_transform(features),
        index=customers.index,
        columns=CLUSTER_FEATURES,
    )
    return scaled


def evaluate_kmeans_range(
    X_scaled: pd.DataFrame,
    k_min: int = 1,
    k_max: int = 8,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute standard WCSS inertia, Silhouette score, and Davies-Bouldin index across k."""
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels = model.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels) if k >= 2 else np.nan
        dbi = davies_bouldin_score(X_scaled, labels) if k >= 2 else np.nan
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(sil) if pd.notna(sil) else np.nan,
                "davies_bouldin": float(dbi) if pd.notna(dbi) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _label_four_clusters(customers: pd.DataFrame, raw_col: str) -> dict[int, str]:
    """Deterministically map 4 numeric cluster IDs to business-meaningful segment names."""
    summary = customers.groupby(raw_col).agg(
        Avg_Claims=("Claims_Count", "mean"),
        Avg_Duration=("Avg_Duration", "mean"),
        Avg_Annuity=("Avg_Annuity", "mean"),
    )
    remaining = set(summary.index.tolist())
    mapping: dict[int, str] = {}

    repeat_id = summary.loc[list(remaining), "Avg_Claims"].idxmax()
    mapping[repeat_id] = "Repeat Claimants"
    remaining.remove(repeat_id)

    long_id = summary.loc[list(remaining), "Avg_Duration"].idxmax()
    mapping[long_id] = "Long-Term Claimants"
    remaining.remove(long_id)

    high_annuity_id = summary.loc[list(remaining), "Avg_Annuity"].idxmax()
    mapping[high_annuity_id] = "High-Annuity Short-Term"
    remaining.remove(high_annuity_id)

    low_cost_id = next(iter(remaining))
    mapping[low_cost_id] = "Short-Term Low-Cost"

    return mapping


def build_segment_profile(customers: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    """Build an executive-ready profile table for a given segmentation column."""
    total_customers = len(customers)
    total_payout = customers["Total_Estimated_Payout"].sum()

    profile = (
        customers.groupby(segment_col, observed=False)
        .agg(
            Customer_Count=("Claims_Count", "size"),
            Avg_Claims=("Claims_Count", "mean"),
            Avg_Duration=("Avg_Duration", "mean"),
            Avg_Annuity=("Avg_Annuity", "mean"),
            Avg_Disability_Intensity=("Avg_Disability_Intensity", "mean"),
            Total_Estimated_Payout=("Total_Estimated_Payout", "sum"),
            Long_Claim_Pct=("Long_Claim_Share", lambda s: s.mean() * 100),
            Female_Pct=("Sex", lambda s: (s == 2).mean() * 100),
            Avg_Age_At_Claim=("Avg_Age_At_Claim", "mean"),
            Top_District=("District", get_mode),
            Top_Broker=("Broker_ID", lambda s: get_mode(s[s != "Direct / Unassigned"])),
        )
        .reindex(SEGMENT_ORDER)
    )
    profile["Customer_Pct"] = profile["Customer_Count"] / total_customers * 100
    profile["Payout_Share_Pct"] = profile["Total_Estimated_Payout"] / total_payout * 100
    return profile


def run_segmentation_pipeline(
    claims: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> SegmentationResults:
    """Run full customer aggregation, K-Means, and Ward hierarchical segmentation."""
    customers = aggregate_customer_data(claims)
    X_scaled = prepare_clustering_matrix(customers)
    k_metrics = evaluate_kmeans_range(X_scaled, k_min=1, k_max=8, random_state=random_state)

    # 1. K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    customers["KMeans_Cluster_ID"] = kmeans.fit_predict(X_scaled) + 1
    km_map = _label_four_clusters(customers, "KMeans_Cluster_ID")
    customers["KMeans_Segment"] = customers["KMeans_Cluster_ID"].map(km_map)

    # 2. Ward Hierarchical Clustering
    Z = linkage(X_scaled, method="ward")
    customers["Hierarchical_Cluster_ID"] = fcluster(Z, t=n_clusters, criterion="maxclust")
    hc_map = _label_four_clusters(customers, "Hierarchical_Cluster_ID")
    customers["Hierarchical_Segment"] = customers["Hierarchical_Cluster_ID"].map(hc_map)

    kmeans_profile = build_segment_profile(customers, "KMeans_Segment")
    hierarchical_profile = build_segment_profile(customers, "Hierarchical_Segment")
    agreement_matrix = pd.crosstab(
        customers["KMeans_Segment"],
        customers["Hierarchical_Segment"],
    ).reindex(index=SEGMENT_ORDER, columns=SEGMENT_ORDER, fill_value=0)

    feature_corr = customers[CLUSTER_FEATURES].corr().round(3)

    return SegmentationResults(
        customers=customers,
        X_scaled=X_scaled,
        k_metrics=k_metrics,
        linkage_matrix=Z,
        kmeans_profile=kmeans_profile,
        hierarchical_profile=hierarchical_profile,
        agreement_matrix=agreement_matrix,
        feature_corr=feature_corr,
    )


def save_segmented_customers(
    output_csv: Path | str = CUSTOMERS_CSV,
    random_state: int = 42,
) -> SegmentationResults:
    """Run segmentation on cleaned claims CSV and save customer-level CSV."""
    claims = load_claims()
    results = run_segmentation_pipeline(claims, n_clusters=4, random_state=random_state)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.customers.to_csv(output_path, index=False)
    return results


if __name__ == "__main__":
    res = save_segmented_customers()
    print(f"Saved {len(res.customers):,} segmented customers to {CUSTOMERS_CSV}")
    print("\nK-Means Cluster Validation Metrics:")
    print(res.k_metrics.round(3).to_string(index=False))
    print("\nK-Means Segment Profile:")
    print(res.kmeans_profile.round(2).to_string())
