"""Executive Light-Theme Streamlit Dashboard — Belgian Disability Insurance Portfolio."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clustering import SEGMENT_ORDER, build_segment_profile, run_segmentation_pipeline
from src.data_prep import AGE_LABELS, load_claims, load_customers

st.set_page_config(
    page_title="Belgian Disability Insurance Portfolio | Actuarial Risk & Segmentation",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Executive Actuarial Palette ---
NAVY = "#0F2942"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#BE123C"
SLATE = "#64748B"

SEGMENT_COLORS = {
    "Long-Term Claimants": CRIMSON,
    "High-Annuity Short-Term": AMBER,
    "Repeat Claimants": "#2563EB",
    "Short-Term Low-Cost": TEAL,
}

# --- Custom Light Executive CSS ---
st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: #F8FAFC;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }}
        .exec-banner {{
            background: linear-gradient(135deg, {NAVY} 0%, #1E3A5F 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.75rem;
            border-radius: 12px;
            border-left: 6px solid {TEAL};
            margin-bottom: 1.1rem;
            box-shadow: 0 2px 8px rgba(15, 41, 66, 0.08);
        }}
        .exec-banner h1 {{
            color: #FFFFFF !important;
            font-size: 1.65rem !important;
            margin: 0 0 0.25rem 0 !important;
            padding: 0 !important;
            font-weight: 700 !important;
        }}
        .exec-banner p {{
            color: #CBD5E1;
            margin: 0;
            font-size: 0.95rem;
        }}
        .kpi-card {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid var(--accent, {NAVY});
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.6rem;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {SLATE};
            font-weight: 600;
            margin-bottom: 0.25rem;
        }}
        .kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {SLATE};
            margin-top: 0.2rem;
        }}
        .insight-box {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid {TEAL};
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin: 0.75rem 0;
            color: #1E293B;
        }}
        .section-heading {{
            color: {NAVY};
            font-weight: 700;
            font-size: 1.15rem;
            margin-top: 0.6rem;
            margin-bottom: 0.4rem;
            border-bottom: 2px solid #E2E8F0;
            padding-bottom: 0.3rem;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_card(label: str, value: str, subtitle: str, accent: str = NAVY) -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E293B", size=12),
        title_font=dict(color=NAVY, size=15),
        margin=dict(l=30, r=25, t=55, b=35),
    )
    return fig


@st.cache_data
def get_base_data():
    claims = load_claims()
    customers = load_customers()
    seg = run_segmentation_pipeline(claims, n_clusters=4, random_state=42)
    return claims, customers, seg.k_metrics, seg.agreement_matrix


claims_all, customers_all, k_metrics, agreement_matrix = get_base_data()

# --- Sidebar: Section Navigation & Portfolio Brief ---
st.sidebar.markdown(f"### 🛡️ Actuarial Risk Brief")
st.sidebar.caption("Belgian Disability Insurance Portfolio (1984–2017)")

page = st.sidebar.radio(
    "Report Section",
    [
        "Executive Overview",
        "Broker & District Risk",
        "Customer Segmentation",
        "SQL & Recommendations",
    ],
    label_visibility="collapsed",
)

st.sidebar.divider()
st.sidebar.markdown("**Cohort & Threshold Controls**")
cohort_mode = st.sidebar.radio(
    "Observation Window",
    ["All Claims (1984–2017)", "Mature Cohort (<= 2007)"],
    help="Claims filed after 2007 are right-censored for the 10+ year duration threshold.",
)
long_cutoff = st.sidebar.slider(
    "Long-Claim Threshold (Years)",
    min_value=5,
    max_value=15,
    value=10,
    step=1,
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Portfolio Snapshot**\n"
    "- 5,370 disability claims\n"
    "- 4,760 unique contracts\n"
    "- €92.2M est. payout exposure\n"
    "- SQLite + Python + Plotly"
)

# --- Header Banner ---
st.markdown(
    """
    <div class="exec-banner">
        <h1>Belgian Disability Insurance Portfolio — Claims Risk &amp; Segmentation</h1>
        <p>Actuarial analysis of long-duration claim drivers, broker underwriting variance, and unsupervised policyholder risk segments.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Compact Inline Filter Bar (Main Canvas) ---
with st.expander("Filter Portfolio Slice (District, Sex, Distribution Channel)", expanded=False):
    f1, f2, f3 = st.columns([2, 1, 1])
    districts = sorted(claims_all["District"].dropna().unique().tolist())
    sel_districts = f1.multiselect("District", districts, default=districts)
    sel_sexes = f2.multiselect("Sex", ["Male", "Female"], default=["Male", "Female"])
    sel_channels = f3.multiselect(
        "Channel",
        ["Broker", "Direct / Unassigned"],
        default=["Broker", "Direct / Unassigned"],
    )

# Apply filters
df = claims_all.copy()
if cohort_mode == "Mature Cohort (<= 2007)":
    df = df[df["Is_Mature_Cohort"]]
df = df[
    df["District"].isin(sel_districts)
    & df["Sex_label"].isin(sel_sexes)
    & df["Channel"].isin(sel_channels)
].copy()
df["Long_claim_dynamic"] = df["Duration"] >= long_cutoff

if df.empty:
    st.warning("No claim records match the current filter selection. Expand the filter bar above to adjust.")
    st.stop()

# --- KPI Card Row (Visible Across Analytical Pages) ---
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Total Claims", f"{len(df):,}", cohort_mode, NAVY)
with k2:
    render_kpi_card("Unique Contracts", f"{df['Contract_number'].nunique():,}", "Policyholder base", TEAL)
with k3:
    render_kpi_card(
        f"Long-Claim Rate (>={long_cutoff}y)",
        f"{df['Long_claim_dynamic'].mean() * 100:.1f}%",
        f"{int(df['Long_claim_dynamic'].sum()):,} extended claims",
        CRIMSON,
    )
with k4:
    render_kpi_card(
        "Avg Claim Duration",
        f"{df['Duration'].mean():.2f} yrs",
        f"Median: {df['Duration'].median():.1f} yrs",
        AMBER,
    )
with k5:
    render_kpi_card(
        "Est. Payout Exposure",
        f"€{df['Estimated_Total_Payout'].sum() / 1e6:,.1f}M",
        f"Avg annuity: €{df['Annuity'].mean():,.0f}/yr",
        NAVY,
    )

# =============================================================================
# PAGE 1: EXECUTIVE OVERVIEW
# =============================================================================
if page == "Executive Overview":
    st.markdown('<div class="section-heading">Claim Longevity &amp; Demographic Risk Profile</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        dur_counts = df["Duration"].value_counts().sort_index().reset_index()
        dur_counts.columns = ["Duration", "Claims"]
        dur_counts["Category"] = np.where(
            dur_counts["Duration"] >= long_cutoff,
            f"Long (>= {long_cutoff} yrs)",
            f"Short (< {long_cutoff} yrs)",
        )
        fig_dur = px.bar(
            dur_counts,
            x="Duration",
            y="Claims",
            color="Category",
            color_discrete_map={
                f"Short (< {long_cutoff} yrs)": NAVY,
                f"Long (>= {long_cutoff} yrs)": CRIMSON,
            },
            title="Distribution of Claim Duration (Years)",
        )
        fig_dur.update_layout(xaxis=dict(dtick=1), legend_title_text="", legend=dict(orientation="h", y=1.08))
        st.plotly_chart(style_plotly(fig_dur), width="stretch")

    with c2:
        age_sex = (
            df.groupby(["Age_group", "Sex_label"], observed=True)["Long_claim_dynamic"]
            .mean()
            .mul(100)
            .reset_index()
            .rename(columns={"Long_claim_dynamic": "Long_Claim_Pct"})
        )
        fig_age = px.bar(
            age_sex,
            x="Age_group",
            y="Long_Claim_Pct",
            color="Sex_label",
            barmode="group",
            text=age_sex["Long_Claim_Pct"].map(lambda v: f"{v:.1f}%"),
            color_discrete_map={"Male": NAVY, "Female": TEAL},
            category_orders={"Age_group": AGE_LABELS},
            title=f"Long-Claim Rate (>= {long_cutoff} yrs) by Age Group & Sex",
            labels={"Age_group": "Age at Claim Start", "Long_Claim_Pct": "Long-Claim Rate (%)"},
        )
        fig_age.update_traces(textposition="outside")
        fig_age.update_layout(
            legend_title_text="",
            legend=dict(orientation="h", y=1.08),
            yaxis_range=[0, max(65, age_sex["Long_Claim_Pct"].max() * 1.2)],
        )
        st.plotly_chart(style_plotly(fig_age), width="stretch")

    st.markdown(
        """
        <div class="insight-box">
            <strong>Executive Takeaway:</strong> Claim duration is sharply bimodal—33.6% of claims resolve in Year 1,
            while a secondary retirement-cap spike occurs at Year 21 (4.7%). Younger claimants and male policyholders
            carry the highest long-duration risk across every age bracket, and brokered claims experience a
            <strong>27.8%</strong> long-claim rate versus <strong>4.2%</strong> in the Direct / Unassigned channel.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Channel Risk &amp; Exposure Summary</div>', unsafe_allow_html=True)
    ch_df = (
        df.groupby("Channel")
        .agg(
            Claims=("Duration", "size"),
            Long_Claim_Pct=("Long_claim_dynamic", lambda s: s.mean() * 100),
            Avg_Duration=("Duration", "mean"),
            Avg_Annuity=("Annuity", "mean"),
            Est_Payout_M=("Estimated_Total_Payout", lambda s: s.sum() / 1e6),
        )
        .reset_index()
    )
    st.dataframe(
        ch_df.style.format(
            {
                "Claims": "{:,.0f}",
                "Long_Claim_Pct": "{:.1f}%",
                "Avg_Duration": "{:.2f} yrs",
                "Avg_Annuity": "€{:,.0f}",
                "Est_Payout_M": "€{:,.2f}M",
            }
        ),
        width="stretch",
        hide_index=True,
    )

# =============================================================================
# PAGE 2: BROKER & DISTRICT RISK
# =============================================================================
elif page == "Broker & District Risk":
    st.markdown('<div class="section-heading">Regional &amp; Broker Underwriting Variance</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        dist_df = (
            df.groupby("District")
            .agg(Claims=("Duration", "size"), Long_Rate=("Long_claim_dynamic", "mean"))
            .assign(Long_Pct=lambda d: d["Long_Rate"] * 100)
            .sort_values("Long_Pct", ascending=True)
            .reset_index()
        )
        fig_dist = px.bar(
            dist_df,
            x="Long_Pct",
            y="District",
            orientation="h",
            text=dist_df["Long_Pct"].map(lambda v: f"{v:.1f}%"),
            hover_data=["Claims"],
            title="Long-Claim Rate by District",
            labels={"Long_Pct": "Long-Claim Rate (%)"},
            color_discrete_sequence=[NAVY],
        )
        fig_dist.update_traces(textposition="outside")
        fig_dist.update_layout(xaxis_range=[0, dist_df["Long_Pct"].max() * 1.22])
        st.plotly_chart(style_plotly(fig_dist), width="stretch")

    with c2:
        broker_only = df[df["Broker_ID"] != "Direct / Unassigned"]
        top15 = (
            broker_only.groupby("Broker_ID")
            .agg(Claims=("Duration", "size"), Long_Rate=("Long_claim_dynamic", "mean"))
            .nlargest(15, "Claims")
        )
        direct_sub = df[df["Broker_ID"] == "Direct / Unassigned"]
        if not direct_sub.empty:
            direct_row = pd.DataFrame(
                {"Claims": [len(direct_sub)], "Long_Rate": [direct_sub["Long_claim_dynamic"].mean()]},
                index=["Direct / Unassigned"],
            )
            broker_chart_df = pd.concat([top15, direct_row])
        else:
            broker_chart_df = top15

        broker_chart_df = (
            broker_chart_df.assign(Long_Pct=lambda d: d["Long_Rate"] * 100)
            .sort_values("Long_Pct", ascending=True)
            .reset_index()
            .rename(columns={"index": "Broker_ID"})
        )
        broker_chart_df["Risk Tier"] = np.where(
            broker_chart_df["Broker_ID"] == "Direct / Unassigned",
            "Direct / Unassigned",
            np.where(broker_chart_df["Long_Pct"] >= 35, "Elevated (>= 35%)", "Standard (< 35%)"),
        )
        fig_broker = px.bar(
            broker_chart_df,
            x="Long_Pct",
            y="Broker_ID",
            orientation="h",
            color="Risk Tier",
            text=broker_chart_df["Long_Pct"].map(lambda v: f"{v:.1f}%"),
            hover_data=["Claims"],
            color_discrete_map={
                "Elevated (>= 35%)": CRIMSON,
                "Standard (< 35%)": TEAL,
                "Direct / Unassigned": SLATE,
            },
            title="Top 15 Brokers by Volume vs. Direct Channel",
            labels={"Long_Pct": "Long-Claim Rate (%)", "Broker_ID": "Broker ID"},
        )
        fig_broker.update_traces(textposition="outside")
        fig_broker.update_layout(
            xaxis_range=[0, broker_chart_df["Long_Pct"].max() * 1.22],
            legend_title_text="",
            legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(style_plotly(fig_broker), width="stretch")

    st.markdown('<div class="section-heading">Age-Adjusted Risk Heatmaps (Cells with &lt; 10 Claims Masked)</div>', unsafe_allow_html=True)
    h1, h2 = st.columns(2)
    with h1:
        top15_ids = broker_only["Broker_ID"].value_counts().nlargest(15).index
        b_sub = broker_only[broker_only["Broker_ID"].isin(top15_ids)]
        if not b_sub.empty:
            bg = b_sub.groupby(["Broker_ID", "Age_group"], observed=True)["Long_claim_dynamic"]
            b_mat = (bg.mean().unstack().reindex(columns=AGE_LABELS) * 100).where(
                bg.size().unstack().reindex(columns=AGE_LABELS) >= 10
            )
            order_b = b_sub.groupby("Broker_ID")["Long_claim_dynamic"].mean().sort_values(ascending=False).index
            b_mat = b_mat.reindex(order_b)
            fig_hb = px.imshow(
                b_mat.round(1),
                text_auto=True,
                color_continuous_scale="Tealrose",
                zmin=0,
                zmax=80,
                aspect="auto",
                title="Top 15 Brokers × Age Group (%)",
                labels={"x": "Age Group", "y": "Broker ID", "color": "Long %"},
            )
            st.plotly_chart(style_plotly(fig_hb), width="stretch")

    with h2:
        dg = df.groupby(["District", "Age_group"], observed=True)["Long_claim_dynamic"]
        d_mat = (dg.mean().unstack().reindex(columns=AGE_LABELS) * 100).where(
            dg.size().unstack().reindex(columns=AGE_LABELS) >= 10
        )
        order_d = df.groupby("District")["Long_claim_dynamic"].mean().sort_values(ascending=False).index
        d_mat = d_mat.reindex(order_d)
        fig_hd = px.imshow(
            d_mat.round(1),
            text_auto=True,
            color_continuous_scale="Tealrose",
            zmin=0,
            zmax=80,
            aspect="auto",
            title="District × Age Group (%)",
            labels={"x": "Age Group", "y": "District", "color": "Long %"},
        )
        st.plotly_chart(style_plotly(fig_hd), width="stretch")

# =============================================================================
# PAGE 3: CUSTOMER SEGMENTATION
# =============================================================================
elif page == "Customer Segmentation":
    st.markdown('<div class="section-heading">Unsupervised Policyholder Risk Segments (4,760 Contracts)</div>', unsafe_allow_html=True)
    method_choice = st.radio(
        "Segmentation Algorithm",
        ["K-Means (k = 4, Primary)", "Ward Hierarchical (k = 4, Cross-Check)"],
        horizontal=True,
    )
    seg_col = "KMeans_Segment" if method_choice.startswith("K-Means") else "Hierarchical_Segment"

    cust_filt = customers_all[
        customers_all["District"].isin(sel_districts)
        & customers_all["Sex_label"].isin(sel_sexes)
        & customers_all["Channel"].isin(sel_channels)
    ].copy()
    prof = build_segment_profile(cust_filt, seg_col).reset_index().rename(columns={seg_col: "Segment"})

    s1, s2 = st.columns(2)
    with s1:
        share_long = prof.melt(
            id_vars="Segment",
            value_vars=["Customer_Pct", "Payout_Share_Pct"],
            var_name="Metric",
            value_name="Percent",
        )
        share_long["Metric"] = share_long["Metric"].map(
            {"Customer_Pct": "% of Customers", "Payout_Share_Pct": "% of Est. Payout"}
        )
        fig_share = px.bar(
            share_long,
            x="Percent",
            y="Segment",
            color="Metric",
            barmode="group",
            orientation="h",
            text=share_long["Percent"].map(lambda v: f"{v:.1f}%"),
            color_discrete_map={"% of Customers": NAVY, "% of Est. Payout": AMBER},
            category_orders={"Segment": SEGMENT_ORDER},
            title="Headcount Share vs. Estimated Financial Exposure",
        )
        fig_share.update_traces(textposition="outside")
        fig_share.update_layout(
            xaxis_range=[0, max(55, share_long["Percent"].max() * 1.2)],
            legend_title_text="",
            legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(style_plotly(fig_share), width="stretch")

    with s2:
        fig_scatter = px.scatter(
            cust_filt,
            x="Avg_Duration",
            y="Avg_Annuity",
            color=seg_col,
            size="Claims_Count",
            hover_data=["District", "Broker_ID", "Total_Estimated_Payout"],
            color_discrete_map=SEGMENT_COLORS,
            category_orders={seg_col: SEGMENT_ORDER},
            log_y=True,
            opacity=0.68,
            title="Contract Risk Landscape: Duration vs. Annual Annuity (Log Scale)",
            labels={"Avg_Duration": "Avg Claim Duration (Years)", "Avg_Annuity": "Avg Annual Annuity (€)"},
        )
        fig_scatter.update_layout(legend_title_text="")
        st.plotly_chart(style_plotly(fig_scatter), width="stretch")

    st.markdown('<div class="section-heading">Segment Profile Comparison Table</div>', unsafe_allow_html=True)
    display_cols = {
        "Segment": "Segment",
        "Customer_Count": "Customers",
        "Customer_Pct": "Customers (%)",
        "Payout_Share_Pct": "Est. Payout (%)",
        "Avg_Claims": "Avg Claims",
        "Avg_Duration": "Avg Duration (yrs)",
        "Avg_Annuity": "Avg Annuity (€)",
        "Long_Claim_Pct": "Long-Claim (%)",
        "Female_Pct": "Female (%)",
        "Top_District": "Top District",
        "Top_Broker": "Top Broker",
    }
    st.dataframe(
        prof[list(display_cols.keys())]
        .rename(columns=display_cols)
        .style.format(
            {
                "Customers": "{:,.0f}",
                "Customers (%)": "{:.1f}%",
                "Est. Payout (%)": "{:.1f}%",
                "Avg Claims": "{:.2f}",
                "Avg Duration (yrs)": "{:.2f}",
                "Avg Annuity (€)": "€{:,.0f}",
                "Long-Claim (%)": "{:.1f}%",
                "Female (%)": "{:.1f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Cluster Validation Diagnostics (Elbow WCSS, Silhouette & Method Agreement)"):
        d1, d2 = st.columns(2)
        with d1:
            fig_el = go.Figure()
            fig_el.add_trace(
                go.Scatter(
                    x=k_metrics["k"],
                    y=k_metrics["inertia"],
                    mode="lines+markers",
                    name="WCSS Inertia",
                    line=dict(color=NAVY, width=2.5),
                )
            )
            fig_el.add_vline(x=4, line_dash="dash", line_color=CRIMSON)
            fig_el.update_layout(title="Elbow Method (Total WCSS)", xaxis_title="k", yaxis_title="Inertia")
            st.plotly_chart(style_plotly(fig_el), width="stretch")

        with d2:
            sil_df = k_metrics.dropna(subset=["silhouette"])
            fig_sil = px.line(
                sil_df,
                x="k",
                y="silhouette",
                markers=True,
                title="Silhouette Score across k (Peak at k = 4: 0.442)",
                labels={"k": "Number of Clusters (k)", "silhouette": "Silhouette Score"},
                color_discrete_sequence=[TEAL],
            )
            fig_sil.add_vline(x=4, line_dash="dash", line_color=CRIMSON)
            st.plotly_chart(style_plotly(fig_sil), width="stretch")

        st.markdown("**K-Means vs. Ward Hierarchical Agreement Matrix (87.7% Exact Match):**")
        st.dataframe(agreement_matrix, width="stretch")

# =============================================================================
# PAGE 4: SQL & RECOMMENDATIONS
# =============================================================================
else:
    st.markdown('<div class="section-heading">Strategic Recommendations for Claims &amp; Underwriting</div>', unsafe_allow_html=True)
    r1, r2 = st.columns(2)
    with r1:
        st.markdown(
            """
            <div class="insight-box">
                <strong>1. Early Return-to-Work (RTW) for Long-Term Risk Profile</strong><br/>
                Long-Term Claimants (26% of contracts, avg 15.8 yrs) drive 35% of cumulative payouts.
                Prioritize proactive medical and vocational rehabilitation within the first 12 months
                for younger and male claimants.
            </div>
            <div class="insight-box">
                <strong>2. Audit Elevated-Risk Brokers &amp; Benchmark Best Practices</strong><br/>
                Even within identical age groups (e.g., ages 40–49), long-claim rates span 5%–67% across
                brokers. Review underwriting practices for <code>70075182</code>, <code>147279</code>, and
                <code>97336389</code> against low-risk benchmark <code>5614684</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            """
            <div class="insight-box">
                <strong>3. Dedicated Triage for Repeat Claimants (10.1% of Contracts)</strong><br/>
                483 contracts average 2.24 claims each and drive 16.7% of total payouts. Separate chronic
                recurring medical conditions from potential policy misuse through structured review.
            </div>
            <div class="insight-box">
                <strong>4. Near-Term Reserve Focus on High-Annuity Contracts</strong><br/>
                High-Annuity Short-Term contracts (25% of contracts, avg €12.7k/yr) account for 41.4%
                of estimated payouts despite recovering in ~3 years.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">SQL Analytics &amp; Feature Mart Scripts</div>', unsafe_allow_html=True)
    st.caption(
        "All portfolio KPIs, age-adjusted broker rankings, and the 4,760-contract customer feature mart "
        "are implemented in standalone SQL scripts validated with 100% parity via SQLite."
    )
    sql_dir = REPO_ROOT / "sql"
    sql_files = sorted(sql_dir.glob("*.sql"))
    if sql_files:
        selected_sql = st.selectbox("Inspect SQL Script", [f.name for f in sql_files])
        sql_path = sql_dir / selected_sql
        st.code(sql_path.read_text(encoding="utf-8"), language="sql")
