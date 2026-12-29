"""
India Geospatial Sales & Expansion Analytics Dashboard
VirtualWorks Data Analytics Internship - Task 4
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="India Geospatial Sales & Expansion Analytics",
    page_icon=":material/map:",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


def format_inr_exact(val: float) -> str:
    """Format exact INR currency with minus sign placed cleanly before ₹."""
    return f"-₹{abs(val):,.2f}" if val < 0 else f"₹{val:,.2f}"


def format_inr_compact(val: float) -> str:
    """Format INR cleanly in Crores or Lakhs for KPI cards and labels."""
    abs_val = abs(val)
    sign = "-" if val < 0 else ""
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val / 1e7:.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}₹{abs_val / 1e5:.2f} L"
    return f"{sign}₹{abs_val:,.0f}"


@st.cache_data(show_spinner="Loading cleaned India store sales data...")
def load_sales_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "store_sales_india_cleaned.csv")
    df["order_date"] = pd.to_datetime(df["order_date"], format="%Y-%m-%d")
    df["order_year"] = df["order_year"].astype(int)
    return df


@st.cache_data(show_spinner="Loading India state boundaries...")
def load_india_geojson() -> dict:
    with open(DATA_DIR / "india_states.geojson", "r", encoding="utf-8") as f:
        return json.load(f)


def minmax_scale(series: pd.Series) -> pd.Series:
    """Normalize numeric series to [0, 1] safely guarding zero variance or missing values."""
    clean = pd.to_numeric(series, errors="coerce").fillna(0.0)
    rng = clean.max() - clean.min()
    if pd.isna(rng) or rng == 0:
        return pd.Series(0.5, index=series.index)
    return (clean - clean.min()) / rng


@st.cache_data(show_spinner=False)
def compute_dynamic_state_strategy(df_source: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], dict[str, float]]:
    """Compute state metrics, Demand/Presence thresholds, and dynamic Expansion & Avoidance rankings."""
    state_agg = df_source.groupby(["state", "region"], as_index=False).agg(
        total_sales=("sales_inr", "sum"),
        total_profit=("profit_inr", "sum"),
        total_orders=("order_id", "nunique"),
        unique_customers=("customer_id", "nunique"),
        total_quantity=("quantity", "sum"),
        avg_discount=("discount", "mean"),
    )

    yr = (
        df_source.pivot_table(index="state", columns="order_year", values="sales_inr", aggfunc="sum", fill_value=0.0)
        .reset_index()
    )
    for yr_col in [2024, 2025]:
        if yr_col not in yr.columns:
            yr[yr_col] = 0.0
    yr = yr[["state", 2024, 2025]].rename(columns={2024: "sales_2024", 2025: "sales_2025"})
    s = state_agg.merge(yr, on="state", how="left")

    s["avg_sales_per_customer"] = np.where(s["unique_customers"] > 0, s["total_sales"] / s["unique_customers"], 0.0)
    s["profit_margin_pct"] = np.where(s["total_sales"] > 0, (s["total_profit"] / s["total_sales"]) * 100.0, 0.0)
    s["avg_order_value"] = np.where(s["total_orders"] > 0, s["total_sales"] / s["total_orders"], 0.0)
    s["sales_growth_pct"] = np.where(
        s["sales_2024"] > 0, ((s["sales_2025"] - s["sales_2024"]) / s["sales_2024"]) * 100.0, 0.0
    )

    med_cust = float(s["unique_customers"].median())
    med_spc = float(s["avg_sales_per_customer"].median())
    med_growth = float(s["sales_growth_pct"].median())

    s["presence_level"] = np.where(s["unique_customers"] > med_cust, "High Presence", "Low Presence")
    s["demand_level"] = np.where(
        (s["avg_sales_per_customer"] > med_spc) & (s["sales_growth_pct"] > med_growth),
        "High Demand",
        "Low Demand",
    )
    s["quadrant"] = s["demand_level"] + " – " + s["presence_level"]

    s["norm_sales_per_customer"] = minmax_scale(s["avg_sales_per_customer"])
    s["norm_sales_growth"] = minmax_scale(s["sales_growth_pct"])
    s["norm_profit_margin"] = minmax_scale(s["profit_margin_pct"])
    s["norm_total_profit"] = minmax_scale(s["total_profit"])
    s["norm_presence"] = minmax_scale(s["unique_customers"])
    s["low_presence_score"] = 1.0 - s["norm_presence"]

    s["demand_score"] = 0.50 * s["norm_sales_per_customer"] + 0.50 * s["norm_sales_growth"]
    s["profitability_score"] = 0.50 * s["norm_profit_margin"] + 0.50 * s["norm_total_profit"]
    s["expansion_score"] = (
        0.45 * s["demand_score"] + 0.30 * s["low_presence_score"] + 0.25 * s["profitability_score"]
    )
    s["market_health_score"] = (
        0.35 * s["norm_sales_per_customer"] + 0.30 * s["norm_sales_growth"] + 0.35 * s["norm_profit_margin"]
    )

    # Dynamic Top 3 Expansion Opportunities (no hardcoded states)
    eligible_expand = s[
        (s["presence_level"] == "Low Presence")
        & (s["demand_level"] == "High Demand")
        & (s["total_profit"] > 0)
        & (s["sales_growth_pct"] > 0)
    ].sort_values("expansion_score", ascending=False)

    if len(eligible_expand) < 3:
        remaining = s[(~s["state"].isin(eligible_expand["state"])) & (s["total_profit"] > 0)].sort_values(
            "expansion_score", ascending=False
        )
        eligible_expand = pd.concat([eligible_expand, remaining], ignore_index=True)
    top3_expand = eligible_expand.head(3)["state"].tolist()

    # Dynamic Bottom 2 Lower-Priority States (no hardcoded states)
    avoid_pool = s[
        (~s["state"].isin(top3_expand))
        & ((s["total_profit"] <= 0) | (s["sales_growth_pct"] <= 0) | (s["demand_level"] == "Low Demand"))
    ].sort_values("market_health_score", ascending=True)
    if len(avoid_pool) < 2:
        avoid_pool = s[~s["state"].isin(top3_expand)].sort_values("market_health_score", ascending=True)
    top2_avoid = avoid_pool.head(2)["state"].tolist()

    s["expansion_status"] = np.where(
        s["state"].isin(top3_expand),
        "Recommended Expansion (Top 3)",
        np.where(
            s["state"].isin(top2_avoid),
            "Lower Priority / Postpone (Bottom 2)",
            np.where(s["quadrant"] == "High Demand – Low Presence", "Secondary Opportunity", "Monitor / Maintain"),
        ),
    )

    benchmarks = {"med_cust": med_cust, "med_spc": med_spc, "med_growth": med_growth}
    return s.sort_values("total_sales", ascending=False).reset_index(drop=True), top3_expand, top2_avoid, benchmarks


def compute_filtered_summaries(
    df_filtered: pd.DataFrame, df_yoy_scope: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate filtered data to state and city levels safely."""
    if df_filtered.empty:
        return pd.DataFrame(), pd.DataFrame()

    state_df = df_filtered.groupby(["state", "region"], as_index=False).agg(
        total_sales=("sales_inr", "sum"),
        total_profit=("profit_inr", "sum"),
        total_orders=("order_id", "nunique"),
        unique_customers=("customer_id", "nunique"),
        total_quantity=("quantity", "sum"),
        avg_discount=("discount", "mean"),
    )

    state_df["profit_margin_pct"] = np.where(
        state_df["total_sales"] > 0, (state_df["total_profit"] / state_df["total_sales"]) * 100.0, 0.0
    )
    state_df["avg_sales_per_customer"] = np.where(
        state_df["unique_customers"] > 0, state_df["total_sales"] / state_df["unique_customers"], 0.0
    )
    state_df["avg_order_value"] = np.where(
        state_df["total_orders"] > 0, state_df["total_sales"] / state_df["total_orders"], 0.0
    )

    # YoY growth across 2024 vs 2025 within the current region/state/city/category scope
    yr = (
        df_yoy_scope.pivot_table(index="state", columns="order_year", values="sales_inr", aggfunc="sum", fill_value=0.0)
        .reset_index()
    )
    for yr_col in [2024, 2025]:
        if yr_col not in yr.columns:
            yr[yr_col] = 0.0
    yr = yr[["state", 2024, 2025]].rename(columns={2024: "sales_2024", 2025: "sales_2025"})

    state_df = state_df.merge(yr, on="state", how="left")
    state_df["sales_growth_pct"] = np.where(
        state_df["sales_2024"] > 0,
        ((state_df["sales_2025"] - state_df["sales_2024"]) / state_df["sales_2024"]) * 100.0,
        0.0,
    )

    city_df = df_filtered.groupby(["city", "state", "region", "latitude", "longitude"], as_index=False).agg(
        total_sales=("sales_inr", "sum"),
        total_profit=("profit_inr", "sum"),
        total_orders=("order_id", "nunique"),
        unique_customers=("customer_id", "nunique"),
    )
    city_df["profit_margin_pct"] = np.where(
        city_df["total_sales"] > 0, (city_df["total_profit"] / city_df["total_sales"]) * 100.0, 0.0
    )
    city_df["avg_sales_per_customer"] = np.where(
        city_df["unique_customers"] > 0, city_df["total_sales"] / city_df["unique_customers"], 0.0
    )
    return state_df.sort_values("total_sales", ascending=False), city_df.sort_values("total_sales", ascending=False)


def build_state_choropleth(state_df: pd.DataFrame, geojson: dict) -> go.Figure:
    all_geo = [f["properties"]["ST_NM"] for f in geojson["features"]]
    uncovered = sorted(set(all_geo) - set(state_df["state"]))
    fig = go.Figure()

    if uncovered:
        fig.add_trace(
            go.Choropleth(
                geojson=geojson,
                locations=uncovered,
                featureidkey="properties.ST_NM",
                z=[0] * len(uncovered),
                colorscale=[[0, "#F1F5F9"], [1, "#F1F5F9"]],
                showscale=False,
                marker_line_color="#94A3B8",
                marker_line_width=0.7,
                name="Outside filter / no coverage",
                showlegend=True,
                hovertemplate="<b>%{location}</b><br>No active sales in current selection<extra></extra>",
            )
        )

    custom_data = np.stack(
        [
            state_df["region"],
            state_df["total_sales"],
            state_df["total_profit"],
            state_df["profit_margin_pct"],
            state_df["total_orders"],
            state_df["unique_customers"],
            state_df["avg_sales_per_customer"],
            state_df["sales_growth_pct"],
        ],
        axis=-1,
    )
    fig.add_trace(
        go.Choropleth(
            geojson=geojson,
            locations=state_df["state"],
            featureidkey="properties.ST_NM",
            z=state_df["total_sales"],
            colorscale="YlGnBu",
            zmin=0,
            zmax=max(float(state_df["total_sales"].max()), 1.0),
            marker_line_color="#334155",
            marker_line_width=1.0,
            name="Selected States",
            showlegend=True,
            colorbar=dict(title="Sales (INR)", tickprefix="₹", tickformat=",.0f", len=0.8, thickness=15),
            customdata=custom_data,
            hovertemplate=(
                "<b>%{location}</b> (%{customdata[0]})<br>"
                "Total Sales: ₹%{customdata[1]:,.2f}<br>"
                "Total Profit: ₹%{customdata[2]:,.2f} (%{customdata[3]:+.2f}%)<br>"
                "Orders: %{customdata[4]:,} | Unique Customers: %{customdata[5]:,}<br>"
                "Sales/Customer: ₹%{customdata[6]:,.2f} | YoY Growth: %{customdata[7]:+.1f}%<extra></extra>"
            ),
        )
    )
    fig.update_geos(
        visible=False,
        projection_type="mercator",
        lonaxis_range=[67.5, 98.0],
        lataxis_range=[6.0, 37.5],
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        height=520,
        margin=dict(l=0, r=0, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="center", x=0.45),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_city_bubble_map(city_df: pd.DataFrame, geojson: dict) -> go.Figure:
    all_geo = [f["properties"]["ST_NM"] for f in geojson["features"]]
    fig = go.Figure()
    fig.add_trace(
        go.Choropleth(
            geojson=geojson,
            locations=all_geo,
            featureidkey="properties.ST_NM",
            z=[1] * len(all_geo),
            colorscale=[[0, "#F8FAFC"], [1, "#F8FAFC"]],
            showscale=False,
            marker_line_color="#CBD5E1",
            marker_line_width=0.8,
            hoverinfo="skip",
            name="India States",
            showlegend=True,
        )
    )
    city_plot = city_df.sort_values("total_sales", ascending=False).reset_index(drop=True)
    max_sales = max(float(city_plot["total_sales"].max()), 1.0)
    size_ref = 2.0 * max_sales / (34.0 ** 2)
    custom_data = np.stack(
        [
            city_plot["state"],
            city_plot["total_sales"],
            city_plot["total_profit"],
            city_plot["profit_margin_pct"],
            city_plot["unique_customers"],
            city_plot["total_orders"],
        ],
        axis=-1,
    )
    fig.add_trace(
        go.Scattergeo(
            lat=city_plot["latitude"],
            lon=city_plot["longitude"],
            mode="markers",
            name="Cities (Size = Sales, Color = Profit Margin %)",
            showlegend=True,
            marker=dict(
                size=city_plot["total_sales"],
                sizemode="area",
                sizeref=size_ref,
                sizemin=7,
                color=city_plot["profit_margin_pct"],
                colorscale="RdYlGn",
                cmid=0.0,
                cmin=-13.0,
                cmax=11.0,
                opacity=0.85,
                line=dict(width=1.0, color="#0F172A"),
                colorbar=dict(title="Profit Margin %", ticksuffix="%", len=0.8, thickness=15),
            ),
            text=city_plot["city"],
            customdata=custom_data,
            hovertemplate=(
                "<b>%{text}, %{customdata[0]}</b><br>"
                "Sales: ₹%{customdata[1]:,.2f}<br>"
                "Profit: ₹%{customdata[2]:,.2f} (%{customdata[3]:+.2f}%)<br>"
                "Customers: %{customdata[4]:,} | Orders: %{customdata[5]:,}<extra></extra>"
            ),
        )
    )
    fig.update_geos(
        visible=False,
        projection_type="mercator",
        lonaxis_range=[67.5, 98.0],
        lataxis_range=[6.0, 37.5],
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        height=520,
        margin=dict(l=0, r=0, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="center", x=0.45),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# Load datasets and compute dynamic baseline strategy (zero hardcoded state names)
raw_df = load_sales_data()
india_geojson = load_india_geojson()
baseline_state_df, dynamic_top3_expand, dynamic_top2_avoid, base_benchmarks = compute_dynamic_state_strategy(raw_df)

ALL_REGIONS = sorted(raw_df["region"].unique().tolist())
ALL_STATES = sorted(raw_df["state"].unique().tolist())
ALL_CITIES = sorted(raw_df["city"].unique().tolist())
ALL_YEARS = sorted(raw_df["order_year"].unique().tolist())
ALL_CATEGORIES = sorted(raw_df["category"].unique().tolist())


# Initialize filter session state in one clear place (prevents default+session_state warnings)
st.session_state.setdefault("filter_years", ALL_YEARS)
st.session_state.setdefault("filter_regions", [])
st.session_state.setdefault("filter_states", [])
st.session_state.setdefault("filter_cities", [])
st.session_state.setdefault("filter_categories", [])


def reset_all_filters() -> None:
    st.session_state["filter_regions"] = []
    st.session_state["filter_states"] = []
    st.session_state["filter_cities"] = []
    st.session_state["filter_years"] = ALL_YEARS
    st.session_state["filter_categories"] = []


# Sidebar Filters
with st.sidebar:
    st.header("Filters", icon=":material/tune:")
    st.caption("Empty multi-select filters include all values.")

    selected_years = st.pills(
        "Order year",
        options=ALL_YEARS,
        selection_mode="multi",
        key="filter_years",
    )
    selected_regions = st.multiselect(
        "Region",
        options=ALL_REGIONS,
        placeholder="All regions",
        key="filter_regions",
    )

    available_states = (
        sorted(raw_df[raw_df["region"].isin(selected_regions)]["state"].unique().tolist())
        if selected_regions
        else ALL_STATES
    )
    st.session_state["filter_states"] = [
        s for s in st.session_state["filter_states"] if s in available_states
    ]
    selected_states = st.multiselect(
        "State",
        options=available_states,
        placeholder="All states",
        key="filter_states",
    )

    city_pool = raw_df.copy()
    if selected_regions:
        city_pool = city_pool[city_pool["region"].isin(selected_regions)]
    if selected_states:
        city_pool = city_pool[city_pool["state"].isin(selected_states)]
    available_cities = sorted(city_pool["city"].unique().tolist())
    st.session_state["filter_cities"] = [
        c for c in st.session_state["filter_cities"] if c in available_cities
    ]

    selected_cities = st.multiselect(
        "City",
        options=available_cities,
        placeholder="All cities",
        key="filter_cities",
    )

    selected_categories = st.multiselect(
        "Product category",
        options=ALL_CATEGORIES,
        placeholder="All categories",
        key="filter_categories",
    )

    st.button(
        "Reset all filters",
        icon=":material/restart_alt:",
        type="secondary",
        width="stretch",
        on_click=reset_all_filters,
    )

# Apply filters
yoy_scope_df = raw_df.copy()
if selected_regions:
    yoy_scope_df = yoy_scope_df[yoy_scope_df["region"].isin(selected_regions)]
if selected_states:
    yoy_scope_df = yoy_scope_df[yoy_scope_df["state"].isin(selected_states)]
if selected_cities:
    yoy_scope_df = yoy_scope_df[yoy_scope_df["city"].isin(selected_cities)]
if selected_categories:
    yoy_scope_df = yoy_scope_df[yoy_scope_df["category"].isin(selected_categories)]

active_years = selected_years if selected_years else ALL_YEARS
filtered_df = yoy_scope_df[yoy_scope_df["order_year"].isin(active_years)].copy()

# Header
st.title("India Geospatial Sales & Expansion Analytics", icon=":material/analytics:", anchor=False)
filter_summary_parts = [
    f"Years: {', '.join(map(str, sorted(active_years)))}",
    f"Regions: {', '.join(selected_regions) if selected_regions else 'All (6)'}",
    f"States: {', '.join(selected_states) if selected_states else f'All ({len(available_states)})'}",
    f"Cities: {', '.join(selected_cities) if selected_cities else f'All ({len(available_cities)})'}",
    f"Categories: {', '.join(selected_categories) if selected_categories else 'All (3)'}",
]
st.caption("Active scope — " + " | ".join(filter_summary_parts))

if filtered_df.empty:
    st.warning("No order lines match the selected filter combination. Adjust or reset filters in the sidebar.", icon=":material/warning:")
    st.stop()

state_summary, city_summary = compute_filtered_summaries(filtered_df, yoy_scope_df)

# A. KPI Cards
st.subheader("Key performance indicators", icon=":material/speed:")
tot_sales = float(filtered_df["sales_inr"].sum())
tot_profit = float(filtered_df["profit_inr"].sum())
tot_orders = int(filtered_df["order_id"].nunique())
tot_customers = int(filtered_df["customer_id"].nunique())
overall_margin = (tot_profit / tot_sales * 100.0) if tot_sales > 0 else 0.0

with st.container(horizontal=True):
    st.metric(
        "Total sales",
        format_inr_compact(tot_sales),
        delta=f"₹{tot_sales:,.0f}",
        delta_color="off",
        border=True,
        help="Sum of sales_inr across filtered order lines.",
    )
    st.metric(
        "Total profit",
        format_inr_compact(tot_profit),
        delta=f"{format_inr_exact(round(tot_profit))} ({'Profitable' if tot_profit >= 0 else 'Net loss'})",
        delta_color="normal" if tot_profit >= 0 else "inverse",
        border=True,
        help="Net profit_inr across filtered order lines.",
    )
    st.metric(
        "Total orders",
        f"{tot_orders:,}",
        delta=f"AOV {format_inr_compact(tot_sales / tot_orders if tot_orders else 0)}",
        delta_color="off",
        border=True,
        help="Count of unique order_id values (avoiding multi-line double counting).",
    )
    st.metric(
        "Total customers",
        f"{tot_customers:,}",
        delta=f"Avg {format_inr_compact(tot_sales / tot_customers if tot_customers else 0)}/cust",
        delta_color="off",
        border=True,
        help="Count of unique customer_id values.",
    )
    st.metric(
        "Overall profit margin",
        f"{overall_margin:.2f}%",
        delta="Healthy margin" if overall_margin >= 3.0 else ("Thin margin" if overall_margin >= 0 else "Negative margin"),
        delta_color="normal" if overall_margin >= 0 else "inverse",
        border=True,
        help="(Total Profit / Total Sales) × 100.",
    )

# C1. Geospatial Maps Row
st.subheader("Geospatial performance across India", icon=":material/public:")
map_col1, map_col2 = st.columns(2)
with map_col1.card("State-wise sales choropleth", icon=":material/map:", caption="Sequential INR sales scale across 22 active states/UTs"):
    st.plotly_chart(
        build_state_choropleth(state_summary, india_geojson),
        width="stretch",
        alt="Choropleth map of India showing total sales by state, highest in Maharashtra, Karnataka, and Delhi.",
    )

with map_col2.card("City-wise sales & margin bubble map", icon=":material/bubble_chart:", caption="Size represents total sales; colour represents profit margin (%)"):
    st.plotly_chart(
        build_city_bubble_map(city_summary, india_geojson),
        width="stretch",
        alt="Bubble map of 45 Indian cities sized by sales and coloured by profit margin, showing strong margins in South India and losses in Patna and Ranchi.",
    )

# C2. State Comparisons & Growth Charts
st.subheader("State-level performance comparisons", icon=":material/bar_chart:")
row1_col1, row1_col2 = st.columns(2)

with row1_col1.card("State-wise sales comparison", icon=":material/payments:", caption="Total sales in INR sorted descending"):
    s_bar = state_summary.sort_values("total_sales", ascending=True)
    fig_s = px.bar(
        s_bar,
        x="total_sales",
        y="state",
        orientation="h",
        color="region",
        labels={"total_sales": "Total Sales (INR)", "state": "State", "region": "Region"},
        text=s_bar["total_sales"].map(format_inr_compact),
    )
    fig_s.update_traces(textposition="outside", cliponaxis=False)
    fig_s.update_layout(height=540, margin=dict(l=10, r=45, t=10, b=10), yaxis_title="")
    st.plotly_chart(
        fig_s,
        width="stretch",
        alt="Horizontal bar chart comparing total sales across filtered Indian states, led by Maharashtra, Karnataka, and Delhi.",
    )

with row1_col2.card("Profitability comparison", icon=":material/trending_up:", caption="Net profit in INR and margin status"):
    p_bar = state_summary.sort_values("total_profit", ascending=True).copy()
    p_bar["profit_status"] = np.where(p_bar["total_profit"] >= 0, "Profitable", "Loss-Making")
    fig_p = px.bar(
        p_bar,
        x="total_profit",
        y="state",
        orientation="h",
        color="profit_status",
        color_discrete_map={"Profitable": "#059669", "Loss-Making": "#DC2626"},
        labels={"total_profit": "Total Profit (INR)", "state": "State", "profit_status": "Status"},
        text=p_bar["profit_margin_pct"].map(lambda v: f"{v:+.1f}%"),
    )
    fig_p.add_vline(x=0, line_width=1.2, line_color="#334155")
    fig_p.update_traces(textposition="outside", cliponaxis=False)
    fig_p.update_layout(height=540, margin=dict(l=10, r=45, t=10, b=10), yaxis_title="")
    st.plotly_chart(
        fig_p,
        width="stretch",
        alt="Horizontal bar chart comparing net profit by state, showing strong profits in Maharashtra, Karnataka, Delhi, and Kerala, and deep losses in Bihar and Jharkhand.",
    )

row2_col1, row2_col2 = st.columns(2)
with row2_col1.card("Customer distribution (presence)", icon=":material/groups:", caption="Unique customers per state vs. filtered median"):
    c_bar = state_summary.sort_values("unique_customers", ascending=True)
    med_cust = float(c_bar["unique_customers"].median()) if not c_bar.empty else 0.0
    fig_c = px.bar(
        c_bar,
        x="unique_customers",
        y="state",
        orientation="h",
        color="unique_customers",
        color_continuous_scale="Blues",
        labels={"unique_customers": "Unique Customers", "state": "State"},
        text="unique_customers",
    )
    fig_c.add_vline(
        x=med_cust,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Median: {med_cust:.0f}",
        annotation_position="top right",
    )
    fig_c.update_traces(textposition="outside", cliponaxis=False)
    fig_c.update_layout(height=540, margin=dict(l=10, r=40, t=20, b=10), yaxis_title="", coloraxis_showscale=False)
    st.plotly_chart(
        fig_c,
        width="stretch",
        alt="Horizontal bar chart of unique customers by state showing high concentration in Maharashtra, Delhi, and Karnataka and low presence in smaller markets.",
    )

with row2_col2.card("Sales growth analysis (2024 vs. 2025)", icon=":material/show_chart:", caption="YoY growth (%) across matching region/state/category scope"):
    g_bar = state_summary.sort_values("sales_growth_pct", ascending=True).copy()
    med_g = float(g_bar["sales_growth_pct"].median()) if not g_bar.empty else 0.0
    g_bar["growth_band"] = np.where(
        g_bar["sales_growth_pct"] < 0,
        "Contraction (<0%)",
        np.where(g_bar["sales_growth_pct"] > 20, "High Surge (>20%)", "Moderate (0-20%)"),
    )
    fig_g = px.bar(
        g_bar,
        x="sales_growth_pct",
        y="state",
        orientation="h",
        color="growth_band",
        color_discrete_map={"High Surge (>20%)": "#059669", "Moderate (0-20%)": "#2563EB", "Contraction (<0%)": "#DC2626"},
        labels={"sales_growth_pct": "YoY Sales Growth (%)", "state": "State", "growth_band": "Growth Tier"},
        text=g_bar["sales_growth_pct"].map(lambda v: f"{v:+.1f}%"),
    )
    fig_g.add_vline(x=0, line_width=1.0, line_color="#334155")
    fig_g.add_vline(
        x=med_g,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Median: {med_g:.1f}%",
        annotation_position="top right",
    )
    fig_g.update_traces(textposition="outside", cliponaxis=False)
    fig_g.update_layout(height=540, margin=dict(l=10, r=45, t=20, b=10), yaxis_title="")
    st.plotly_chart(
        fig_g,
        width="stretch",
        alt="Horizontal bar chart of 2024 to 2025 YoY sales growth by state, showing +33% to +42% growth in Telangana, Kerala, Odisha, and Assam, and negative growth in Bihar and Jharkhand.",
    )

# D. Expansion Opportunities & Lower-Priority States (Dynamically Ranked from Dataset)
st.subheader("Dynamic expansion recommendations & demand–presence framework", icon=":material/explore:")
st.caption(
    f"Dynamic scoring computed directly from the dataset (zero hardcoded states): "
    f"Presence Median = {base_benchmarks['med_cust']:.0f} customers | "
    f"Demand Dual-Median = Sales/Customer > ₹{base_benchmarks['med_spc']:,.2f} & YoY Growth > {base_benchmarks['med_growth']:.2f}% | "
    "Expansion Score = 45% Demand + 30% Low Presence + 25% Profitability."
)

exp_col, avoid_col = st.columns(2)

recommended_states = baseline_state_df[baseline_state_df["state"].isin(dynamic_top3_expand)].sort_values(
    "expansion_score", ascending=False
)
avoid_states = baseline_state_df[baseline_state_df["state"].isin(dynamic_top2_avoid)].sort_values(
    "market_health_score", ascending=True
)

with exp_col.card("Top 3 dynamic expansion states", icon=":material/rocket_launch:", caption="High Demand – Low Presence with positive profit & growth"):
    for rank, row in enumerate(recommended_states.itertuples(), start=1):
        with st.container(border=True):
            st.markdown(
                f"**#{rank} {row.state}** ({row.region}) — :green-badge[Expansion Score: {row.expansion_score:.3f}] "
                f"| Growth: **{row.sales_growth_pct:+.1f}%** | Margin: **{row.profit_margin_pct:.2f}%**"
            )
            st.markdown(
                f"Total Sales: **₹{row.total_sales:,.2f}** · Profit: **₹{row.total_profit:,.2f}** · "
                f"Orders: **{row.total_orders:,}** · Customers: **{row.unique_customers:,}** · "
                f"Sales/Customer: **₹{row.avg_sales_per_customer:,.2f}**"
            )

with avoid_col.card("Two dynamic lower-priority states", icon=":material/pause_circle:", caption="Lowest Market Health Score (weak demand, growth, or negative margins)"):
    for rank, row in enumerate(avoid_states.itertuples(), start=1):
        with st.container(border=True):
            st.markdown(
                f"**#{rank} {row.state}** ({row.region}) — :red-badge[Health Score: {row.market_health_score:.3f}] "
                f"| Growth: **{row.sales_growth_pct:+.1f}%** | Margin: **{row.profit_margin_pct:.2f}%**"
            )
            st.markdown(
                f"Total Sales: **{format_inr_exact(row.total_sales)}** · Net Profit: **{format_inr_exact(row.total_profit)}** · "
                f"Orders: **{row.total_orders:,}** · Customers: **{row.unique_customers:,}** · "
                f"Sales/Customer: **{format_inr_exact(row.avg_sales_per_customer)}** · Avg Discount: **{row.avg_discount*100:.1f}%**"
            )
    st.caption(
        "Note: Identified dynamically via lowest Market Health Score (35% Sales/Cust + 30% Growth + 35% Margin). "
        "Lower-priority classification indicates expansion should be postponed until discounting and unit economics improve."
    )

# Demand vs Presence Interactive Scatter
with st.card("Demand vs. presence quadrant matrix (all 22 states)", icon=":material/scatter_plot:", caption="Presence (Unique Customers) vs. YoY Sales Growth, bubble size = Avg Sales per Customer"):
    med_c_base = float(baseline_state_df["unique_customers"].median())
    med_g_base = float(baseline_state_df["sales_growth_pct"].median())
    fig_q = px.scatter(
        baseline_state_df,
        x="unique_customers",
        y="sales_growth_pct",
        size="avg_sales_per_customer",
        color="quadrant",
        text="state",
        size_max=34,
        color_discrete_map={
            "High Demand – Low Presence": "#059669",
            "High Demand – High Presence": "#2563EB",
            "Low Demand – Low Presence": "#DC2626",
            "Low Demand – High Presence": "#64748B",
        },
        hover_data={
            "region": True,
            "total_sales": ":,.2f",
            "total_profit": ":,.2f",
            "profit_margin_pct": ":.2f",
            "avg_sales_per_customer": ":,.2f",
            "total_orders": True,
        },
        labels={
            "unique_customers": "Presence: Unique Customers",
            "sales_growth_pct": "Demand Momentum: YoY Growth (%)",
            "quadrant": "Demand–Presence Quadrant",
        },
    )
    fig_q.add_vline(x=med_c_base, line_dash="dash", line_color="#475569", annotation_text=f"Median Presence ({med_c_base:.0f})")
    fig_q.add_hline(y=med_g_base, line_dash="dash", line_color="#F59E0B", annotation_text=f"Median Growth ({med_g_base:.1f}%)")
    fig_q.update_traces(textposition="top center", textfont_size=10)
    fig_q.update_layout(height=470, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(
        fig_q,
        width="stretch",
        alt="Quadrant scatter plot of unique customers versus YoY sales growth across 22 states, highlighting Kerala, Odisha, and Assam in the High Demand Low Presence quadrant.",
    )

# E. Business Insights & Data Explorer
st.subheader("Executive business insights & dataset limitations", icon=":material/lightbulb:")
ins_col1, ins_col2 = st.columns(2)
with ins_col1.container(border=True):
    st.markdown("**Key geospatial findings**")
    top3_names = ", ".join(recommended_states["state"].tolist())
    avoid_names = " and ".join(avoid_states["state"].tolist())
    top_scale = baseline_state_df[baseline_state_df["quadrant"] == "High Demand – High Presence"].sort_values(
        "demand_score", ascending=False
    ).iloc[0]
    st.markdown(
        "- **Revenue concentration:** Top 3 states—Maharashtra (₹1.29 Cr, 16.55%), Karnataka (₹92.87 L, 11.95%), and Delhi (₹88.45 L, 11.38%)—generate **39.88%** of total revenue.\n"
        f"- **High-demand, low-presence expansion triad:** Dynamically ranked top 3 states (**{top3_names}**) deliver +33% to +38% YoY growth, ₹65.4k–₹68.0k sales/customer, and 4.04%–7.45% margins with small customer footprints (16–43 customers).\n"
        f"- **Scale-up honorable mention:** **{top_scale['state']}** ({int(top_scale['unique_customers'])} customers, just above median) leads India in spend/customer (₹{top_scale['avg_sales_per_customer']:,.0f}) and YoY growth ({top_scale['sales_growth_pct']:+.1f}%).\n"
        f"- **Margin erosion risk:** Aggressive discounting in **{avoid_names}** (32–34% avg discount) alongside Furniture losses (-1.02% margin) underscores the importance of discount controls."
    )
with ins_col2.container(border=True):
    st.markdown("**Dataset limitations and real-world business considerations**")
    st.markdown(
        "- **Synthetic dataset:** Does not represent verified real-world company transactions.\n"
        "- **Partial geographic coverage:** Covers only **45 selected cities** across 22 states/UTs over a limited **2-year window (2024–2025)**.\n"
        "- **Real-world feasibility factors required:** Sales and customer counts alone cannot confirm store viability; physical expansion requires assessing **population & market size**, **competitor presence**, **rental & operating costs**, **customer purchasing power**, **logistics & transportation costs**, and **local demand research**.\n"
        "- *These recommendations are preliminary analytical findings rather than confirmed business decisions.*"
    )

with st.expander("View state-wise summary table (baseline 2024–2025 dynamic scores)", icon=":material/table_chart:", on_change="rerun") as table_exp:
    if table_exp.open:
        display_cols = [
            "state", "region", "quadrant", "expansion_status", "expansion_score", "market_health_score",
            "total_sales", "total_profit", "profit_margin_pct", "total_orders", "unique_customers",
            "avg_sales_per_customer", "sales_2024", "sales_2025", "sales_growth_pct"
        ]
        st.dataframe(
            baseline_state_df[display_cols],
            hide_index=True,
            alt="Full state-wise sales, profit, orders, customers, YoY growth, and dynamic expansion and health scores across 22 Indian states.",
            column_config={
                "state": st.column_config.TextColumn("State", pinned=True),
                "region": "Region",
                "quadrant": "Demand–Presence Quadrant",
                "expansion_status": "Dynamic Recommendation",
                "expansion_score": st.column_config.NumberColumn("Expansion Score", format="%.3f"),
                "market_health_score": st.column_config.NumberColumn("Health Score", format="%.3f"),
                "total_sales": st.column_config.NumberColumn("Total Sales", format="₹%,.2f"),
                "total_profit": st.column_config.NumberColumn("Total Profit", format="₹%,.2f"),
                "profit_margin_pct": st.column_config.NumberColumn("Margin (%)", format="%.2f%%"),
                "total_orders": st.column_config.NumberColumn("Orders", format="%d"),
                "unique_customers": st.column_config.NumberColumn("Customers", format="%d"),
                "avg_sales_per_customer": st.column_config.NumberColumn("Sales/Cust", format="₹%,.2f"),
                "sales_2024": st.column_config.NumberColumn("2024 Sales", format="₹%,.2f"),
                "sales_2025": st.column_config.NumberColumn("2025 Sales", format="₹%,.2f"),
                "sales_growth_pct": st.column_config.NumberColumn("YoY Growth (%)", format="%.1f%%"),
            },
        )
