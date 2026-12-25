"""
NASSAU CANDY DISTRIBUTOR
Factory-to-Customer Shipping Route Efficiency Analytics

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

The application reads the CSV directly from the public GitHub raw URL.
No visitor CSV upload is required.
"""

from __future__ import annotations

import io
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION AND THEME
# ============================================================

st.set_page_config(
    page_title="Nassau Candy | Logistics Intelligence",
    page_icon="🍫",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.15rem;
        font-weight: 800;
        margin-bottom: 0.1rem;
    }
    .sub-title {
        color: #777777;
        font-size: 1rem;
        margin-bottom: 1.2rem;
    }
    .section-note {
        color: #777777;
        font-size: 0.88rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.22);
        padding: 12px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

CSV_URL = (
    "https://raw.githubusercontent.com/"
    "sayeednawaz/nassau-candy-data-analyst-project/"
    "main/Nassau%20Candy%20Distributor.csv"
)

FACTORY_MAPPING = {
    "Lot's O' Nuts": [
        "Wonka Bar - Nutty Crunch Surprise",
        "Wonka Bar - Fudge Mallows",
        "Wonka Bar -Scrumdiddlyumptious",
    ],
    "Wicked Choccy's": [
        "Wonka Bar - Milk Chocolate",
        "Wonka Bar - Triple Dazzle Caramel",
    ],
    "Sugar Shack": [
        "Laffy Taffy",
        "SweeTARTS",
        "Nerds",
        "Fun Dip",
        "Fizzy Lifting Drinks",
    ],
    "Secret Factory": [
        "Everlasting Gobstopper",
        "Lickable Wallpaper",
        "Wonka Gum",
    ],
    "The Other Factory": [
        "Hair Toffee",
        "Kazookles",
    ],
}

PRODUCT_TO_FACTORY = {
    product.strip().casefold(): factory
    for factory, products in FACTORY_MAPPING.items()
    for product in products
}

REQUIRED_COLUMNS = [
    "Order ID",
    "Order Date",
    "Ship Date",
    "Ship Mode",
    "State/Province",
    "Region",
    "Product Name",
]


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def money_format(value: float) -> str:
    """Format a numeric value as a US dollar amount."""
    if pd.isna(value):
        return "$0"
    return f"${value:,.0f}"


def safe_numeric(series: pd.Series) -> pd.Series:
    """Convert a series to numeric values without raising errors."""
    return pd.to_numeric(series, errors="coerce")


def parse_dates(series: pd.Series) -> pd.Series:
    """
    Parse dates using month-first interpretation first, then retry
    values that could not be parsed using day-first interpretation.

    Ambiguous dates such as 03/04/2024 require confirmation against
    the source dataset's date convention.
    """
    first_pass = pd.to_datetime(
        series,
        errors="coerce",
        format="mixed",
        dayfirst=False,
    )

    missing_mask = first_pass.isna() & series.notna()
    if missing_mask.any():
        second_pass = pd.to_datetime(
            series[missing_mask],
            errors="coerce",
            format="mixed",
            dayfirst=True,
        )
        first_pass.loc[missing_mask] = second_pass

    return first_pass


def add_factory_mapping(data: pd.DataFrame) -> pd.DataFrame:
    """Map product names to the supplied factory list."""
    product_values = (
        data["Product Name"].astype("string").str.strip().str.casefold()
    )
    data["Factory"] = product_values.map(PRODUCT_TO_FACTORY)
    data["Factory"] = data["Factory"].fillna("Unmapped")
    return data


def add_derived_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Create lead time, validation flags, and route fields."""
    data = data.copy()

    data["Order Date Parsed"] = parse_dates(data["Order Date"])
    data["Ship Date Parsed"] = parse_dates(data["Ship Date"])

    data["Lead Time"] = (
        data["Ship Date Parsed"] - data["Order Date Parsed"]
    ).dt.days

    data["Date Valid"] = (
        data["Order Date Parsed"].notna()
        & data["Ship Date Parsed"].notna()
    )

    data["Negative Lead Time"] = (
        data["Date Valid"] & data["Lead Time"].lt(0)
    )

    data["Valid Lead Time"] = (
        data["Date Valid"]
        & data["Lead Time"].ge(0)
    )

    data["Factory"] = data["Factory"].astype("string").fillna("Unmapped")

    data["Route"] = (
        data["Factory"].astype(str)
        + " → "
        + data["State/Province"].astype(str)
    )

    if "Sales" in data.columns:
        data["Sales Numeric"] = safe_numeric(data["Sales"])
    else:
        data["Sales Numeric"] = np.nan

    if "Gross Profit" in data.columns:
        data["Gross Profit Numeric"] = safe_numeric(data["Gross Profit"])
    else:
        data["Gross Profit Numeric"] = np.nan

    if "Units" in data.columns:
        data["Units Numeric"] = safe_numeric(data["Units"])
    else:
        data["Units Numeric"] = np.nan

    return data


@st.cache_data(ttl=3600, show_spinner="Loading Nassau Candy dataset from GitHub...")
def load_data() -> pd.DataFrame:
    """Download and prepare the source CSV."""
    data = pd.read_csv(CSV_URL)
    data.columns = data.columns.astype(str).str.strip()

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            "The source CSV is missing required columns: "
            + ", ".join(missing)
        )

    data = add_factory_mapping(data)
    data = add_derived_columns(data)

    return data


def make_bar(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    color: Optional[str] = None,
    orientation: str = "v",
):
    """Build a reusable Plotly bar chart."""
    fig = px.bar(
        data,
        x=x,
        y=y,
        color=color,
        title=title,
        orientation=orientation,
        text_auto=".2s",
    )
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=15, r=15, t=55, b=15),
        xaxis_title=None,
        yaxis_title=None,
        legend_title=None,
    )
    return fig


def show_empty_message(message: str = "No records match the current filters.") -> None:
    st.info(message)


def download_csv_button(data: pd.DataFrame, filename: str, label: str) -> None:
    csv_bytes = data.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        use_container_width=False,
    )


# ============================================================
# 4. LOAD DATA
# ============================================================

try:
    raw_df = load_data()
except Exception as exc:
    st.error("The dataset could not be loaded.")
    st.exception(exc)
    st.markdown(
        """
        **Please check:**
        - The GitHub repository is public.
        - The CSV filename and folder path have not changed.
        - The CSV contains the required columns.
        - The GitHub raw file link is accessible.
        """
    )
    st.stop()


# ============================================================
# 5. HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🍫 NASSAU CANDY DISTRIBUTOR</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Factory-to-Customer Shipping Route Efficiency '
    'and Logistics Intelligence Dashboard</div>',
    unsafe_allow_html=True,
)

header_left, header_right = st.columns([3, 1])
with header_left:
    st.caption(
        "Explore shipment volume, delivery lead time, regional performance, "
        "shipping modes, factory operations, and data quality."
    )
with header_right:
    st.caption("Data source: Public GitHub CSV")

st.divider()


# ============================================================
# 6. SIDEBAR FILTERS
# ============================================================

st.sidebar.title("🎛️ Dashboard Controls")
st.sidebar.caption("Filters apply across dashboard pages.")

regions = sorted(raw_df["Region"].dropna().astype(str).unique())
modes = sorted(raw_df["Ship Mode"].dropna().astype(str).unique())
factories = sorted(raw_df["Factory"].dropna().astype(str).unique())
states = sorted(raw_df["State/Province"].dropna().astype(str).unique())
products = sorted(raw_df["Product Name"].dropna().astype(str).unique())

selected_regions = st.sidebar.multiselect(
    "Region",
    regions,
    default=regions,
)

selected_modes = st.sidebar.multiselect(
    "Ship Mode",
    modes,
    default=modes,
)

selected_factories = st.sidebar.multiselect(
    "Factory",
    factories,
    default=factories,
)

selected_states = st.sidebar.multiselect(
    "State / Province",
    states,
)

selected_products = st.sidebar.multiselect(
    "Product",
    products,
)

date_values = pd.concat(
    [raw_df["Order Date Parsed"], raw_df["Ship Date Parsed"]]
).dropna()

if not date_values.empty:
    min_date = date_values.min().date()
    max_date = date_values.max().date()

    selected_date_range = st.sidebar.date_input(
        "Order Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
else:
    selected_date_range = None

valid_lead_values = raw_df.loc[
    raw_df["Valid Lead Time"], "Lead Time"
].dropna()

if not valid_lead_values.empty:
    max_lead_limit = int(max(0, valid_lead_values.max()))
else:
    max_lead_limit = 0

lead_limit = st.sidebar.slider(
    "Maximum Lead Time (days)",
    min_value=0,
    max_value=max(0, max_lead_limit),
    value=max(0, max_lead_limit),
)

include_invalid = st.sidebar.checkbox(
    "Include invalid date records in record-level views",
    value=True,
)

if st.sidebar.button("Clear cached data and reload"):
    st.cache_data.clear()
    st.rerun()


# ============================================================
# 7. APPLY FILTERS
# ============================================================

filtered = raw_df[
    raw_df["Region"].astype(str).isin(selected_regions)
    & raw_df["Ship Mode"].astype(str).isin(selected_modes)
    & raw_df["Factory"].astype(str).isin(selected_factories)
].copy()

if selected_states:
    filtered = filtered[
        filtered["State/Province"].astype(str).isin(selected_states)
    ]

if selected_products:
    filtered = filtered[
        filtered["Product Name"].astype(str).isin(selected_products)
    ]

if selected_date_range and len(selected_date_range) == 2:
    start_date, end_date = selected_date_range
    filtered = filtered[
        filtered["Order Date Parsed"].dt.date.between(start_date, end_date)
    ]

valid_df = filtered[
    filtered["Valid Lead Time"]
    & filtered["Lead Time"].between(0, lead_limit)
].copy()

if not include_invalid:
    filtered = filtered[filtered["Valid Lead Time"]].copy()


# ============================================================
# 8. GLOBAL KPI STRIP
# ============================================================

shipment_count = filtered["Order ID"].nunique()
record_count = len(filtered)
valid_count = int(filtered["Valid Lead Time"].sum())
invalid_count = int((~filtered["Date Valid"]).sum())
negative_count = int(filtered["Negative Lead Time"].sum())

avg_lead = (
    valid_df["Lead Time"].mean()
    if not valid_df.empty
    else 0
)

median_lead = (
    valid_df["Lead Time"].median()
    if not valid_df.empty
    else 0
)

sales_total = filtered["Sales Numeric"].sum(min_count=1)
profit_total = filtered["Gross Profit Numeric"].sum(min_count=1)

sales_total = 0 if pd.isna(sales_total) else sales_total
profit_total = 0 if pd.isna(profit_total) else profit_total

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Unique Orders", f"{shipment_count:,}")
k2.metric("Average Lead Time", f"{avg_lead:.1f} days")
k3.metric("Median Lead Time", f"{median_lead:.1f} days")
k4.metric("Total Sales", money_format(sales_total))
k5.metric("Gross Profit", money_format(profit_total))

st.caption(
    f"Filtered records: {record_count:,} | Valid lead-time records: "
    f"{valid_count:,} | Invalid date records: {invalid_count:,} | "
    f"Negative lead-time records: {negative_count:,}"
)

st.divider()


# ============================================================
# 9. DASHBOARD NAVIGATION
# ============================================================

page = st.selectbox(
    "Choose an analysis page",
    [
        "1. Executive Shipping Overview",
        "2. Route Efficiency Analysis",
        "3. Geographic Performance",
        "4. Shipping Mode Comparison",
        "5. Factory & Product Performance",
        "6. Data Quality & Validation",
        "7. Detailed Shipment Explorer",
        "8. Business Insights & Recommendations",
    ],
)


# ============================================================
# PAGE 1: EXECUTIVE SHIPPING OVERVIEW
# ============================================================

if page == "1. Executive Shipping Overview":
    st.header("Executive Shipping Overview")
    st.write(
        "A high-level view of shipment volume, delivery lead time, "
        "regional contribution, and sales performance."
    )

    if filtered.empty:
        show_empty_message()
    else:
        left, right = st.columns(2)

        with left:
            region_summary = (
                filtered.groupby("Region", dropna=False)["Order ID"]
                .nunique()
                .reset_index(name="Unique Orders")
            )
            fig = px.pie(
                region_summary,
                names="Region",
                values="Unique Orders",
                hole=0.48,
                title="Shipment Share by Region",
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        with right:
            if not valid_df.empty:
                lead_distribution = (
                    valid_df["Lead Time"]
                    .value_counts()
                    .sort_index()
                    .reset_index()
                )
                lead_distribution.columns = ["Lead Time", "Record Count"]
                fig = px.histogram(
                    valid_df,
                    x="Lead Time",
                    nbins=30,
                    title="Distribution of Shipping Lead Time",
                )
                fig.update_layout(template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)
            else:
                show_empty_message("No valid lead-time records are available.")

        st.subheader("Monthly Shipment Trend")
        monthly = filtered.dropna(subset=["Order Date Parsed"]).copy()
        if not monthly.empty:
            monthly["Order Month"] = (
                monthly["Order Date Parsed"].dt.to_period("M").astype(str)
            )
            monthly_summary = (
                monthly.groupby("Order Month")["Order ID"]
                .nunique()
                .reset_index(name="Unique Orders")
            )
            fig = px.line(
                monthly_summary,
                x="Order Month",
                y="Unique Orders",
                markers=True,
                title="Unique Orders by Order Month",
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Key Regional Summary")
        region_table = (
            valid_df.groupby("Region", dropna=False)
            .agg(
                Unique_Orders=("Order ID", "nunique"),
                Average_Lead_Time=("Lead Time", "mean"),
                Median_Lead_Time=("Lead Time", "median"),
            )
            .reset_index()
        )
        st.dataframe(region_table, use_container_width=True)


# ============================================================
# PAGE 2: ROUTE EFFICIENCY ANALYSIS
# ============================================================

elif page == "2. Route Efficiency Analysis":
    st.header("Route Efficiency Analysis")
    st.write(
        "Compare factory-to-state route performance using shipment volume "
        "and valid shipping lead-time records."
    )

    if valid_df.empty:
        show_empty_message("No valid lead-time data for the selected filters.")
    else:
        route_summary = (
            valid_df.groupby("Route")
            .agg(
                Unique_Orders=("Order ID", "nunique"),
                Average_Lead_Time=("Lead Time", "mean"),
                Median_Lead_Time=("Lead Time", "median"),
                Minimum_Lead_Time=("Lead Time", "min"),
                Maximum_Lead_Time=("Lead Time", "max"),
                Lead_Time_Std=("Lead Time", "std"),
            )
            .reset_index()
        )

        route_summary["Lead_Time_Std"] = route_summary["Lead_Time_Std"].fillna(0)

        fastest = route_summary.sort_values(
            ["Average_Lead_Time", "Unique_Orders"],
            ascending=[True, False],
        ).head(10)

        slowest = route_summary.sort_values(
            ["Average_Lead_Time", "Unique_Orders"],
            ascending=[False, False],
        ).head(10)

        left, right = st.columns(2)
        with left:
            st.subheader("10 Fastest Routes")
            st.dataframe(fastest, use_container_width=True)
        with right:
            st.subheader("10 Slowest Routes")
            st.dataframe(slowest, use_container_width=True)

        fig = px.bar(
            route_summary.sort_values("Average_Lead_Time", ascending=True),
            x="Average_Lead_Time",
            y="Route",
            orientation="h",
            color="Average_Lead_Time",
            title="Average Lead Time by Factory-to-State Route",
        )
        fig.update_layout(
            template="plotly_white",
            height=max(450, 24 * len(route_summary)),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Route Volume vs Average Lead Time")
        fig = px.scatter(
            route_summary,
            x="Unique_Orders",
            y="Average_Lead_Time",
            size="Unique_Orders",
            hover_name="Route",
            title="Route Shipment Volume and Average Lead Time",
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        download_csv_button(
            route_summary,
            "Nassau_Candy_Route_Performance.csv",
            "Download Route Performance CSV",
        )


# ============================================================
# PAGE 3: GEOGRAPHIC PERFORMANCE
# ============================================================

elif page == "3. Geographic Performance":
    st.header("Geographic Performance")
    st.write(
        "Compare shipment activity and valid lead-time performance by "
        "customer state and business region."
    )

    if filtered.empty:
        show_empty_message()
    else:
        state_volume = (
            filtered.groupby("State/Province", dropna=False)["Order ID"]
            .nunique()
            .reset_index(name="Unique Orders")
            .sort_values("Unique Orders", ascending=False)
        )

        left, right = st.columns(2)
        with left:
            fig = px.bar(
                state_volume.head(15).sort_values("Unique Orders"),
                x="Unique Orders",
                y="State/Province",
                orientation="h",
                title="Top 15 States by Shipment Volume",
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        with right:
            if not valid_df.empty:
                state_lead = (
                    valid_df.groupby("State/Province", dropna=False)
                    .agg(
                        Average_Lead_Time=("Lead Time", "mean"),
                        Valid_Orders=("Order ID", "nunique"),
                    )
                    .reset_index()
                    .sort_values("Average_Lead_Time", ascending=False)
                )
                fig = px.bar(
                    state_lead.head(15).sort_values("Average_Lead_Time"),
                    x="Average_Lead_Time",
                    y="State/Province",
                    orientation="h",
                    title="15 States with Highest Average Lead Time",
                )
                fig.update_layout(template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Region Performance")
        if not valid_df.empty:
            region_lead = (
                valid_df.groupby("Region", dropna=False)
                .agg(
                    Unique_Orders=("Order ID", "nunique"),
                    Average_Lead_Time=("Lead Time", "mean"),
                    Median_Lead_Time=("Lead Time", "median"),
                )
                .reset_index()
            )
            st.dataframe(region_lead, use_container_width=True)

        st.subheader("State-Level Detail")
        st.dataframe(state_volume, use_container_width=True)

        st.info(
            "This page uses the state and region fields in the source data. "
            "A precise route map needs customer latitude/longitude coordinates; "
            "those coordinates are not assumed or fabricated here."
        )


# ============================================================
# PAGE 4: SHIPPING MODE COMPARISON
# ============================================================

elif page == "4. Shipping Mode Comparison":
    st.header("Shipping Mode Comparison")
    st.write(
        "Review shipment distribution and valid delivery lead-time "
        "performance across shipping methods."
    )

    if filtered.empty:
        show_empty_message()
    else:
        mode_volume = (
            filtered.groupby("Ship Mode", dropna=False)["Order ID"]
            .nunique()
            .reset_index(name="Unique Orders")
        )

        left, right = st.columns(2)
        with left:
            fig = px.pie(
                mode_volume,
                names="Ship Mode",
                values="Unique Orders",
                hole=0.45,
                title="Shipment Share by Ship Mode",
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        with right:
            if not valid_df.empty:
                mode_lead = (
                    valid_df.groupby("Ship Mode", dropna=False)
                    .agg(
                        Unique_Orders=("Order ID", "nunique"),
                        Average_Lead_Time=("Lead Time", "mean"),
                        Median_Lead_Time=("Lead Time", "median"),
                        Minimum_Lead_Time=("Lead Time", "min"),
                        Maximum_Lead_Time=("Lead Time", "max"),
                    )
                    .reset_index()
                )
                fig = px.bar(
                    mode_lead,
                    x="Ship Mode",
                    y="Average_Lead_Time",
                    color="Ship Mode",
                    title="Average Lead Time by Ship Mode",
                )
                fig.update_layout(template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)
            else:
                show_empty_message("No valid lead-time records.")

        if not valid_df.empty:
            st.subheader("Lead-Time Distribution by Ship Mode")
            fig = px.box(
                valid_df,
                x="Ship Mode",
                y="Lead Time",
                color="Ship Mode",
                points="outliers",
                title="Shipping Lead-Time Spread",
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Ship Mode KPI Table")
            st.dataframe(mode_lead, use_container_width=True)


# ============================================================
# PAGE 5: FACTORY AND PRODUCT PERFORMANCE
# ============================================================

elif page == "5. Factory & Product Performance":
    st.header("Factory & Product Performance")
    st.write(
        "Explore factory contribution, product shipment volume, and "
        "lead-time performance based on the supplied product-to-factory mapping."
    )

    if filtered.empty:
        show_empty_message()
    else:
        factory_volume = (
            filtered.groupby("Factory", dropna=False)["Order ID"]
            .nunique()
            .reset_index(name="Unique Orders")
            .sort_values("Unique Orders", ascending=False)
        )

        left, right = st.columns(2)
        with left:
            fig = px.bar(
                factory_volume,
                x="Factory",
                y="Unique Orders",
                color="Factory",
                title="Shipment Volume by Factory",
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        with right:
            if not valid_df.empty:
                factory_lead = (
                    valid_df.groupby("Factory", dropna=False)
                    .agg(
                        Unique_Orders=("Order ID", "nunique"),
                        Average_Lead_Time=("Lead Time", "mean"),
                        Median_Lead_Time=("Lead Time", "median"),
                    )
                    .reset_index()
                )
                fig = px.bar(
                    factory_lead,
                    x="Factory",
                    y="Average_Lead_Time",
                    color="Factory",
                    title="Average Lead Time by Factory",
                )
                fig.update_layout(template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Product Performance")
        product_performance = (
            filtered.groupby("Product Name", dropna=False)
            .agg(
                Unique_Orders=("Order ID", "nunique"),
                Total_Units=("Units Numeric", "sum"),
                Total_Sales=("Sales Numeric", "sum"),
                Total_Gross_Profit=("Gross Profit Numeric", "sum"),
            )
            .reset_index()
            .sort_values("Unique_Orders", ascending=False)
        )
        st.dataframe(product_performance, use_container_width=True)

        st.subheader("Factory Mapping Reference")
        mapping_rows = [
            {"Factory": factory, "Mapped Products": ", ".join(items)}
            for factory, items in FACTORY_MAPPING.items()
        ]
        st.dataframe(pd.DataFrame(mapping_rows), use_container_width=True)

        download_csv_button(
            product_performance,
            "Nassau_Candy_Product_Performance.csv",
            "Download Product Performance CSV",
        )


# ============================================================
# PAGE 6: DATA QUALITY AND VALIDATION
# ============================================================

elif page == "6. Data Quality & Validation":
    st.header("Data Quality & Validation")
    st.write(
        "Inspect missing dates, negative lead times, unmapped products, "
        "and records excluded from valid lead-time calculations."
    )

    invalid_dates = filtered[~filtered["Date Valid"]].copy()
    negative_dates = filtered[filtered["Negative Lead Time"]].copy()
    valid_dates = filtered[filtered["Valid Lead Time"]].copy()
    unmapped_products = filtered[filtered["Factory"] == "Unmapped"].copy()

    missing_order_dates = int(filtered["Order Date Parsed"].isna().sum())
    missing_ship_dates = int(filtered["Ship Date Parsed"].isna().sum())

    a, b, c, d = st.columns(4)
    a.metric("Total Records", f"{len(filtered):,}")
    b.metric("Valid Lead Time", f"{len(valid_dates):,}")
    c.metric("Invalid / Missing Dates", f"{len(invalid_dates):,}")
    d.metric("Negative Lead Time", f"{len(negative_dates):,}")

    e, f, g = st.columns(3)
    e.metric("Missing Order Dates", f"{missing_order_dates:,}")
    f.metric("Missing Ship Dates", f"{missing_ship_dates:,}")
    g.metric("Unmapped Product Rows", f"{len(unmapped_products):,}")

    st.subheader("Date Validation Summary")
    quality_summary = pd.DataFrame(
        {
            "Validation Check": [
                "Total filtered rows",
                "Rows with valid order and ship dates",
                "Rows with missing / invalid dates",
                "Rows with negative lead time",
                "Rows with non-negative lead time",
                "Rows with unmapped factory",
            ],
            "Records": [
                len(filtered),
                len(valid_dates),
                len(invalid_dates),
                len(negative_dates),
                len(valid_dates),
                len(unmapped_products),
            ],
        }
    )
    st.dataframe(quality_summary, use_container_width=True)

    with st.expander("View records with missing or invalid dates"):
        st.dataframe(invalid_dates, use_container_width=True)

    with st.expander("View records with negative lead time"):
        st.dataframe(negative_dates, use_container_width=True)

    with st.expander("View products without a factory mapping"):
        st.dataframe(
            unmapped_products[["Product Name"]].drop_duplicates(),
            use_container_width=True,
        )

    st.warning(
        "Date interpretation matters. Dates such as 03/04/2024 can mean "
        "March 4 or 3 April. Confirm the original dataset's date convention "
        "before treating lead-time results as final business findings."
    )

    download_csv_button(
        filtered,
        "Nassau_Candy_Data_Validation_Records.csv",
        "Download Validation Records",
    )


# ============================================================
# PAGE 7: DETAILED SHIPMENT EXPLORER
# ============================================================

elif page == "7. Detailed Shipment Explorer":
    st.header("Detailed Shipment Explorer")
    st.write(
        "Search and inspect individual order records using the selected "
        "dashboard filters."
    )

    search_text = st.text_input(
        "Search Order ID, Customer ID, Product, or State",
        placeholder="Enter a search term...",
    )

    search_df = filtered.copy()
    searchable_columns = [
        column
        for column in [
            "Order ID",
            "Customer ID",
            "Product Name",
            "State/Province",
            "City",
        ]
        if column in search_df.columns
    ]

    if search_text.strip():
        search_mask = pd.Series(False, index=search_df.index)
        for column in searchable_columns:
            search_mask |= (
                search_df[column]
                .astype("string")
                .str.contains(search_text, case=False, na=False, regex=False)
            )
        search_df = search_df[search_mask]

    st.metric("Matching Records", f"{len(search_df):,}")

    display_columns = [
        column
        for column in [
            "Order ID",
            "Order Date",
            "Ship Date",
            "Ship Mode",
            "Factory",
            "Product Name",
            "State/Province",
            "Region",
            "Lead Time",
            "Sales",
            "Gross Profit",
        ]
        if column in search_df.columns
    ]

    st.dataframe(
        search_df[display_columns],
        use_container_width=True,
        height=520,
    )

    download_csv_button(
        search_df,
        "Nassau_Candy_Shipment_Explorer.csv",
        "Download Matching Records",
    )

    if "Order ID" in search_df.columns and not search_df.empty:
        st.subheader("Order Detail")
        order_options = sorted(
            search_df["Order ID"].dropna().astype(str).unique().tolist()
        )
        selected_order = st.selectbox("Select an Order ID", order_options)

        order_detail = search_df[
            search_df["Order ID"].astype(str) == selected_order
        ]
        st.dataframe(order_detail, use_container_width=True)


# ============================================================
# PAGE 8: BUSINESS INSIGHTS AND RECOMMENDATIONS
# ============================================================

elif page == "8. Business Insights & Recommendations":
    st.header("Business Insights & Recommendations")
    st.write(
        "This section summarizes patterns calculated from the current "
        "filtered records. It does not assume a delivery target or invent "
        "a delay threshold."
    )

    if filtered.empty:
        show_empty_message()
    else:
        st.subheader("Observed Dataset Profile")

        profile_items = [
            ("Filtered records", f"{len(filtered):,}"),
            ("Unique orders", f"{filtered['Order ID'].nunique():,}"),
            ("Distinct states / provinces", f"{filtered['State/Province'].nunique():,}"),
            ("Distinct regions", f"{filtered['Region'].nunique():,}"),
            ("Distinct ship modes", f"{filtered['Ship Mode'].nunique():,}"),
            ("Distinct products", f"{filtered['Product Name'].nunique():,}"),
        ]
        profile_df = pd.DataFrame(
            profile_items,
            columns=["Metric", "Observed Value"],
        )
        st.dataframe(profile_df, use_container_width=True)

        if not valid_df.empty:
            state_summary = (
                valid_df.groupby("State/Province")
                .agg(
                    Orders=("Order ID", "nunique"),
                    Avg_Lead_Time=("Lead Time", "mean"),
                )
                .reset_index()
            )
            mode_summary = (
                valid_df.groupby("Ship Mode")
                .agg(
                    Orders=("Order ID", "nunique"),
                    Avg_Lead_Time=("Lead Time", "mean"),
                )
                .reset_index()
            )
            route_summary = (
                valid_df.groupby("Route")
                .agg(
                    Orders=("Order ID", "nunique"),
                    Avg_Lead_Time=("Lead Time", "mean"),
                )
                .reset_index()
            )

            st.subheader("Data-Driven Observations")

            if not state_summary.empty:
                highest_state = state_summary.sort_values(
                    "Avg_Lead_Time", ascending=False
                ).iloc[0]
                lowest_state = state_summary.sort_values(
                    "Avg_Lead_Time", ascending=True
                ).iloc[0]
                st.write(
                    f"- Highest average lead time among states in this filter: "
                    f"**{highest_state['State/Province']}** "
                    f"({highest_state['Avg_Lead_Time']:.1f} days)."
                )
                st.write(
                    f"- Lowest average lead time among states in this filter: "
                    f"**{lowest_state['State/Province']}** "
                    f"({lowest_state['Avg_Lead_Time']:.1f} days)."
                )

            if not mode_summary.empty:
                slow_mode = mode_summary.sort_values(
                    "Avg_Lead_Time", ascending=False
                ).iloc[0]
                fast_mode = mode_summary.sort_values(
                    "Avg_Lead_Time", ascending=True
                ).iloc[0]
                st.write(
                    f"- Highest average lead time by ship mode: "
                    f"**{slow_mode['Ship Mode']}** "
                    f"({slow_mode['Avg_Lead_Time']:.1f} days)."
                )
                st.write(
                    f"- Lowest average lead time by ship mode: "
                    f"**{fast_mode['Ship Mode']}** "
                    f"({fast_mode['Avg_Lead_Time']:.1f} days)."
                )

            if not route_summary.empty:
                slow_route = route_summary.sort_values(
                    "Avg_Lead_Time", ascending=False
                ).iloc[0]
                fast_route = route_summary.sort_values(
                    "Avg_Lead_Time", ascending=True
                ).iloc[0]
                st.write(
                    f"- Slowest route by average lead time: "
                    f"**{slow_route['Route']}** "
                    f"({slow_route['Avg_Lead_Time']:.1f} days)."
                )
                st.write(
                    f"- Fastest route by average lead time: "
                    f"**{fast_route['Route']}** "
                    f"({fast_route['Avg_Lead_Time']:.1f} days)."
                )

        st.subheader("Recommended Next Steps")
        st.markdown(
            """
            1. Verify date formats and investigate invalid or negative lead times.
            2. Confirm factory-to-product mapping with the business owner.
            3. Review high-volume routes with comparatively high average lead time.
            4. Compare shipping modes only after confirming comparable order groups.
            5. Add customer coordinates if a geographic route map is required.
            6. Define an agreed delivery SLA before calculating an on-time or delay rate.
            """
        )

        st.info(
            "These observations are descriptive, not proof that a route or "
            "shipping mode caused a delay. Consider shipment volume, date "
            "quality, and business context before making operational decisions."
        )


# ============================================================
# 10. FOOTER
# ============================================================

st.divider()

footer_left, footer_right = st.columns([3, 1])
with footer_left:
    st.caption(
        "Nassau Candy Distributor | Factory-to-Customer Shipping Route "
        "Efficiency Analytics"
    )
with footer_right:
    st.caption("Data Analyst Portfolio Project")

st.caption(
    "The app reads its source CSV from GitHub. The source dataset must remain "
    "public and at the configured path for the deployed app to refresh."
)
