import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------

st.set_page_config(
    page_title="Nassau Candy | Shipping Analytics",
    page_icon="🍫",
    layout="wide"
)

# -------------------------------------------------
# DATA SOURCE
# -------------------------------------------------

CSV_URL = (
    "https://raw.githubusercontent.com/"
    "sayeednawaz/nassau-candy-data-analyst-project/"
    "main/Nassau%20Candy%20Distributor.csv"
)

# -------------------------------------------------
# FACTORY MAPPING
# -------------------------------------------------

FACTORY_MAPPING = {
    "Lot's O' Nuts": [
        "Wonka Bar - Nutty Crunch Surprise",
        "Wonka Bar - Fudge Mallows",
        "Wonka Bar -Scrumdiddlyumptious"
    ],

    "Wicked Choccy's": [
        "Wonka Bar - Milk Chocolate",
        "Wonka Bar - Triple Dazzle Caramel"
    ],

    "Sugar Shack": [
        "Laffy Taffy",
        "SweeTARTS",
        "Nerds",
        "Fun Dip",
        "Fizzy Lifting Drinks"
    ],

    "Secret Factory": [
        "Everlasting Gobstopper",
        "Lickable Wallpaper",
        "Wonka Gum"
    ],

    "The Other Factory": [
        "Hair Toffee",
        "Kazookles"
    ]
}

PRODUCT_TO_FACTORY = {
    product: factory
    for factory, products in FACTORY_MAPPING.items()
    for product in products
}

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

@st.cache_data(ttl=3600)
def load_data():
    df = pd.read_csv(CSV_URL)

    df.columns = df.columns.str.strip()

    required = [
        "Order ID",
        "Order Date",
        "Ship Date",
        "Ship Mode",
        "State/Province",
        "Region",
        "Product Name"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    df["Order Date"] = pd.to_datetime(
        df["Order Date"], errors="coerce"
    )

    df["Ship Date"] = pd.to_datetime(
        df["Ship Date"], errors="coerce"
    )

    df["Lead Time"] = (
        df["Ship Date"] - df["Order Date"]
    ).dt.days

    df["Factory"] = df["Product Name"].map(
        PRODUCT_TO_FACTORY
    ).fillna("Unmapped")

    df["Route"] = (
        df["Factory"].astype(str)
        + " → "
        + df["State/Province"].astype(str)
    )

    df["Valid Date"] = (
        df["Order Date"].notna()
        & df["Ship Date"].notna()
    )

    df["Valid Lead Time"] = (
        df["Valid Date"]
        & df["Lead Time"].ge(0)
    )

    return df


try:
    df = load_data()

except Exception as e:
    st.error(f"Data loading error: {e}")
    st.stop()


# -------------------------------------------------
# TITLE
# -------------------------------------------------

st.title("🍫 NASSAU CANDY DISTRIBUTOR")
st.subheader("Factory-to-Customer Shipping Route Efficiency Analytics")

st.caption(
    "Shipping Performance | Route Analysis | Factory Performance "
    "| Geographic Insights"
)

st.divider()


# -------------------------------------------------
# SIDEBAR FILTERS
# -------------------------------------------------

st.sidebar.title("Dashboard Filters")

regions = sorted(
    df["Region"].dropna().astype(str).unique()
)

selected_regions = st.sidebar.multiselect(
    "Select Region",
    regions,
    default=regions
)

ship_modes = sorted(
    df["Ship Mode"].dropna().astype(str).unique()
)

selected_modes = st.sidebar.multiselect(
    "Select Ship Mode",
    ship_modes,
    default=ship_modes
)

factories = sorted(
    df["Factory"].dropna().astype(str).unique()
)

selected_factories = st.sidebar.multiselect(
    "Select Factory",
    factories,
    default=factories
)

states = sorted(
    df["State/Province"].dropna().astype(str).unique()
)

selected_states = st.sidebar.multiselect(
    "Select State",
    states
)

min_lead = st.sidebar.number_input(
    "Minimum Lead Time",
    value=0
)

max_available = int(
    df.loc[df["Valid Lead Time"], "Lead Time"].max()
) if df["Valid Lead Time"].any() else 0

max_lead = st.sidebar.number_input(
    "Maximum Lead Time",
    min_value=0,
    value=max(0, max_available)
)

filtered = df[
    df["Region"].astype(str).isin(selected_regions)
    & df["Ship Mode"].astype(str).isin(selected_modes)
    & df["Factory"].astype(str).isin(selected_factories)
].copy()

if selected_states:
    filtered = filtered[
        filtered["State/Province"].astype(str).isin(selected_states)
    ]

valid_df = filtered[
    filtered["Valid Lead Time"]
    & filtered["Lead Time"].between(min_lead, max_lead)
].copy()


# -------------------------------------------------
# KPI CARDS
# -------------------------------------------------

total_orders = filtered["Order ID"].nunique()

total_sales = (
    pd.to_numeric(filtered["Sales"], errors="coerce").sum()
    if "Sales" in filtered.columns else 0
)

total_profit = (
    pd.to_numeric(filtered["Gross Profit"], errors="coerce").sum()
    if "Gross Profit" in filtered.columns else 0
)

average_lead = (
    valid_df["Lead Time"].mean()
    if not valid_df.empty else 0
)

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Shipments", f"{total_orders:,}")
col2.metric("Average Lead Time", f"{average_lead:.1f} Days")
col3.metric("Total Sales", f"${total_sales:,.0f}")
col4.metric("Gross Profit", f"${total_profit:,.0f}")
col5.metric("Valid Orders", f"{len(valid_df):,}")

st.divider()


# -------------------------------------------------
# NAVIGATION
# -------------------------------------------------

pages = [
    "Shipping Overview",
    "Route Efficiency",
    "Geographic Analysis",
    "Ship Mode Performance",
    "Factory & Product Analysis",
    "Data Validation"
]

page = st.radio(
    "Select Dashboard Page",
    pages,
    horizontal=True
)

st.divider()


# -------------------------------------------------
# PAGE 1: SHIPPING OVERVIEW
# -------------------------------------------------

if page == "Shipping Overview":

    st.header("Shipping Overview")

    c1, c2 = st.columns(2)

    with c1:
        fig = px.histogram(
            valid_df,
            x="Lead Time",
            nbins=30,
            title="Shipping Lead Time Distribution",
            labels={"Lead Time": "Lead Time (Days)"}
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        region_data = (
            filtered.groupby("Region")["Order ID"]
            .nunique()
            .reset_index(name="Shipments")
        )

        fig = px.bar(
            region_data,
            x="Region",
            y="Shipments",
            color="Region",
            title="Region-wise Shipment Volume"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Shipment Records")

    st.dataframe(
        filtered.head(500),
        use_container_width=True
    )


# -------------------------------------------------
# PAGE 2: ROUTE EFFICIENCY
# -------------------------------------------------

elif page == "Route Efficiency":

    st.header("Route Efficiency Analysis")

    route_data = (
        valid_df.groupby("Route")
        .agg(
            Shipments=("Order ID", "nunique"),
            Average_Lead_Time=("Lead Time", "mean"),
            Minimum_Lead_Time=("Lead Time", "min"),
            Maximum_Lead_Time=("Lead Time", "max")
        )
        .reset_index()
    )

    route_data = route_data.sort_values(
        "Average_Lead_Time"
    )

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Fastest Routes")

        st.dataframe(
            route_data.head(10),
            use_container_width=True
        )

    with c2:
        st.subheader("Slowest Routes")

        st.dataframe(
            route_data.tail(10).sort_values(
                "Average_Lead_Time",
                ascending=False
            ),
            use_container_width=True
        )

    fig = px.bar(
        route_data,
        x="Route",
        y="Average_Lead_Time",
        color="Average_Lead_Time",
        title="Average Shipping Lead Time by Route"
    )

    st.plotly_chart(fig, use_container_width=True)


# -------------------------------------------------
# PAGE 3: GEOGRAPHIC ANALYSIS
# -------------------------------------------------

elif page == "Geographic Analysis":

    st.header("State-wise & Region-wise Performance")

    state_data = (
        valid_df.groupby("State/Province")
        .agg(
            Shipments=("Order ID", "nunique"),
            Average_Lead_Time=("Lead Time", "mean")
        )
        .reset_index()
    )

    c1, c2 = st.columns(2)

    with c1:

        fig = px.bar(
            state_data.sort_values(
                "Shipments", ascending=False
            ).head(15),
            x="State/Province",
            y="Shipments",
            title="Top States by Shipment Volume"
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        fig = px.bar(
            state_data.sort_values(
                "Average_Lead_Time",
                ascending=False
            ).head(15),
            x="State/Province",
            y="Average_Lead_Time",
            title="States with Highest Average Lead Time"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("State Performance Details")

    st.dataframe(
        state_data,
        use_container_width=True
    )


# -------------------------------------------------
# PAGE 4: SHIP MODE PERFORMANCE
# -------------------------------------------------

elif page == "Ship Mode Performance":

    st.header("Shipping Method Comparison")

    mode_data = (
        valid_df.groupby("Ship Mode")
        .agg(
            Shipments=("Order ID", "nunique"),
            Average_Lead_Time=("Lead Time", "mean"),
            Minimum_Lead_Time=("Lead Time", "min"),
            Maximum_Lead_Time=("Lead Time", "max")
        )
        .reset_index()
    )

    c1, c2 = st.columns(2)

    with c1:

        fig = px.bar(
            mode_data,
            x="Ship Mode",
            y="Average_Lead_Time",
            color="Ship Mode",
            title="Average Lead Time by Ship Mode"
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        fig = px.pie(
            mode_data,
            names="Ship Mode",
            values="Shipments",
            title="Shipment Distribution by Ship Mode"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        mode_data,
        use_container_width=True
    )


# -------------------------------------------------
# PAGE 5: FACTORY & PRODUCT ANALYSIS
# -------------------------------------------------

elif page == "Factory & Product Analysis":

    st.header("Factory & Product Performance")

    factory_data = (
        valid_df.groupby("Factory")
        .agg(
            Shipments=("Order ID", "nunique"),
            Average_Lead_Time=("Lead Time", "mean")
        )
        .reset_index()
    )

    c1, c2 = st.columns(2)

    with c1:

        fig = px.bar(
            factory_data,
            x="Factory",
            y="Shipments",
            color="Factory",
            title="Factory-wise Shipment Volume"
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:

        fig = px.bar(
            factory_data,
            x="Factory",
            y="Average_Lead_Time",
            color="Factory",
            title="Factory-wise Average Lead Time"
        )

        st.plotly_chart(fig, use_container_width=True)

    product_data = (
        valid_df.groupby("Product Name")
        .agg(
            Shipments=("Order ID", "nunique"),
            Average_Lead_Time=("Lead Time", "mean")
        )
        .reset_index()
    )

    st.subheader("Product Performance")

    st.dataframe(
        product_data.sort_values(
            "Shipments", ascending=False
        ),
        use_container_width=True
    )


# -------------------------------------------------
# PAGE 6: DATA VALIDATION
# -------------------------------------------------

elif page == "Data Validation":

    st.header("Data Quality & Validation")

    invalid_dates = filtered[
        ~filtered["Valid Date"]
    ]

    negative_lead = filtered[
        filtered["Valid Date"]
        & (filtered["Lead Time"] < 0)
    ]

    valid_lead = filtered[
        filtered["Valid Lead Time"]
    ]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{len(filtered):,}")
    c2.metric("Valid Records", f"{len(valid_lead):,}")
    c3.metric("Invalid Dates", f"{len(invalid_dates):,}")
    c4.metric("Negative Lead Times", f"{len(negative_lead):,}")

    st.subheader("Data Quality Issues")

    if not invalid_dates.empty:
        st.warning("Records containing missing or invalid dates")

        st.dataframe(
            invalid_dates,
            use_container_width=True
        )

    if not negative_lead.empty:
        st.warning("Records with negative shipping lead time")

        st.dataframe(
            negative_lead,
            use_container_width=True
        )

    unmapped = filtered[
        filtered["Factory"] == "Unmapped"
    ]

    st.subheader("Unmapped Products")

    st.dataframe(
        unmapped[["Product Name"]].drop_duplicates(),
        use_container_width=True
    )

    st.success(
        "Data validation report generated successfully."
    )


# -------------------------------------------------
# DOWNLOAD DATA
# -------------------------------------------------

st.divider()

st.subheader("Download Filtered Data")

csv_data = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download CSV Report",
    data=csv_data,
    file_name="Nassau_Candy_Analysis.csv",
    mime="text/csv"
)


# -------------------------------------------------
# FOOTER
# -------------------------------------------------

st.divider()

st.caption(
    "Nassau Candy Distributor | Shipping Route Efficiency Analytics "
    "| Developed by Data Analyst"
)
