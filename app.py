import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Nassau Candy | Shipping Analytics", page_icon="📦", layout="wide")
st.title("Nassau Candy Distributor")
st.caption("Factory-to-Customer Shipping Route Efficiency Analysis")

FACTORY_COORDS = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.119140, -96.181150),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.117500, -89.971107),
}
PRODUCT_FACTORY = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack", "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack", "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Lickable Wallpaper": "Secret Factory", "Wonka Gum": "Secret Factory",
    "Hair Toffee": "The Other Factory", "Kazookles": "The Other Factory",
}

REQUIRED = ["Order ID", "Order Date", "Ship Date", "Ship Mode", "State/Province", "Region", "Product Name"]
uploaded = st.sidebar.file_uploader("Upload the Nassau Candy CSV", type=["csv"])
st.sidebar.markdown("Required columns: " + ", ".join(REQUIRED))
if uploaded is None:
    st.info("Upload your cleaned CSV dataset to begin. The app does not contain or invent source records.")
    st.markdown("### Included analysis modules")
    st.write("Route overview · Geographic performance · Ship-mode comparison · Route drill-down · Order timelines")
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

missing = [c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error("Missing required columns: " + ", ".join(missing))
    st.stop()

df = raw.copy()
df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
df["Ship Date"] = pd.to_datetime(df["Ship Date"], errors="coerce")
df["Lead Time (Days)"] = (df["Ship Date"] - df["Order Date"]).dt.days
df["Factory"] = df["Product Name"].map(PRODUCT_FACTORY)
df["State"] = df["State/Province"].astype(str).str.strip()
df["Region"] = df["Region"].astype(str).str.strip()
df["Ship Mode"] = df["Ship Mode"].astype(str).str.strip()

# Preserve source rows; exclude invalid dates and negative lead times only from lead-time analysis.
valid = df[df["Lead Time (Days)"].notna() & (df["Lead Time (Days)"] >= 0)].copy()
unmapped = int(df["Factory"].isna().sum())
st.sidebar.metric("Rows uploaded", f"{len(df):,}")
st.sidebar.metric("Valid lead-time rows", f"{len(valid):,}")
threshold = st.sidebar.slider("Delay threshold (days)", 1, 60, 7)
if valid.empty:
    st.warning("No valid non-negative lead-time records are available.")
    st.stop()

min_date = valid["Order Date"].min().date()
max_date = valid["Order Date"].max().date()
date_range = st.sidebar.date_input("Order date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
regions = sorted(valid["Region"].dropna().unique().tolist())
states = sorted(valid["State"].dropna().unique().tolist())
modes = sorted(valid["Ship Mode"].dropna().unique().tolist())
sel_regions = st.sidebar.multiselect("Region", regions, default=regions)
sel_states = st.sidebar.multiselect("State", states, default=states)
sel_modes = st.sidebar.multiselect("Ship mode", modes, default=modes)

filtered = valid.copy()
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    filtered = filtered[(filtered["Order Date"].dt.date >= date_range[0]) & (filtered["Order Date"].dt.date <= date_range[1])]
filtered = filtered[filtered["Region"].isin(sel_regions) & filtered["State"].isin(sel_states) & filtered["Ship Mode"].isin(sel_modes)]
if filtered.empty:
    st.warning("No rows match the selected filters.")
    st.stop()

route_cols = ["Factory", "State"]
route_df = filtered.dropna(subset=["Factory"]).groupby(route_cols, dropna=False).agg(
    Shipments=("Order ID", "nunique"),
    Avg_Lead_Time=("Lead Time (Days)", "mean"),
    Lead_Time_SD=("Lead Time (Days)", "std"),
).reset_index()
route_df["Delay_Frequency_%"] = filtered.dropna(subset=["Factory"]).groupby(route_cols)["Lead Time (Days)"].apply(
    lambda s: (s > threshold).mean() * 100
).values
route_df["Route"] = route_df["Factory"].astype(str) + " → " + route_df["State"].astype(str)
delay_pct = (filtered["Lead Time (Days)"] > threshold).mean() * 100

c1,c2,c3,c4 = st.columns(4)
c1.metric("Valid shipments", f"{filtered['Order ID'].nunique():,}")
c2.metric("Average lead time", f"{filtered['Lead Time (Days)'].mean():.1f} days")
c3.metric(f"Delayed > {threshold} days", f"{delay_pct:.1f}%")
c4.metric("Unmapped factory rows", f"{unmapped:,}")

tab1, tab2, tab3, tab4 = st.tabs(["Route Overview", "Geographic Performance", "Ship Mode", "Route Drill-down"])
with tab1:
    st.subheader("Route performance leaderboard")
    st.caption("Routes are ranked by mean valid lead time. Consider shipment count when interpreting small routes.")
    st.dataframe(route_df.sort_values("Avg_Lead_Time").round(2), use_container_width=True)
    if not route_df.empty:
        fig = px.bar(route_df.sort_values("Avg_Lead_Time"), x="Avg_Lead_Time", y="Route", orientation="h",
                     color="Shipments", title="Average lead time by factory-to-state route",
                     labels={"Avg_Lead_Time":"Average lead time (days)"})
        st.plotly_chart(fig, use_container_width=True)
with tab2:
    geo = filtered.groupby(["State","Region"]).agg(
        Shipments=("Order ID","nunique"), Avg_Lead_Time=("Lead Time (Days)","mean"),
        Delay_Frequency=("Lead Time (Days)", lambda s:(s>threshold).mean()*100)
    ).reset_index()
    st.subheader("State and region performance")
    st.dataframe(geo.sort_values("Avg_Lead_Time", ascending=False).round(2), use_container_width=True)
    fig = px.bar(geo.sort_values("Avg_Lead_Time", ascending=False).head(20),
                 x="State", y="Avg_Lead_Time", color="Shipments",
                 title="20 states with highest average lead time",
                 labels={"Avg_Lead_Time":"Average lead time (days)"})
    st.plotly_chart(fig, use_container_width=True)
with tab3:
    mode = filtered.groupby("Ship Mode").agg(
        Shipments=("Order ID","nunique"), Avg_Lead_Time=("Lead Time (Days)","mean"),
        Delay_Frequency=("Lead Time (Days)",lambda s:(s>threshold).mean()*100)
    ).reset_index()
    st.subheader("Shipping method comparison")
    st.dataframe(mode.round(2), use_container_width=True)
    fig = px.bar(mode, x="Ship Mode", y="Avg_Lead_Time", color="Shipments",
                 title="Average lead time by ship mode",
                 labels={"Avg_Lead_Time":"Average lead time (days)"})
    st.plotly_chart(fig, use_container_width=True)
with tab4:
    st.subheader("Order-level route drill-down")
    available_routes = sorted(route_df["Route"].dropna().unique())
    chosen = st.selectbox("Select route", available_routes) if available_routes else None
    if chosen:
        factory, state = chosen.split(" → ", 1)
        detail = filtered[(filtered["Factory"] == factory) & (filtered["State"] == state)].copy()
        show_cols = [c for c in ["Order ID","Order Date","Ship Date","Ship Mode","Customer ID","City","State/Province","Product Name","Sales","Units","Lead Time (Days)"] if c in detail.columns]
        st.dataframe(detail[show_cols].sort_values("Order Date"), use_container_width=True)
        st.download_button("Download selected route CSV", detail[show_cols].to_csv(index=False).encode("utf-8"),
                           file_name="selected_route_shipments.csv", mime="text/csv")

with st.expander("Data quality notes"):
    st.write(f"Rows in source file: {len(df):,}")
    st.write(f"Rows with missing/invalid dates or negative lead time excluded from lead-time analysis: {len(df)-len(valid):,}")
    st.write(f"Rows without a product-to-factory match: {unmapped:,}")
    st.write("Factory coordinates are included in the project reference data. This app does not plot customer endpoints because customer latitude/longitude fields were not listed in the supplied dataset specification.")
