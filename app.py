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
