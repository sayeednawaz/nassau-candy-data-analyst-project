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
