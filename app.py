"""Streamlit research dashboard (the proposal's dashboard), on real data only.

Usage:  .venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core import real_data
from core import research_results as rr

st.set_page_config(page_title="FloodGuard research dashboard", layout="wide")
st.title("FloodGuard: Eastern Sri Lanka flood research")
st.warning("Student research prototype on real data. Not an official warning. The live 3-day village forecast is on the website (start.bat).")

places_tab, models_tab, forecast_tab, limits_tab = st.tabs(["Places", "Models", "Forecast", "Limitations"])

with places_tab:
    profiles = real_data.profiles()
    districts = st.multiselect("District", sorted(profiles["district"].unique()))
    shown = profiles[profiles["district"].isin(districts)] if districts else profiles
    st.caption(f"{len(shown):,} GN divisions with satellite flood records, 2015-2026")
    st.map(shown, latitude="latitude", longitude="longitude", size=300)
    st.dataframe(shown, hide_index=True)
    st.download_button("Download CSV", shown.to_csv(index=False), "floodguard_places.csv", "text/csv")

with models_tab:
    st.subheader("Severity models, tested on map blocks left out of training")
    st.dataframe(pd.DataFrame(real_data.model_comparison()), hide_index=True)
    for image in sorted(real_data.RESULTS.glob("*.png")):
        st.image(str(image), caption=image.stem.replace("_", " "))

with forecast_tab:
    st.subheader("River discharge and rainfall forecasts, 1-3 days (LSTM / Bi-LSTM)")
    lead = rr.lead_time_metrics()
    if lead is not None:
        st.dataframe(lead, hide_index=True)
    daily = rr.daily_observations()
    if daily is not None:
        site = st.selectbox("Town", sorted(daily["site"].unique()))
        town = daily[daily["site"] == site].set_index("date")
        st.line_chart(town["rainfall_mm"].tail(365), y_label="Rainfall (mm)")
        st.line_chart(town["discharge_m3s"].tail(365), y_label="Discharge, modelled (m3/s)")

with limits_tab:
    for text in real_data.LIMITATIONS:
        st.markdown(f"- {text}")
