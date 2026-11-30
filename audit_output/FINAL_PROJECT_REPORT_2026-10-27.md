# Flood Risk Research Project: Overview and Progress

**Study area:** Ampara, Batticaloa and Trincomalee, Eastern Sri Lanka  
**Team:** InnovateNexus — HDIT-B1/2026  
**Report date:** 27 October 2026

## What is the project about?

This project studies how data and machine learning could help identify flood
risk in Eastern Sri Lanka. It focuses on areas where heavy rainfall and local
geographic conditions may contribute to flooding. The goal is to combine
information about **where** flooding may happen with information about
**when** conditions may lead to flooding.

The project is intended to support research and planning. It is not a live
monitoring system and does not provide official flood warnings.

## How is the project intended to work?

The proposed work is to bring together:

- Past flood records with confirmed dates and locations.
- Rainfall measurements over time.
- River or water-level measurements, where available.
- Geographic information such as local boundaries, elevation and other
  features that may affect flooding.

These sources would be checked and matched by place and date. The project
would then compare machine-learning methods to see how well they identify
flood occurrence and severity. The research proposal includes both standard
machine-learning models and models that learn from sequences over time. The
attached guide says an LSTM should only be used if reliable flood records can
be matched to the time-based data.

The intended result is a research tool that can show flood risk for local
areas and explain which factors influence its results. The attached guide
describes mapping at GN (Grama Niladhari) Division level, using a Streamlit
dashboard and Folium maps.

## What has been completed so far?

The workspace has rainfall-processing experiments, data-preparation scripts,
a web dashboard and a working LightGBM model. The current model uses two
rainfall measurements to classify flood occurrence. A Streamlit dashboard is
also available.

However, all 3,022 records in the current Eastern dataset are marked as
synthetic, meaning computer-generated rather than confirmed observations.
The model's results therefore show that the software runs, not that it can
predict real floods. Verified flood records, local boundary data and measured
water-level data are still needed to test the research idea properly.

The project's GN-level flood mapping and Streamlit/Folium workflow described
in the attached guide are not yet complete. The current default dashboard
uses React instead of Streamlit.

> “The attached project guide makes the LSTM conditional on obtaining reliable,
> time-aligned flood labels. The current workspace has synthetic labels and no
> verified GN-boundary or event dataset, so its LightGBM results are prototype
> experiments, not validated flood assessment. The guide’s GN-level mapping
> and Streamlit/Folium workflow remain incomplete.”

## Project summary

In short, this is a historical-data research project to investigate whether
rainfall, water levels and geographic information can be combined to assess
flood risk in Eastern Sri Lanka. The data-processing and software prototype
have been started, but verified local data are required before reliable
flood-risk results can be reported.
