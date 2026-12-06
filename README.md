# AgentWeather — Agentic Multi-Metric Weather & AQI Forecasting System

End-to-end serverless forecasting and monitoring pipeline for **Multan (`30.1575° N, 71.5249° E`)** predicting **AQI, Temperature (°C), Precipitation (mm & rain probability), Humidity (%), UV Index, and Wind (speed & direction)** 24 hours ahead using **Hopsworks**, **LangGraph**, **GitHub Actions**, and **Streamlit**.

## Quick Start

```bash
pip install -r requirements.txt
python -m src.ingestion --backfill-days 14
python -m src.features
python -m src.models --reason initial_setup
python -m src.agents --mode hourly
streamlit run app.py
```