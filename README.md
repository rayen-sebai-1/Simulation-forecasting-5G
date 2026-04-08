# 5G Congestion Forecasting - Time-Series Enrichment and Dashboard

This project enriches `train_dataset.csv` into a synthetic minute-level time-series dataset for congestion forecasting, then visualizes it in Streamlit.

## Project Structure

```text
Simulation-forecasting-5G/
|-- train_dataset.csv
|-- enrich_5g.py
|-- app.py
|-- requirements.txt
|-- README.md
|-- MATH_FORMULAS.md
`-- data/
    `-- train_dataset_enriched_timeseries.csv   (generated)
```

## Quick Start

1. Create a virtual environment (recommended)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Generate enriched time series

```bash
python enrich_5g.py
```

4. Launch dashboard

```bash
streamlit run app.py
```

## What `enrich_5g.py` Does

- Reads `train_dataset.csv` (5G dataset).
- Keeps numeric slice labels (`1`, `2`, `3`).
- Builds minute-level synthetic metrics per slice instance:
  - `cpu_util_pct`
  - `mem_util_pct`
  - `bw_util_pct`
  - `active_users`
  - `queue_len`
  - `congestion_flag`
- Uses source `Time` (0..23) as an hourly seasonality prior.
- Preserves raw context columns by attaching representative source attributes to each generated slice instance.

### Output

`data/train_dataset_enriched_timeseries.csv`

### Congestion Rule

```text
congestion_flag = 1 if
    cpu_util_pct > 85
    OR bw_util_pct > 90
    OR queue_len > 20
```

## Dashboard (`app.py`)

- Slice-level filtering (`slice_id`).
- Time-window filtering.
- KPI cards (CPU, BW, memory, users, congestion rate, max queue).
- Interactive charts for utilization and congestion timeline.
- Raw data preview and metric distributions.

## Key Configuration in `enrich_5g.py`

- `INSTANCES_PER_SLICE_TYPE = 3`
- `MINUTES_PER_INSTANCE = 1440`
- `START_TIME = 2025-01-01 00:00:00`
- `RAW_CSV = train_dataset.csv`
- `OUT_CSV = data/train_dataset_enriched_timeseries.csv`

## Dependencies

- `pandas>=2.0.0`
- `numpy>=1.26.0`
- `streamlit>=1.35.0`
- `plotly>=5.22.0`

## Notes

- The source `Time` column is used as a seasonality driver, not as a chronological timestamp.
- The enriched dataset is synthetic but reproducible (`RANDOM_SEED = 42`).
