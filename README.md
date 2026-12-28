# Fraud Detection and Anomaly Analysis

Deterministic synthetic transactions generated for this project. Labels and features are simulated, so performance is not evidence of real fraud detection capability.

## Run

Open `analysis.ipynb` in Jupyter with the working directory set to this repository. Python 3 standard library is sufficient. The notebook imports `analysis_model.py`.

## Files

- `transactions.csv` — input data
- `analysis.ipynb` — data preparation and held-out evaluation
- `analysis_model.py` — reproducible logistic regression and metrics

The split is randomized with seed 42. Scaling is fitted on training rows only. The threshold is 0.5. Results are educational and should not be used for consequential decisions.

The notebook also evaluates an amount-only anomaly score using a threshold calibrated on normal training rows.
