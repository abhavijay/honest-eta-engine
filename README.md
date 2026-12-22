# Honest ETA Engine

Delivery apps show one number. This predicts a 90% arrival range for Food, Quick-Commerce, Grocery,
Pharmacy and Parcel orders, and shows what is pushing the ETA up or down.

**Data is synthetic** (25,000 simulated orders, `data_generator.py`). Results show the method works on
this simulation, not on any real company's deliveries.

## Method
- LightGBM quantile models (5%, 50%, 95%)
- Conformalized Quantile Regression, calibrated separately for each rain level
- Time-ordered split: 15k train, 5k calibration, 5k test
- SHAP values (LightGBM `pred_contrib`) for delay reasons

## Test results
| Metric | Value |
|---|---|
| Range coverage (target 90%) | 90.2% (85.5% before calibration) |
| Late vs promise: single estimate | 41.2% |
| Late vs promise: upper end of range | 5.9% |
| Average range width | 16.4 min |
| Single-estimate MAE | 3.8 min |

Coverage by app type is 89-91%, except **Parcel at 86%**: calibration is per rain level, not per app.
The lower late rate comes from promising a later time, which is a trade-off.

![coverage](coverage.png)

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Using real data
Replace `generate()` in `train.py` with your CSV, using the same column names, and adjust
platform and city lists in `data_generator.py`.
