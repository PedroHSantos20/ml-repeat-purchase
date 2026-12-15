# ml-repeat-purchase

Group 07 project for the NOVA IMS Machine Learning course: predicting whether a purchase is followed by another purchase from the same customer within 90 days (`repeat_purchase_90d`).

## Setup

With uv:

```bash
uv sync
```

With pip:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate      # macOS / Linux
pip install -r requirements.txt
```

## Run order

Run the notebooks in order; each one reads files written by the previous ones.

| Notebook | Content | Writes |
|---|---|---|
| `01_eda.ipynb` | Exploratory data analysis | – |
| `02_preprocessing.ipynb` | Cleaning, validation design, preprocessing choices | `data/preprocessed/` (clean data, configuration, decision log) |
| `03_modelling_homework.ipynb` | Homework models: tuned logistic regression and HistGradBoost | Modelling decision log |
| `04_modelling_project.ipynb` | Model benchmark, tuning, ensembles, final model and Kaggle submission | `data/submissions/`, `holdout_predictions.csv`, `test_predictions.csv` |
| `05_open_ended_analysis.ipynb` | Targeting analysis: gains, lift, calibration | Figures |
| `06_feature_group_ablation.ipynb` | Feature-group ablation study | `reports/ablation/` |

In notebook 04, `RUN_SEARCHES = False` loads the saved Optuna searches from `models/searches` (a missing search is run once and saved). Set it to `True` to run every search again.

## Dashboard

After notebook 04 has run, start it from the project root.

With uv:

```bash
uv run streamlit run app/dashboard.py
```

With pip (inside the activated environment):

```bash
streamlit run app/dashboard.py
```

The dashboard reads `holdout_predictions.csv` and `test_predictions.csv` from `data/preprocessed/` and shows the targeting simulator, campaign economics, the next campaign list and the reliability checks.
