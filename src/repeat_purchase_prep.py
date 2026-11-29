"""Cleaning rules and shared encoder for the 90-day repeat-purchase project.

Everything here was decided in 02_preprocessing.ipynb; the decision log
(data/preprocessed/decision_log.json) records why. Notebook 02 checks that
clean_raw gives the same data as its own step-by-step cleaning.

- clean_raw and its parts look at one row at a time, so they can be applied
  to train and test at any moment.
- The saved files still contain free-text columns, the empty customer_type and
  random_noise. column_roles leaves them out, so they never reach a model.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RANDOM_STATE = 42
TARGET = "repeat_purchase_90d"
KEYS = ["ID", "customer_id", "purchase_date"]

PLACEHOLDER_DAYS = -4                  # impossible interval value (EDA, D5)
PLACEHOLDER_AMOUNT = 1_000_000_000     # impossible amount filler (EDA, D6)
INTERVAL_COLS = ["days_since_previous_purchase", "prior_mean_gap_days"]
AMOUNT_COLS = ["prior_mean_purchase_value", "spend_365d"]
TOL = 0.01                             # cent rounding tolerance

FREE_TEXT = ["company_name", "address", "street", "postal_code"]   # near-unique, left out (D16)
NOISE = ["random_noise"]                                            # pure noise, left out (D29)
HISTORY_MARKERS = ["is_first_purchase", "is_single_purchase"]       # kept in the files, not used as inputs (D24)
HIGH_CARD_LIMIT = 10                   # more levels -> frequency encoding (D17)

GAP_DAYS = 90
HOLDOUT_START = pd.Timestamp("2024-01-01")
DEV_END = HOLDOUT_START - pd.Timedelta(days=GAP_DAYS)   # 2023-10-03


# ---------------------------------------------------------------------------
# Stateless cleaning (section 2)
# ---------------------------------------------------------------------------

def repair_frame(df):
    """Row-by-row repairs from the accounting identities (2.4).
    Returns the repaired copy and the rows changed per step."""
    df = df.copy()
    n = {}
    count = df["prior_purchase_count"]
    total = df["prior_total_spend"]

    # Mean purchase value: recompute from total and count
    old_mean = df["prior_mean_purchase_value"]
    new_mean = total / count
    fix_mean = (count > 0) & new_mean.notna() & (
        old_mean.isna() | ((old_mean - new_mean).abs() > TOL)
    )
    df.loc[fix_mean, "prior_mean_purchase_value"] = new_mean[fix_mean]
    n["mean"] = int(fix_mean.sum())

    # One past purchase: mean, min and max all equal the total
    single_cols = ["prior_mean_purchase_value", "prior_min_purchase_value", "prior_max_purchase_value"]
    one = (count == 1) & total.notna()
    off = df[single_cols].sub(total, axis=0).abs().gt(TOL) | df[single_cols].isna()
    fix_single = one & off.any(axis=1)
    for col in single_cols:
        df.loc[one, col] = total[one]
    n["single"] = int(fix_single.sum())

    # Largest purchase above the total is impossible
    bad_max = df["prior_max_purchase_value"] > total + TOL
    df.loc[bad_max, "prior_max_purchase_value"] = np.nan
    n["max"] = int(bad_max.sum())

    # 365-day spend: flip negatives that pass the checks once positive
    s180 = df["spend_180d"]
    s365 = df["spend_365d"]
    flip = (s365 < 0) & (-s365 >= s180 - TOL) & (-s365 <= total + TOL)
    df.loc[flip, "spend_365d"] = -s365[flip]
    n["flip"] = int(flip.sum())

    # 365-day spend: rebuild what is still invalid from the counts
    s365 = df["spend_365d"]
    c365, c180 = df["purchase_count_365d"], df["purchase_count_180d"]
    invalid = (
        s365.isna() | (s365 < 0) | (s365 < s180 - TOL)
        | (s365 > total + TOL) | ((s365 > 0) & (c365 == 0))
    )
    rebuilt = pd.Series(
        np.select([c365 == 0, c365 == c180, c365 == count], [0.0, s180, total], default=np.nan),
        index=df.index,
    )
    n["s365_rebuilt"] = int((invalid & rebuilt.notna()).sum())
    n["s365_blanked"] = int((invalid & s365.notna() & rebuilt.isna()).sum())
    df.loc[invalid, "spend_365d"] = rebuilt[invalid]

    # Mean gap between purchases: rebuild from tenure and days since previous
    tenure = df["customer_tenure_days"]
    days = df["days_since_previous_purchase"]
    gap_value = (tenure - days) / (count - 1)
    fix_gap = (count >= 2) & df["prior_mean_gap_days"].isna() & gap_value.notna() & (gap_value >= 0)
    df.loc[fix_gap, "prior_mean_gap_days"] = gap_value[fix_gap]
    n["gap"] = int(fix_gap.sum())

    # Days since previous purchase: same identity solved the other way; with one purchase it equals tenure
    gap = df["prior_mean_gap_days"]
    days_value = tenure - gap * (count - 1)
    fix_multi = (count >= 2) & days.isna() & days_value.notna() & (days_value >= 0)
    fix_single_days = (count == 1) & days.isna() & tenure.notna()
    days_value = days_value.where(~fix_single_days, tenure)
    fix_days = fix_multi | fix_single_days
    df.loc[fix_days, "days_since_previous_purchase"] = days_value[fix_days]
    n["days"] = int(fix_days.sum())

    return df, n


def add_history_markers(df):
    """First and single-purchase markers (group E)."""
    df = df.copy()
    df["is_first_purchase"] = (df["prior_purchase_count"] == 0).astype(int)
    df["is_single_purchase"] = (df["prior_purchase_count"] == 1).astype(int)
    return df


def clean_raw(df, clientes):
    """All stateless steps of section 2, in order. Works for train and test."""
    df = df.merge(clientes, on="customer_id", how="left", validate="many_to_one")
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], format="%Y-%m-%d")
    df = df.sort_values(["purchase_date", "ID"], kind="stable")
    df = df[df["purchase_date"].notna()].reset_index(drop=True)

    for col in INTERVAL_COLS:
        df[col] = df[col].replace(PLACEHOLDER_DAYS, np.nan)
    for col in AMOUNT_COLS:
        df[col] = df[col].replace(PLACEHOLDER_AMOUNT, np.nan)

    df, _ = repair_frame(df)
    return add_history_markers(df)


# ---------------------------------------------------------------------------
# Split, column roles and the frequency encoder
# ---------------------------------------------------------------------------

def split_dev_holdout(df):
    """Development rows (before DEV_END) and holdout rows (from HOLDOUT_START)."""
    dev = df[df["purchase_date"] < DEV_END].reset_index(drop=True)
    holdout = df[df["purchase_date"] >= HOLDOUT_START].reset_index(drop=True)
    return dev, holdout


def column_roles(df):
    """Numeric, large categorical and small categorical inputs, before branch-specific changes."""
    excluded = set(KEYS + [TARGET] + FREE_TEXT + NOISE + HISTORY_MARKERS)
    cols = [
        c for c in df.columns
        if c not in excluded and not c.startswith("flag_") and not df[c].isna().all()
    ]
    text = [c for c in cols if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object]
    num = [c for c in cols if c not in text and pd.api.types.is_numeric_dtype(df[c])]
    levels = df[text].nunique()
    return {
        "num": num,
        "high": levels[levels > HIGH_CARD_LIMIT].index.tolist(),
        "low": levels[levels <= HIGH_CARD_LIMIT].index.tolist(),
    }


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each level with its share of training rows. Missing and unseen levels get 0."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.maps_ = {c: X[c].value_counts(normalize=True).to_dict() for c in self.columns_}
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_)
        return pd.DataFrame(
            {f"{c}_freq": X[c].map(self.maps_[c]).astype(float).fillna(0.0) for c in self.columns_},
            index=X.index,
        )

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.columns_])
